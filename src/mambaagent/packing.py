"""Assemble a prompt under a fixed token budget.

Priority, highest first:

1. System prompt, task and output format: mandatory.
2. Editable files, in full: without them the model cannot make the change.
3. Feedback from previous attempts: what failed and why.
4. Retrieved excerpts, in rank order, while budget remains.

Excerpts come last on purpose. The RQ4 pilot (journal §16.6) measured roughly
4 ES points lost per extra snippet, so the packer never pads with marginal
context; it is also why ``top_k`` defaults low.

In region and function mode (repository-level repair) item 2 is a set of
numbered editable regions -- retrieved spans of library code -- instead of
whole files, and everything else is unchanged. The two modes pack identical
context and differ only in the system prompt and the output format.

History has two modes, both used by RQ5:

``last`` (default)
    The last attempt in full, earlier ones as one-line summaries. Prompt size
    plateaus after the second turn. The efficient agent.

``full``
    Every earlier attempt in full, as a chat-style agent accumulates its
    transcript. Prompt size grows every turn. When the budget runs out, the
    oldest attempts are compacted to summaries first, which is what real
    agents do when their context fills.

Feedback content has two modes, an ablation for the anchoring hypothesis:

``attempt`` (default)
    The failed code and why it failed, as self-debugging agents usually do.

``error``
    Only why it failed. On HumanEvalFix, Qwen2.5-Coder-1.5B repeated its
    previous answer verbatim on 75% of retries, still 50% at temperature 0.8;
    showing the model its own wrong code may be what it copies.

``none``
    No feedback at all: a retry is a fresh sample of the same prompt, under the
    loop's temperature schedule. This is the control for the confound that a
    retry loop's gain may come from extra sampling rather than from execution
    feedback. Against it, "feedback helps" becomes a measurable claim instead
    of an assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .chunking import language_for
from .edits import Region
from .prompts import (
    FENCE_LANG,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_FUNCTIONS,
    SYSTEM_PROMPT_REGIONS,
    code_block,
    function_format,
    output_format,
    region_format,
)
from .retrieval import Hit
from .tokens import TokenCounter

TEMPLATE_OVERHEAD = 48  # chat-format special tokens around system/user
History = Literal["last", "full"]
FeedbackMode = Literal["attempt", "error", "none"]


class PromptBudgetError(ValueError):
    """The mandatory parts of the prompt do not fit the budget."""


@dataclass(frozen=True)
class Feedback:
    """What the agent learned from one failed attempt."""
    turn: int
    response: str  # the model's raw output that turn
    output: str    # sandbox output tail, or the parse error
    summary: str   # one line


@dataclass
class PackedPrompt:
    system: str
    user: str
    tokens: int
    editable: list[str]
    excerpts: list[str]
    dropped: list[str] = field(default_factory=list)
    sections: dict[str, int] = field(default_factory=dict)
    history_full: int = 0  # earlier attempts shown in full (the rest summarised)
    regions: list[Region] = field(default_factory=list)  # region mode: what may be rewritten


def _overlaps(chunk_path: str, start: int, end: int, regions: list[Region]) -> bool:
    return any(r.path == chunk_path and not (end < r.start or start > r.end) for r in regions)


class PromptPacker:
    def __init__(self, counter: TokenCounter, budget: int, max_new_tokens: int, *,
                 history: History = "last", feedback: FeedbackMode = "attempt",
                 feedback_tokens: int = 1200, last_response_tokens: int = 1500) -> None:
        if max_new_tokens >= budget:
            raise ValueError("max_new_tokens must be smaller than the budget")
        if history not in ("last", "full"):
            raise ValueError(f"unknown history mode: {history}")
        if feedback not in ("attempt", "error", "none"):
            raise ValueError(f"unknown feedback mode: {feedback}")
        self.counter = counter
        self.budget = budget
        self.max_new_tokens = max_new_tokens
        self.history = history
        self.feedback = feedback
        self.feedback_tokens = feedback_tokens
        self.last_response_tokens = last_response_tokens

    @property
    def available(self) -> int:
        return self.budget - self.max_new_tokens - TEMPLATE_OVERHEAD

    def pack(self, task: str, hits: list[Hit], editable: dict[str, str],
             history: list[Feedback] | None = None,
             regions: list[Region] | None = None, unit: str = "region") -> PackedPrompt:
        if regions is not None:
            return self._pack_regions(task, hits, regions, history or [], unit)
        count = self.counter.count
        history = history or []

        langs = {language_for(p) for p in editable} or {h.chunk.language for h in hits[:1]}
        fmt = output_format(FENCE_LANG.get(next(iter(langs), ""), ""), list(editable))
        task_block = f"## Task\n{task.strip()}"
        fmt_block = f"## Output format\n{fmt}"

        sections = {"system": count(SYSTEM_PROMPT), "task": count(task_block),
                    "format": count(fmt_block)}
        used = sum(sections.values())
        if used > self.available:
            raise PromptBudgetError(
                f"task and instructions alone need {used} tokens; budget allows {self.available}"
            )

        # Editable files: the model cannot rewrite what it cannot see.
        file_blocks: list[str] = []
        shown: list[str] = []
        dropped: list[str] = []
        before = used
        for path, text in editable.items():
            block = f"### {path}  (EDITABLE, full file)\n{code_block(text, language_for(path))}"
            n = count(block)
            if used + n <= self.available:
                file_blocks.append(block)
                shown.append(path)
                used += n
            else:
                dropped.append(f"{path} (editable, {n} tokens)")
        if editable and not shown:
            raise PromptBudgetError(
                f"no editable file fits the budget ({', '.join(dropped)}); "
                "raise --budget or pass a smaller --target"
            )
        sections["editable"] = used - before

        # Feedback, fitted to whatever budget remains.
        feedback_block, n_full = "", 0
        if history and self.feedback != "none":
            feedback_block, n_full = self._feedback(history, self.available - used)
            sections["feedback"] = count(feedback_block)
            used += sections["feedback"]

        # Excerpts, in rank order, while budget remains.
        excerpt_blocks: list[str] = []
        excerpt_ids: list[str] = []
        before = used
        for hit in hits:
            ch = hit.chunk
            if ch.path in shown:
                continue  # already present in full
            head = f"### {ch.path}  lines {ch.start_line}-{ch.end_line}  (read-only excerpt)"
            block = f"{head}\n{code_block(ch.text, ch.language)}"
            n = count(block)
            if used + n <= self.available:
                excerpt_blocks.append(block)
                excerpt_ids.append(ch.id)
                used += n
            else:
                dropped.append(ch.id)
        sections["excerpts"] = used - before

        parts = []
        if excerpt_blocks:
            parts.append("## Repository context\n\n" + "\n\n".join(excerpt_blocks))
        if file_blocks:
            parts.append("## Editable files\n\n" + "\n\n".join(file_blocks))
        if feedback_block:
            parts.append(feedback_block)
        parts += [task_block, fmt_block]
        user = "\n\n".join(parts)

        return PackedPrompt(
            system=SYSTEM_PROMPT, user=user, tokens=count(SYSTEM_PROMPT) + count(user),
            editable=shown, excerpts=excerpt_ids, dropped=dropped, sections=sections,
            history_full=n_full,
        )

    # ---------------------------------------------------------------- regions

    def _pack_regions(self, task: str, hits: list[Hit], regions: list[Region],
                      history: list[Feedback], unit: str = "region") -> PackedPrompt:
        """Region mode: numbered editable spans instead of whole files.

        Same priorities as whole files -- instructions, then what may be edited,
        then feedback, then read-only excerpts -- but the editable unit is a
        retrieved span, so a bug in a 5,000-line file costs the prompt one
        region rather than the whole file. Regions keep the numbers the agent
        gave them: a number means the same code on every turn of a task, since
        the previous answer is replayed in the retry prompt. A region that does
        not fit is dropped and its number is not reused.
        """
        count = self.counter.count
        lang = FENCE_LANG.get(language_for(regions[0].path) if regions else
                              (hits[0].chunk.language if hits else ""), "")
        if unit not in ("region", "function"):
            raise ValueError(f"unknown span unit: {unit}")
        system = SYSTEM_PROMPT_FUNCTIONS if unit == "function" else SYSTEM_PROMPT_REGIONS
        instructions = function_format if unit == "function" else region_format

        def fmt_block(rs: list[Region]) -> str:
            return f"## Output format\n{instructions(lang, [r.rid for r in rs])}"

        def region_block(r: Region) -> str:
            return (f"### [{r.rid}] {r.path}  lines {r.start}-{r.end}  (EDITABLE)\n"
                    f"{code_block(r.text, language_for(r.path))}")

        task_block = f"## Task\n{task.strip()}"
        sections = {"system": count(system), "task": count(task_block),
                    "format": count(fmt_block(regions))}
        used = sum(sections.values())
        if used > self.available:
            raise PromptBudgetError(
                f"task and instructions alone need {used} tokens; budget allows {self.available}"
            )

        fitted: list[Region] = []
        dropped: list[str] = []
        before = used
        for r in regions:
            n = count(region_block(r))
            if used + n <= self.available:
                fitted.append(r)
                used += n
            else:
                dropped.append(f"{r.id} (editable, {n} tokens)")
        if regions and not fitted:
            raise PromptBudgetError(
                f"no editable region fits the budget ({', '.join(dropped)}); raise --budget"
            )
        shown = fitted
        blocks = [region_block(r) for r in shown]
        used = before + sum(count(b) for b in blocks)
        sections["editable"] = used - before
        final_fmt = fmt_block(shown)
        used += count(final_fmt) - sections["format"]
        sections["format"] = count(final_fmt)

        feedback_block, n_full = "", 0
        if history and self.feedback != "none":
            feedback_block, n_full = self._feedback(history, self.available - used,
                                                    unit="regions")
            sections["feedback"] = count(feedback_block)
            used += sections["feedback"]

        excerpt_blocks: list[str] = []
        excerpt_ids: list[str] = []
        before = used
        for hit in hits:
            ch = hit.chunk
            if _overlaps(ch.path, ch.start_line, ch.end_line, shown):
                continue  # already present as an editable region
            head = f"### {ch.path}  lines {ch.start_line}-{ch.end_line}  (read-only excerpt)"
            block = f"{head}\n{code_block(ch.text, ch.language)}"
            n = count(block)
            if used + n <= self.available:
                excerpt_blocks.append(block)
                excerpt_ids.append(ch.id)
                used += n
            else:
                dropped.append(ch.id)
        sections["excerpts"] = used - before

        parts = []
        if excerpt_blocks:
            parts.append("## Repository context\n\n" + "\n\n".join(excerpt_blocks))
        if blocks:
            parts.append("## Editable regions\n\n" + "\n\n".join(blocks))
        if feedback_block:
            parts.append(feedback_block)
        parts += [task_block, final_fmt]
        user = "\n\n".join(parts)

        return PackedPrompt(
            system=system, user=user,
            tokens=count(system) + count(user),
            editable=list(dict.fromkeys(r.path for r in shown)), excerpts=excerpt_ids,
            dropped=dropped, sections=sections, history_full=n_full, regions=shown,
        )

    # ---------------------------------------------------------------- feedback

    def _attempt_block(self, fb: Feedback, heading: str) -> str:
        output = self.counter.truncate(fb.output.strip(), self.feedback_tokens, "tail")
        parts = [f"### {heading} (attempt {fb.turn})"]
        if self.feedback == "attempt":
            response = self.counter.truncate(fb.response.strip(), self.last_response_tokens,
                                             "head")
            parts.append(response or "(empty response)")
        parts += ["\n#### Why it failed", code_block(output or fb.summary)]
        return "\n".join(parts)

    def _feedback(self, history: list[Feedback], room: int,
                  unit: str = "files") -> tuple[str, int]:
        """Render history within ``room`` tokens; returns (text, attempts shown in full).

        Newest attempts get full blocks first. Anything that does not fit is
        compacted to a one-line summary, oldest first, so the prompt never
        exceeds the budget however long the loop runs.
        """
        count = self.counter.count
        footer = (f"\nFix the problem. Start again from the editable {unit} as shown above; "
                  "your previous changes were discarded.")
        wanted = len(history) if self.history == "full" else 1

        summaries = {h.turn: f"- Attempt {h.turn} failed: {h.summary}" for h in history}
        fulls: dict[int, str] = {}
        budget = room - count("## Previous attempts") - count(footer)
        budget -= sum(count(s) for s in summaries.values())
        for fb in reversed(history[-wanted:]):
            heading = "Your last attempt" if fb is history[-1] else "Earlier attempt"
            block = self._attempt_block(fb, heading)
            n = count(block) - count(summaries[fb.turn])  # replaces its summary
            if n > budget:
                break
            fulls[fb.turn] = block
            budget -= n

        lines = ["## Previous attempts"]
        lines += [fulls.get(h.turn, summaries[h.turn]) for h in history]
        lines.append(footer)
        return "\n".join(lines), len(fulls)
