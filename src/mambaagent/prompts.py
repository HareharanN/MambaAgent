"""Prompt wording and model-specific chat formats.

Codestral Mamba's HF tokenizer ships without a chat template, so vLLM's chat
endpoint rejects it (journal §17.5). The agent therefore renders the instruction
format itself and calls the raw completions endpoint, for every model, which
also keeps prompt handling identical across the SSM and Transformer arms.

Rendering deliberately avoids ``str.format``: prompts contain source code, and
code is full of braces.
"""

from __future__ import annotations

from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are an expert software engineer working inside a code repository. "
    "You are given parts of the repository, a task, and sometimes the result of "
    "your previous attempt. You complete the task by rewriting whole files."
)

OUTPUT_FORMAT = """Reply with one block per file you change, exactly like this:

FILE: PATH
```LANG
complete new content of the file
```

Rules:
- Write the COMPLETE file. Never a diff, a fragment, or a placeholder such as "rest unchanged".
- ALLOWED
- Test files are read-only: fix the code under test, never the tests.
- Put nothing outside the file blocks."""


SYSTEM_PROMPT_REGIONS = (
    "You are an expert software engineer working inside a code repository. "
    "You are given numbered regions of the repository's code, a task, and sometimes "
    "the result of your previous attempt. You complete the task by rewriting whole "
    "regions."
)

REGION_FORMAT = """Reply with one block per region you change, exactly like this:

EDIT [RID]
```LANG
complete new text of region [RID]
```

Rules:
- Rewrite EVERY line of a region you change, with the same indentation. Never a diff, a fragment, or a placeholder such as "rest unchanged".
- ALLOWED Change only what is needed to fix the bug.
- Test files are read-only: fix the code under test, never the tests.
- Put nothing outside the edit blocks."""


SYSTEM_PROMPT_FUNCTIONS = (
    "You are an expert software engineer working inside a code repository. "
    "You are given numbered regions of the repository's code, a task, and sometimes "
    "the result of your previous attempt. You complete the task by rewriting the "
    "function that contains the bug."
)

# No header and no region number to copy: the reply is placed by its content
# (the function's name, or failing that the lines it matches). The pilot of the
# region format (journal §25.17) failed on exactly those labels, on rewriting
# whole 80-line regions, and on replies cut off at the generation limit.
FUNCTION_FORMAT = """Reply with the corrected function in one code block, like this:

```LANG
the complete corrected function, from its `def` line to its last line
```

Rules:
- Rewrite only the function that contains the bug, and write all of it with the same indentation. Never a diff or a placeholder such as "rest unchanged".
- If a long function is shown only in part, rewrite just the lines shown.
- ALLOWED Change only what is needed to fix the bug.
- Test files are read-only: fix the code under test, never the tests.
- Put nothing outside the code block."""


def function_format(lang: str, rids: list[int]) -> str:
    """Output instructions for function edits, naming the regions that hold editable code."""
    labels = ", ".join(f"[{r}]" for r in rids)
    allowed = ("The code you may change is in region " + labels + "." if len(rids) == 1 else
               "The code you may change is in regions " + labels + "." if rids else
               "No region is editable.")
    return FUNCTION_FORMAT.replace("LANG", lang).replace("ALLOWED", allowed)


def region_format(lang: str, rids: list[int]) -> str:
    """Output instructions for region edits, naming the regions that may change.

    As with files, the example header uses a real region number rather than a
    placeholder, because small models copy the example literally.
    """
    labels = ", ".join(f"[{r}]" for r in rids)
    allowed = ("You may change region " + labels + "." if len(rids) == 1 else
               "You may change regions " + labels + "." if rids else
               "No region is editable.")
    return (REGION_FORMAT.replace("RID", str(rids[0] if rids else 1))
            .replace("LANG", lang).replace("ALLOWED", allowed))


def output_format(lang: str, editable: list[str]) -> str:
    """Output instructions naming the exact file(s) the model may change.

    Small models copy the example header literally, so it shows a real path
    rather than a placeholder; the first real run had Qwen-1.5B rewrite the
    test file four times when the example said ``path/relative/to/repository``.
    """
    if editable:
        allowed = ("The only file you may change is " + editable[0] + "."
                   if len(editable) == 1 else
                   "The only files you may change are " + ", ".join(editable) + ".")
        path = editable[0]
    else:
        allowed = "You may create new files."
        path = "path/relative/to/repository"
    return (OUTPUT_FORMAT.replace("PATH", path).replace("LANG", lang)
            .replace("ALLOWED", allowed))


FENCE_LANG = {
    "python": "python", "java": "java", "kotlin": "kotlin", "scala": "scala",
    "javascript": "javascript", "typescript": "typescript", "c": "c", "cpp": "cpp",
    "csharp": "csharp", "go": "go", "rust": "rust", "swift": "swift", "php": "php",
}


def fence_for(content: str) -> str:
    """A fence longer than any backtick run inside the content."""
    longest = run = 0
    for ch in content:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def code_block(content: str, lang: str = "") -> str:
    fence = fence_for(content)
    body = content if content.endswith("\n") else content + "\n"
    return f"{fence}{FENCE_LANG.get(lang, '')}\n{body}{fence}"


@dataclass(frozen=True)
class PromptFormat:
    name: str
    template: str  # uses the literal placeholders {system} and {user}
    stop: tuple[str, ...] = ()
    chat_endpoint: bool = False

    def render(self, system: str, user: str) -> str:
        head, sep, rest = self.template.partition("{system}")
        if not sep:
            raise ValueError(f"template {self.name!r} lacks {{system}}")
        mid, sep, tail = rest.partition("{user}")
        if not sep:
            raise ValueError(f"template {self.name!r} lacks {{user}}")
        return f"{head}{system}{mid}{user}{tail}"


FORMATS: dict[str, PromptFormat] = {
    # Qwen2.5 and other ChatML models.
    "chatml": PromptFormat(
        "chatml",
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n",
        stop=("<|im_end|>",),
    ),
    # Mistral instruct family, including Codestral Mamba. BOS is added by the tokenizer.
    "mistral": PromptFormat("mistral", "[INST] {system}\n\n{user} [/INST]"),
    # Server-side chat template via /v1/chat/completions.
    "chat": PromptFormat("chat", "{system}{user}", chat_endpoint=True),
    # No instruction format at all.
    "plain": PromptFormat("plain", "{system}\n\n{user}\n\n"),
}
