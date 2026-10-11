"""Region edits: the edit unit for repository-level repair.

A buggy file in a real repository can be thousands of lines, which cannot be
shown in a 16K prompt or re-emitted inside a 2K generation limit. Region mode
shows retrieved spans and splices the model's rewrite back by line range; these
tests pin the parser, the splice, region selection, packing and the agent loop.
"""

import os
import re
import shutil
import sys
import textwrap

import pytest
from test_agent import ScriptedLLM

from mambaagent.agent import Agent, AgentConfig, plan_regions, select_regions
from mambaagent.chunking import Chunk
from mambaagent.edits import (
    EditError,
    Region,
    is_test_path,
    parse_region_edits,
    region_text,
    reindent,
    splice,
)
from mambaagent.index import HashEmbedder, RepoIndex
from mambaagent.packing import Feedback, PromptBudgetError, PromptPacker
from mambaagent.retrieval import Hit, Retriever
from mambaagent.sandbox import LocalSandbox
from mambaagent.tokens import HeuristicCounter

# ------------------------------------------------------------------ parsing


def test_parse_region_blocks_in_several_spellings():
    text = ("EDIT [1]\n```python\na = 1\n```\n"
            "### EDIT [2]\n```\nb = 2\n```\n"
            "**EDIT: [3]** some/path.py lines 4-9\n````py\nc = 3\n````\n")
    edits = {e.rid: e.content for e in parse_region_edits(text)}
    assert edits == {1: "a = 1\n", 2: "b = 2\n", 3: "c = 3\n"}


def test_later_block_for_the_same_region_wins():
    text = "EDIT [2]\n```\nold\n```\nEDIT [2]\n```\nnew\n```\n"
    assert [(e.rid, e.content) for e in parse_region_edits(text)] == [(2, "new\n")]


def test_prose_mentioning_an_edit_is_not_a_header():
    text = "I will edit 2 lines.\nEDIT [1]\n```\nx = 1\n```\n"
    assert [e.rid for e in parse_region_edits(text)] == [1]


def test_header_like_prose_before_a_valid_block_is_skipped():
    text = ("**Edit [2]:** the comparison is off by one.\n"
            "Region [2] holds the bug.\n"
            "EDIT [2]\n```python\nx = 2\n```\n")
    assert [(e.rid, e.content) for e in parse_region_edits(text)] == [(2, "x = 2\n")]


@pytest.mark.parametrize("text,needle", [
    ("EDIT [1]\nno fence here\n", "fenced code block"),
    ("EDIT [1]\n```\nx = 1\n", "never closed"),
    ("FILE: a.py\n```\nx = 1\n```\n", "not `FILE:`"),
    ("just prose", "no edit blocks"),
])
def test_region_parse_errors_are_model_facing(text, needle):
    with pytest.raises(EditError, match=needle):
        parse_region_edits(text)


def test_single_unlabelled_block_is_accepted_only_when_one_region_is_offered():
    text = "Here is the fix:\n```python\nx = 2\n```\n"
    assert parse_region_edits(text, single=True)[0].rid == 1
    with pytest.raises(EditError):
        parse_region_edits(text, single=False)


# ------------------------------------------------------------------ splicing

SOURCE = textwrap.dedent("""\
    class Box:
        def area(self):
            return self.w * self.h

        def perimeter(self):
            return 2 * (self.w - self.h)


    def helper():
        return 1
    """)


def region(rid, start, end, source=SOURCE, path="box.py"):
    return Region(rid, path, start, end, region_text(source, start, end))


def test_splice_replaces_exactly_the_region():
    r = region(1, 5, 6)
    fixed = "    def perimeter(self):\n        return 2 * (self.w + self.h)\n"
    out = splice(SOURCE, [(r, fixed)])
    assert out == SOURCE.replace("self.w - self.h", "self.w + self.h")


def test_splice_restores_indentation_the_model_dropped():
    r = region(1, 5, 6)
    dedented = "def perimeter(self):\n    return 2 * (self.w + self.h)\n"
    out = splice(SOURCE, [(r, dedented)])
    assert out == SOURCE.replace("self.w - self.h", "self.w + self.h")


def test_reindent_leaves_correct_indentation_alone():
    original = "    def f():\n        return 1"
    same = "    def f():\n        return 2\n"
    assert reindent(original, same) == same


def test_splice_applies_several_regions_bottom_up():
    a, b = region(1, 2, 3), region(2, 9, 10)
    out = splice(SOURCE, [(a, "    def area(self):\n        return 0\n"),
                          (b, "def helper():\n    return 2\n")])
    assert "return 0" in out and "return 2" in out
    assert out.count("\n") == SOURCE.count("\n")


def test_splice_rejects_overlapping_regions():
    with pytest.raises(EditError, match="overlap"):
        splice(SOURCE, [(region(1, 2, 5), "x\n"), (region(2, 5, 6), "y\n")])


def test_splice_rejects_a_region_that_no_longer_matches():
    stale = Region(1, "box.py", 2, 3, "something else")
    with pytest.raises(EditError, match="no longer matches"):
        splice(SOURCE, [(stale, "x\n")])


def test_conftest_is_a_test_path():
    # conftest.py can skip or rewrite tests; editing it would game the suite.
    assert is_test_path("conftest.py") and is_test_path("pkg/conftest.py")
    assert not is_test_path("pkg/contest.py")


# ------------------------------------------------------------------ selection and packing

def _hit(path, start, end, text="x = 1"):
    return Hit(Chunk(path, start, end, text), 1.0)


class _Index:
    """The two methods select_regions needs, over an in-memory file set."""

    def __init__(self, files):
        self.files = files

    def file_text(self, path):
        return self.files.get(path)


def test_select_regions_skips_tests_and_overlaps_and_rereads_text():
    files = {"box.py": SOURCE, "tests/test_box.py": "def test(): pass\n"}
    hits = [_hit("tests/test_box.py", 1, 1), _hit("box.py", 1, 6, "stale chunk text"),
            _hit("box.py", 5, 10), _hit("box.py", 9, 10)]
    regions = select_regions(hits, _Index(files))
    # 5-10 overlaps 1-6: the shared lines stay with the higher-ranked region and
    # the rest is kept (it may hold the bug), minus its blank edge; 9-10 is then
    # fully covered.
    assert [(r.rid, r.start, r.end) for r in regions] == [(1, 1, 6), (2, 9, 10)]
    assert regions[0].text == region_text(SOURCE, 1, 6)  # from the file, not the chunk


def test_select_regions_cap():
    files = {"a.py": "a = 1\n", "b.py": "b = 2\n", "c.py": "c = 3\n"}
    hits = [_hit("a.py", 1, 1), _hit("b.py", 1, 1), _hit("c.py", 1, 1)]
    assert len(select_regions(hits, _Index(files), max_regions=2)) == 2
    assert len(select_regions(hits, _Index(files))) == 3


def test_pack_regions_numbers_them_and_names_them_in_the_format():
    packer = PromptPacker(HeuristicCounter(), budget=4000, max_new_tokens=500)
    regions = [region(1, 5, 6), region(2, 9, 10)]
    hits = [_hit("box.py", 5, 6), _hit("tests/test_box.py", 1, 3, "def test_p(): ...")]
    p = packer.pack("fix it", hits, {}, [], regions=regions)
    assert "### [1] box.py  lines 5-6  (EDITABLE)" in p.user
    assert "### [2] box.py  lines 9-10  (EDITABLE)" in p.user
    assert "You may change regions [1], [2]." in p.user and "EDIT [1]" in p.user
    assert p.excerpts == ["tests/test_box.py:1-3"]  # the editable span is not repeated
    assert p.editable == ["box.py"] and [r.id for r in p.regions] == ["box.py:5-6",
                                                                        "box.py:9-10"]
    assert "rewriting whole regions" in p.system


def test_pack_regions_keeps_numbers_when_one_does_not_fit():
    """Numbers are fixed for the whole task; a dropped region's number is not reused."""
    big = "\n".join(f"v{i} = {i}" for i in range(900))
    regions = [Region(1, "big.py", 1, 900, big), Region(2, "small.py", 1, 1, "s = 1")]
    packer = PromptPacker(HeuristicCounter(), budget=2000, max_new_tokens=500)
    p = packer.pack("t", [], {}, [], regions=regions)
    assert [(r.rid, r.path) for r in p.regions] == [(2, "small.py")]
    assert "### [2] small.py" in p.user and "You may change region [2]." in p.user
    assert any("big.py" in d for d in p.dropped)


def test_pack_regions_raises_when_none_fits():
    big = "\n".join(f"v{i} = {i}" for i in range(900))
    packer = PromptPacker(HeuristicCounter(), budget=1000, max_new_tokens=500)
    with pytest.raises(PromptBudgetError):
        packer.pack("t", [], {}, [], regions=[Region(1, "big.py", 1, 900, big)])


def test_region_feedback_footer_names_regions():
    packer = PromptPacker(HeuristicCounter(), budget=4000, max_new_tokens=500)
    history = [Feedback(1, "EDIT [1]\n```\nx\n```", "AssertionError: 1 != 2", "boom")]
    p = packer.pack("t", [], {}, history, regions=[region(1, 9, 10)])
    assert "editable regions as shown above" in p.user


# ------------------------------------------------------------------ the agent loop

LONG_MODULE = "\n\n".join(
    f"def filler_{i}(x):\n    \"\"\"Unrelated helper {i}.\"\"\"\n    return x * {i}\n"
    for i in range(60)) + textwrap.dedent('''

    def discounted_price(price, percent):
        """Price after a percentage discount."""
        return price * (1 + percent / 100)
    ''')
TESTS = textwrap.dedent('''\
    import unittest
    from shop.pricing import discounted_price


    class TestPricing(unittest.TestCase):
        def test_discounted_price(self):
            self.assertEqual(discounted_price(200, 25), 150)
    ''')


@pytest.fixture
def shop(tmp_path):
    root = tmp_path / "shop-repo"
    (root / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "shop" / "__init__.py").write_text("")
    (root / "shop" / "pricing.py").write_text(LONG_MODULE)
    (root / "tests" / "__init__.py").write_text("")
    (root / "tests" / "test_pricing.py").write_text(TESTS)
    return root


class AnswerLLM:
    """Answers each prompt with a function of it; records every prompt."""

    model = "answer"
    fmt = ScriptedLLM.fmt

    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def ping(self):
        return 0.001

    def generate(self, system, user, *, max_tokens, temperature=0.0, seed=None):
        from mambaagent.llm import Completion
        self.prompts.append(user)
        text = self.answer(user)
        return Completion(text, len(user) // 4, len(text) // 4, 0.01, "stop")


def region_agent(root, tmp_path, answer, **cfg):
    index = RepoIndex.build(root, HashEmbedder(128), cache_dir=tmp_path / "cache")
    llm = AnswerLLM(answer)
    agent = Agent(index=index, retriever=Retriever(index),
                  packer=PromptPacker(HeuristicCounter(), 8192, 1024),
                  llm=llm, sandbox=LocalSandbox(timeout=30),
                  config=AgentConfig(edit_unit="region", top_k=4, **cfg),
                  test_command=f"{sys.executable} -m unittest discover -s tests -t .",
                  targets=[])
    return agent, llm


_REGION_HEAD = re.compile(r"^### \[(\d+)\] (\S+)  lines (\d+)-(\d+)  \(EDITABLE\)$", re.MULTILINE)


def number_of(prompt, path, needle):
    """The number the prompt gives the region of ``path`` that contains ``needle``."""
    for n, rpath, body in regions_in(prompt):
        if rpath == path and needle in body:
            return n
    return None


def regions_in(prompt):
    """(number, path, code) for every editable region shown in a prompt."""
    out = []
    for m in _REGION_HEAD.finditer(prompt):
        rest = prompt[m.end() + 1:]
        fence = rest.split("\n", 1)[0].rstrip("python")
        body = rest.split("\n", 1)[1].split("\n" + fence + "\n", 1)[0]
        out.append((int(m.group(1)), m.group(2), body + "\n"))
    return out


BUG, FIX = "price * (1 + percent / 100)", "price * (1 - percent / 100)"


def fix_the_region(prompt):
    """A competent model: rewrite the whole region that holds the bug, fixed."""
    for n, path, body in regions_in(prompt):
        if path == "shop/pricing.py" and BUG in body:
            return f"EDIT [{n}]\n```python\n{body.replace(BUG, FIX)}```\n"
    return "no idea"


def test_agent_fixes_a_bug_in_a_file_too_long_to_rewrite(shop, tmp_path):
    source = (shop / "shop" / "pricing.py").read_text()
    assert len(source.splitlines()) > 200  # a whole-file rewrite is the wrong tool here

    agent, _ = region_agent(shop, tmp_path, fix_the_region)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    assert result.success
    last = result.attempts[-1]
    assert last.edited == ["shop/pricing.py"]
    assert len(last.edited_regions) == 1 and last.edited_regions[0] in last.regions
    assert f"-    return {BUG}" in result.diff and f"+    return {FIX}" in result.diff
    # Only the bug line changed: the rest of the region and the file are intact.
    changed = [ln for ln in result.diff.splitlines()
               if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
    assert len(changed) == 2
    assert (shop / "shop" / "pricing.py").read_text() == source
    assert all("tests/" not in r for a in result.attempts for r in a.regions)
    shutil.rmtree(result.workdir)


def test_a_rewrite_that_drops_the_regions_other_functions_is_refused(shop, tmp_path):
    """Regions merge small functions; rewriting only one would delete the rest."""
    def only_the_function(prompt):
        n = number_of(prompt, "shop/pricing.py", BUG)
        return (f"EDIT [{n}]\n```python\ndef discounted_price(price, percent):\n"
                f"    return {FIX}\n```\n")

    agent, llm = region_agent(shop, tmp_path, only_the_function, max_retries=1)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    first = result.attempts[0]
    assert not result.success and first.stage == "validate"
    assert "leaves out filler_" in first.summary and not first.edited
    assert "rewrite every line of the region" in llm.prompts[1]
    shutil.rmtree(result.workdir)


def test_agent_drops_an_edit_to_a_region_it_was_not_offered(shop, tmp_path):
    agent, _ = region_agent(shop, tmp_path, lambda p: "EDIT [99]\n```\nx = 1\n```\n",
                              max_retries=0)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    a = result.attempts[0]
    assert not result.success and a.stage == "validate"
    assert "region [99] was not offered" in a.summary
    shutil.rmtree(result.workdir)


def test_agent_tells_a_model_using_file_blocks_to_use_regions(shop, tmp_path):
    agent, llm = region_agent(shop, tmp_path,
                              lambda p: "FILE: shop/pricing.py\n```\nx = 1\n```\n",
                              max_retries=1)
    result = agent.run("test_discounted_price fails")
    assert result.attempts[0].stage == "parse"
    assert "EDIT [n]" in llm.prompts[1]  # the retry says how to answer
    shutil.rmtree(result.workdir)


# ------------------------------------------------------------------ sandbox

def test_local_sandbox_never_runs_stale_bytecode(tmp_path):
    """A same-size rewrite with the same mtime second must still take effect.

    Python validates cached bytecode by source size and whole-second mtime;
    one-token mutations keep the size, so without disabling the cache a fast
    suite can test the previous version of the file.
    """
    mod = tmp_path / "m.py"
    mod.write_text("X = 1\n")
    stamp = mod.stat().st_mtime
    sandbox = LocalSandbox(timeout=30)
    cmd = f"{sys.executable} -c 'import m; print(m.X)'"
    assert sandbox.run(tmp_path, cmd).stdout.strip() == "1"
    mod.write_text("X = 2\n")
    os.utime(mod, (stamp, stamp))  # what a write within the same second looks like
    assert sandbox.run(tmp_path, cmd).stdout.strip() == "2"
    assert not (tmp_path / "__pycache__").exists()


def test_plan_regions_counts_library_regions_not_hits():
    """Tests ranked above the code must not use up the editable budget."""
    files = {"a.py": "a = 1\n", "b.py": "b = 2\n", "c.py": "c = 3\n",
             "tests/test_a.py": "t = 1\n", "tests/test_b.py": "t = 2\n",
             "tests/test_c.py": "t = 3\n"}
    hits = [_hit("tests/test_a.py", 1, 1), _hit("tests/test_b.py", 1, 1), _hit("a.py", 1, 1),
            _hit("tests/test_c.py", 1, 1), _hit("b.py", 1, 1), _hit("c.py", 1, 1)]
    shown, regions = plan_regions(hits, _Index(files), k=2)
    assert [r.path for r in regions] == ["a.py", "b.py"]
    # tests met on the way are shown read-only, in rank order, at most k of them
    assert [h.chunk.path for h in shown] == ["tests/test_a.py", "tests/test_b.py", "a.py",
                                             "b.py"]
    _, deeper = plan_regions(hits, _Index(files), k=5)
    assert [r.path for r in deeper][:2] == ["a.py", "b.py"]  # prefix-consistent in k


def test_plan_regions_caps_read_only_tests_at_k():
    files = {f"tests/test_{i}.py": "t = 1\n" for i in range(5)} | {"a.py": "a = 1\n"}
    hits = [_hit(f"tests/test_{i}.py", 1, 1) for i in range(5)] + [_hit("a.py", 1, 1)]
    shown, regions = plan_regions(hits, _Index(files), k=2)
    assert len([h for h in shown if h.chunk.path.startswith("tests/")]) == 2
    assert [r.path for r in regions] == ["a.py"]


def test_region_retriever_offers_many_spans_of_one_file(tmp_path):
    """A single-module package: the two-per-file cap would hide most of it."""
    from mambaagent.retrieval import Retriever
    root = tmp_path / "one"
    root.mkdir()
    (root / "mod.py").write_text("\n\n".join(
        f"def price_{i}(x):\n" + "\n".join(f"    y{j} = x * {j}  # price" for j in range(60))
        + "\n    return y0" for i in range(6)))
    index = RepoIndex.build(root, HashEmbedder(64), cache_dir=tmp_path / "c")
    capped = Retriever(index).search("price", 20)
    free = Retriever(index, max_per_file=0).search("price", 20)
    assert len(capped) == 2 and len(free) > 2


def test_plan_regions_never_offers_docs_or_packaging():
    files = {"docs/conf.py": "project = 'x'\n", "setup.py": "setup()\n", "pkg/a.py": "a = 1\n"}
    hits = [_hit("docs/conf.py", 1, 1), _hit("setup.py", 1, 1), _hit("pkg/a.py", 1, 1)]
    shown, regions = plan_regions(hits, _Index(files), k=3)
    assert [r.path for r in regions] == ["pkg/a.py"]
    assert [h.chunk.path for h in shown] == ["pkg/a.py"]


def test_regions_never_begin_or_end_on_a_blank_line():
    """A fenced block cannot show a trailing blank line; the splice must not
    remove lines the model was never shown."""
    from mambaagent.agent import make_region
    from mambaagent.prompts import code_block

    source = "\n\ndef f():\n    return 1\n\n\ndef g():\n    return 2\n"
    r = make_region(1, "m.py", 1, 6, source)
    assert (r.start, r.end) == (3, 4) and r.text == "def f():\n    return 1"
    shown = code_block(r.text, "python").split("\n")[1:-1]
    assert "\n".join(shown) == r.text          # the model sees exactly the region
    assert make_region(1, "m.py", 5, 6, source) is None


def test_reindent_ignores_a_leading_column_zero_comment():
    original = "    def area(self):\n        return self.w * self.h"
    new = "# fixed\n    def area(self):\n        return self.w + self.h\n"
    assert reindent(original, new) == new


def test_reindent_repairs_a_dedented_rewrite_with_comments():
    original = "    def area(self):\n        return self.w * self.h"
    new = "# fixed\ndef area(self):\n    return self.w + self.h\n"
    assert reindent(original, new) == ("    # fixed\n    def area(self):\n"
                                       "        return self.w + self.h\n")


def test_resembles_separates_a_fix_from_another_region():
    from mambaagent.edits import resembles
    region = "\n".join(f"def f{i}(x):\n    return x + {i}" for i in range(4))
    other = "\n".join(f"def g{i}(y):\n    return y * {i} - 1" for i in range(4))
    assert resembles(region, region.replace("x + 2", "x - 2"))
    assert not resembles(region, other)
    assert resembles("a = 1", "b = 2")  # too short to judge


# ------------------------------------------------------------------ retries

WRONG_FIX = "price * (1 + percent / 50)"


def test_region_numbers_are_stable_and_edited_regions_stay_offered(shop, tmp_path):
    """The retry prompt replays the previous answer, so its numbers must still
    mean the same code: a verbatim repeat must hit the same span again."""
    answers = []

    def wrong_then_repeat(prompt):
        if not answers:
            for n, path, body in regions_in(prompt):
                if path == "shop/pricing.py" and BUG in body:
                    fixed = body.replace(BUG, WRONG_FIX)
                    answers.append(f"EDIT [{n}]\n```python\n{fixed}```\n")
                    break
            else:
                answers.append("no idea")
        return answers[0]

    agent, llm = region_agent(shop, tmp_path, wrong_then_repeat, max_retries=2)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    a1, a2 = result.attempts[0], result.attempts[1]
    assert a1.stage == "exec" and a1.edited_regions
    target = a1.edited_regions[0]
    assert target in a2.regions                 # still on offer on turn 2
    assert a2.edited_regions == [target]        # the repeat hit the same span
    n = number_of(llm.prompts[0], "shop/pricing.py", BUG)
    assert number_of(llm.prompts[1], "shop/pricing.py", BUG) == n  # same number
    assert a2.repeated
    shutil.rmtree(result.workdir)


def test_an_unchanged_region_is_not_an_edit(shop, tmp_path):
    def echo(prompt):
        for n, path, body in regions_in(prompt):
            if path == "shop/pricing.py" and BUG in body:
                return f"EDIT [{n}]\n```python\n{body}```\n"
        return "no idea"

    agent, _ = region_agent(shop, tmp_path, echo, max_retries=0)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    a = result.attempts[0]
    assert a.stage == "validate" and "is unchanged" in a.summary
    assert a.edited_regions == [] and a.edited == []
    shutil.rmtree(result.workdir)


def test_code_for_one_region_is_not_spliced_into_another(shop, tmp_path):
    def misnumbered(prompt):
        regions = regions_in(prompt)
        target = next(n for n, path, body in regions if BUG in body)
        other = next(n for n, path, body in regions if n != target)
        body = next(b for n, p, b in regions if n == target)
        return f"EDIT [{other}]\n```python\n{body.replace(BUG, FIX)}```\n"

    agent, _ = region_agent(shop, tmp_path, misnumbered, max_retries=0)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    a = result.attempts[0]
    assert a.stage == "validate" and "is not a rewrite of region" in a.summary
    assert a.edited_regions == []
    shutil.rmtree(result.workdir)


def test_an_answer_in_the_prompts_own_header_style_is_accepted():
    text = "### [2] box.py  lines 5-6  (EDITABLE)\n```python\nx = 1\n```\n"
    assert [(e.rid, e.content) for e in parse_region_edits(text)] == [(2, "x = 1\n")]
    # but a bare "[2]" in prose is not a header
    with pytest.raises(EditError):
        parse_region_edits("See [2] above.\n```python\nx = 1\n```\n")


# ------------------------------------------------------------------ function unit
#
# The model writes the corrected function; it is placed by name (or, for part
# of a function too long to show whole, by the lines it matches) among the
# regions it was shown. The pilot of the region format failed on labels,
# echoed regions and replies cut off at the token limit (journal §25.17).

from mambaagent.placement import (
    apply_placements,
    definitions,
    place_code,
    similarity,
)

SHAPES = textwrap.dedent('''\
    import math


    def area(r):
        """Area of a circle."""
        return math.pi * r ** 2


    class Square:
        def __init__(self, side):
            self.side = side

        @property
        def area(self):
            return self.side * self.side

        def perimeter(self):
            return 4 * self.side


    class Rect:
        def __init__(self, w, h):
            self.w = w
            self.h = h

        def perimeter(self):
            return 2 * (self.w + self.h)


    def long_one(xs):
        total = 0
        for x in xs:
            total += x
        total = total * 2
        total = total - 1
        total = total + 3
        return total
    ''')


def shapes_regions(*spans):
    return [Region(i, "shapes.py", s, e, region_text(SHAPES, s, e))
            for i, (s, e) in enumerate(spans, 1)]


ALL = shapes_regions((1, len(SHAPES.splitlines())))


def fenced(code):
    return f"Here is the fix:\n```python\n{textwrap.dedent(code)}```\nDone."


def placed(reply, regions=ALL):
    pls, dropped = place_code(reply, regions, {"shapes.py": SHAPES})
    return pls, dropped, (apply_placements(SHAPES, pls) if pls else SHAPES)


def test_a_function_is_placed_by_its_name():
    pls, dropped, out = placed(fenced('''\
        def area(r):
            """Area of a circle."""
            return math.pi * r * r
        '''))
    assert [p.target for p in pls] == ["function area"] and not dropped
    assert "return math.pi * r * r" in out and "return self.side * self.side" in out
    assert out.count("\n") == SHAPES.count("\n")


def test_a_method_written_at_column_zero_is_indented_back():
    pls, _, out = placed(fenced('''\
        def perimeter(self):
            return 4 * self.side + 0
        '''))
    assert len(pls) == 1 and pls[0].target == "function perimeter"
    # Two methods share the name; the one the rewrite resembles is replaced.
    assert "        return 4 * self.side + 0\n" in out
    assert "        return 2 * (self.w + self.h)\n" in out


def test_a_left_off_decorator_stays_in_place():
    pls, _, out = placed(fenced('''\
        def area(self):
            return self.side ** 2
        '''))
    assert pls[0].target == "function area"
    assert "    @property\n    def area(self):\n        return self.side ** 2\n" in out


def test_a_class_holding_one_method_stands_for_that_method():
    _, _, out = placed(fenced('''\
        class Rect:
            def perimeter(self):
                return 2 * self.w + 2 * self.h
        '''))
    assert "return 2 * self.w + 2 * self.h" in out
    assert "self.h = h" in out  # __init__ was not deleted


def test_a_function_only_partly_shown_is_placed_by_its_lines():
    lines = SHAPES.splitlines()
    start = next(i for i, ln in enumerate(lines, 1) if ln.startswith("def long_one"))
    part = shapes_regions((start + 2, start + 5))  # the loop and one statement
    # Writing the whole function would replace lines the model never saw.
    pls, dropped, _ = placed(fenced('''\
        def long_one(xs):
            total = 0
            for x in xs:
                total -= x
            total = total * 2
            total = total - 1
            total = total + 3
            return total
        '''), part)
    assert not pls and "only partly shown" in dropped[0]
    # The lines shown, rewritten, are placed where they match.
    pls, dropped, out = placed(fenced('''\
            for x in xs:
                total -= x
            total = total * 2
        '''), part)
    assert [p.target for p in pls] == [f"lines {start + 2}-{start + 4} of shapes.py"]
    assert "        total -= x\n" in out and "    total = total - 1\n" in out


def test_lines_that_match_two_places_are_refused():
    source = "def a(x):\n    y = x + 1\n    return y\n\n\ndef b(x):\n    y = x + 1\n    return y\n"
    regions = [Region(1, "m.py", 1, 8, region_text(source, 1, 8))]
    pls, dropped = place_code("```\n    y = x + 2\n    return y\n```", regions, {"m.py": source})
    assert not pls and "more than one place" in dropped[0]


def test_a_test_function_is_refused_as_read_only():
    pls, dropped, _ = placed(fenced('''\
        def test_area():
            assert area(1) == 3
        '''))
    assert not pls and "is a test, and tests are read-only" in dropped[0]


def test_code_outside_the_shown_regions_is_not_touched():
    only_square = shapes_regions((10, 19))
    pls, _, _ = placed(fenced('''\
        def area(r):
            return 0
        '''), only_square)
    # `area` exists twice; only Square.area (shown) is a candidate, and a
    # module function written for it does not resemble it enough.
    assert all(p.start >= 10 and p.end <= 19 for p in pls)
    assert not pls or pls[0].target == "function area"


def test_unchanged_echoes_are_dropped_and_reported_only_when_nothing_else_is_left():
    echo = fenced('''\
        def area(r):
            """Area of a circle."""
            return math.pi * r ** 2
        ''')
    pls, dropped, _ = placed(echo)
    assert not pls and dropped == ["function area is unchanged"]
    fix = fenced('''\
        def perimeter(self):
            return 2 * (self.w - self.h)
        ''')
    pls, dropped, _ = placed(echo + "\n" + fix)
    assert [p.target for p in pls] == ["function perimeter"] and not dropped


def test_a_reply_cut_off_keeps_its_complete_blocks():
    reply = fenced('''\
        def area(r):
            return math.pi * r * r
        ''') + "\n```python\ndef perimeter(self):\n    return 4 *"
    pls, dropped, _ = placed(reply)
    assert [p.target for p in pls] == ["function area"]
    assert dropped == ["the last code block was cut off"]
    with pytest.raises(EditError, match="cut off"):
        placed("```python\ndef area(r):\n    return")


def test_a_reply_without_a_fence_is_accepted_when_it_is_only_code():
    pls, _, _ = placed("def area(r):\n    return math.pi * r * r\n")
    assert [p.target for p in pls] == ["function area"]
    with pytest.raises(EditError, match="no code block"):
        placed("The bug is in area; it should square r.")


def test_region_labels_and_imports_in_a_reply_are_ignored():
    pls, dropped, out = placed("EDIT [7]\n" + fenced('''\
        import math

        def area(r):
            """Area of a circle."""
            return math.pi * r * r
        '''))
    assert [p.target for p in pls] == ["function area"] and not dropped
    assert out.count("import math") == 1


def test_similarity_ignores_whitespace():
    assert similarity("a  = 1\n", "    a = 1") == 1.0
    assert similarity("return x + 1", "return x - 1") > 0.7
    assert [d.name for d in definitions(SHAPES)][:3] == ["area", "Square", "__init__"]


def function_agent(root, tmp_path, answer, **cfg):
    index = RepoIndex.build(root, HashEmbedder(128), cache_dir=tmp_path / "cache")
    llm = AnswerLLM(answer)
    agent = Agent(index=index, retriever=Retriever(index, max_per_file=0),
                  packer=PromptPacker(HeuristicCounter(), 8192, 1024),
                  llm=llm, sandbox=LocalSandbox(timeout=30),
                  config=AgentConfig(edit_unit="function", top_k=4, **cfg),
                  test_command=f"{sys.executable} -m unittest discover -s tests -t .",
                  targets=[])
    return agent, llm


def test_agent_fixes_a_bug_given_only_the_function(shop, tmp_path):
    def the_function(prompt):
        assert "EDIT [" not in prompt.split("## Output format")[1]
        return ("```python\ndef discounted_price(price, percent):\n"
                f'    """Price after a percentage discount."""\n    return {FIX}\n```\n')

    agent, _ = function_agent(shop, tmp_path, the_function)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    assert result.success and len(result.attempts) == 1
    a = result.attempts[0]
    assert a.edited == ["shop/pricing.py"] and len(a.edited_spans) == 1
    assert a.edited_regions and set(a.edited_regions) <= set(a.regions)
    changed = [ln for ln in result.diff.splitlines()
               if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
    assert changed == [f"-    return {BUG}", f"+    return {FIX}"]
    shutil.rmtree(result.workdir)


def test_agent_tells_the_model_a_test_is_read_only(shop, tmp_path):
    def the_test(prompt):
        return ("```python\ndef test_discounted_price(self):\n"
                "    self.assertEqual(discounted_price(200, 25), 250.0)\n```\n")

    agent, llm = function_agent(shop, tmp_path, the_test, max_retries=1)
    result = agent.run("test_discounted_price fails: AssertionError: 250.0 != 150")
    first = result.attempts[0]
    assert not result.success and first.stage == "validate" and not first.edited
    assert "tests are read-only" in llm.prompts[1]
    assert "complete corrected function" in llm.prompts[1]
    shutil.rmtree(result.workdir)


def test_function_packing_differs_from_region_packing_only_in_instructions():
    regions = [region(1, 1, 4), region(2, 6, 9)]
    packer = PromptPacker(HeuristicCounter(), budget=4000, max_new_tokens=500)
    by_region = packer.pack("t", [], {}, [], regions=regions)
    by_function = packer.pack("t", [], {}, [], regions=regions, unit="function")
    assert [r.id for r in by_region.regions] == [r.id for r in by_function.regions]
    assert by_region.user.split("## Output format")[0] == \
        by_function.user.split("## Output format")[0]
    assert "EDIT [1]" in by_region.user and "EDIT [" not in by_function.user
    assert "from its `def` line to its last line" in by_function.user
    assert "The code you may change is in regions [1], [2]." in by_function.user
    with pytest.raises(ValueError):
        packer.pack("t", [], {}, [], regions=regions, unit="file")
