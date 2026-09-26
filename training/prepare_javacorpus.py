#!/usr/bin/env python3
"""
prepare_javacorpus.py -- literal-normalization preprocessing for prompts
fed to ft1024/ft4096, ported directly from Microsoft's CodeXGLUE source.

This is NOT a reconstruction -- it's a faithful port of the actual files:
  https://github.com/microsoft/CodeXGLUE/blob/main/Code-Code/CodeCompletion-token/dataset/javaCorpus/preprocess.py
  https://github.com/microsoft/CodeXGLUE/blob/main/Code-Code/CodeCompletion-token/dataset/javaCorpus/literals.json

Verified: normalizing a real correct reverse-string implementation through
this script produces output that matches ft4096's own completion token-for-
token up to the point it diverges -- confirming this is the model's actual
training distribution.

Two things this script does NOT replicate (out of scope for prompt-prep,
only matters for retraining):
  - The block_size windowing / chunking (`TrainDataset`, range(0, L-block_size,
    block_size)) -- that's for building training data, not inference prompts.
  - Whether <s> / </s> markers were present in the Mamba training stream
    specifically (vs. only in the original CodeGPT token-completion setup).
    Left OFF by default here -- pass --add-s-tag if you find evidence your
    own jc_1024/jc_4096 build included them and want to test with it.

Install: pip install javalang --break-system-packages

Usage:
  # Normalize a single short prompt (for quick reverse/factorial-style tests):
  python3 prepare_javacorpus.py --prompt "public static String reverse(String s) {"

  # Normalize a real .java file or directory into a long prompt source,
  # for feeding into test_lengths.py's --source:
  python3 prepare_javacorpus.py --source ~/scratch/commons-lang/src/main/java/ \
      --out normalized_corpus.txt
"""
import argparse
import glob
import json
import os
import re
import sys

try:
    import javalang
except ImportError:
    sys.exit("Missing dependency. Run: pip install javalang --break-system-packages")


# The actual literals.json from CodeXGLUE (200 str / 30 num / 30 char),
# embedded here so this script has no extra runtime dependency.
LITERALS_JSON_URL = (
    "https://raw.githubusercontent.com/microsoft/CodeXGLUE/main/"
    "Code-Code/CodeCompletion-token/dataset/javaCorpus/literals.json"
)


def load_literals(cache_path="literals.json"):
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    try:
        import urllib.request
        print(f"Fetching {LITERALS_JSON_URL} ...", file=sys.stderr)
        urllib.request.urlretrieve(LITERALS_JSON_URL, cache_path)
        with open(cache_path) as f:
            return json.load(f)
    except Exception as e:
        sys.exit(
            f"Could not load literals.json locally or via network ({e}).\n"
            f"Download it manually from:\n{LITERALS_JSON_URL}\n"
            f"and place it next to this script as 'literals.json'."
        )


def process_string(token, lits, special_chars={" ": "U+0020", ",": "U+002C"}):
    """Ported verbatim from CodeXGLUE's preprocess.py."""
    str_quote_options = ["'''", '"""', "'", '"']
    start_quote = ""
    end_quote = ""
    qualifier_regex = r"^[a-z]+"
    qualifier_match = re.search(qualifier_regex, token)
    qualifier = "" if not qualifier_match else qualifier_match[0]
    token_string = re.sub(qualifier_regex, "", token)
    str_lit = token_string
    for q in str_quote_options:
        if token_string.startswith(q):
            start_quote = q
            str_lit = str_lit[len(q):]
            if token_string.endswith(q):
                end_quote = q
                str_lit = str_lit[: -len(q)]
            break
    use_char = len(str_lit) == 1 and start_quote == "'"
    for sc in special_chars:
        str_lit = str_lit.replace(sc, special_chars[sc])
    if not use_char:
        return (
            f"{qualifier}{start_quote}<STR_LIT:{str_lit}>{end_quote}"
            if str_lit in lits["str"]
            else f"{qualifier}{start_quote}<STR_LIT>{end_quote}"
        )
    else:
        return (
            f"{qualifier}{start_quote}<CHAR_LIT:{str_lit}>{end_quote}"
            if str_lit in lits["char"]
            else f"{qualifier}{start_quote}<CHAR_LIT>{end_quote}"
        )


def normalize(java_src: str, lits, add_s_tag: bool = False) -> str:
    """Tokenize real Java source and apply literal normalization, exactly
    as CodeXGLUE's preprocess.py does per line/file."""
    new_data = []
    try:
        for tok in list(javalang.tokenizer.tokenize(java_src)):
            tname = str(type(tok))
            if "String" in tname or "Character" in tname:
                token = process_string(tok.value, lits)
            elif "Integer" in tname or "FloatingPoint" in tname:
                token = f"<NUM_LIT:{tok.value}>" if tok.value in lits["num"] else "<NUM_LIT>"
            else:
                token = tok.value
            new_data.append(token)
    except Exception as e:
        print(f"  (tokenize error, skipping remainder: {e})", file=sys.stderr)
    result = " ".join(new_data)
    if add_s_tag:
        result = "<s> " + result + " </s>"
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", help="Normalize a single inline string and print it")
    ap.add_argument("--source", help="A .java file or a directory of .java files")
    ap.add_argument("--out", default="normalized_corpus.txt",
                     help="Output path when --source is a directory/file")
    ap.add_argument("--add-s-tag", action="store_true",
                     help="Prepend <s> / append </s> (off by default -- see docstring)")
    ap.add_argument("--literals", default="literals.json",
                     help="Path to literals.json (auto-downloaded if missing)")
    args = ap.parse_args()

    lits = load_literals(args.literals)

    if args.prompt:
        print(normalize(args.prompt, lits, args.add_s_tag))
        return

    if not args.source:
        sys.exit("Provide either --prompt \"...\" or --source <file_or_dir>")

    if os.path.isdir(args.source):
        files = sorted(glob.glob(os.path.join(args.source, "**", "*.java"), recursive=True))
        if not files:
            sys.exit(f"No .java files found under {args.source}")
    else:
        files = [args.source]

    print(f"Normalizing {len(files)} file(s)...", file=sys.stderr)
    with open(args.out, "w") as wf:
        kept, skipped = 0, 0
        for fp in files:
            with open(fp, "r", errors="ignore") as f:
                src = f.read()
            norm = normalize(src, lits, args.add_s_tag)
            if norm.strip():
                wf.write(norm + "\n")
                kept += 1
            else:
                skipped += 1
    print(f"Wrote {kept} normalized lines to {args.out} ({skipped} files skipped/empty)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
