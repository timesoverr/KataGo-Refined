"""Recount the two published snapshots with Python 3.9+ and Git, without a checkout switch.

Uses the complete Git objects from a normal clone. Alternatively, supply two
source archives with --zips UPSTREAM.zip REFINED.zip. No code is executed
from the archives. The script never fetches revisions from the network.
"""
import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "7c2d949c89872bcb040e8ee1189cd3193ee4a3bb"
REFINED = "45e1a4554e8604ac79f73ca8e13983062ac90c24"
EXTENSIONS = {
    ".h", ".hpp", ".cpp", ".cc", ".c", ".cu", ".cuh", ".hip", ".inc", ".inl",
    ".swift", ".opencl", ".mm", ".metal", ".def", ".tpp", ".hxx", ".ipp",
    ".cl", ".cxx", ".m",
}
SKIP = {"external", "tests", "configs"}

# Retain strings, including raw strings with embedded device code. Mask only
# comments, preserving the line count of multiline comments.
TOKEN = re.compile(
    r'''R"(?P<tag>[^()\s\\]{0,16})\(.*?\)(?P=tag)"|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|(?P<com>//[^\n]*|/\*.*?\*/)|[0-9]+(?:'[0-9]+)+''',
    re.S,
)


def is_engine_file(path):
    parts = path.parts
    return (len(parts) > 1 and parts[0] == "cpp" and parts[1] not in SKIP
            and path.suffix in EXTENSIONS)


def count_lines(content):
    def mask(match):
        if match["com"]:
            return " " + "\n" * match[0].count("\n")
        return match[0]

    code = TOKEN.sub(mask, content.decode("utf-8"))
    return sum(bool(line.strip()) for line in code.splitlines())


def git(*args, data=None):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", "--no-replace-objects", *args], cwd=ROOT, input=data,
        stdout=subprocess.PIPE, check=True, env=env,
    ).stdout


def git_sources(revision):
    entries = []
    for row in git("ls-tree", "-rz", revision, "--", "cpp/").split(b"\0"):
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        _, kind, oid = meta.split()
        path = PurePosixPath(name.decode("utf-8"))
        if kind == b"blob" and is_engine_file(path):
            entries.append((path, oid))

    # Read the stored Git bytes, independent of autocrlf and local edits.
    stream = git("cat-file", "--batch", data=b"".join(oid + b"\n" for _, oid in entries))
    offset = 0
    for path, oid in entries:
        newline = stream.index(b"\n", offset)
        actual, kind, size = stream[offset:newline].split()
        if actual != oid or kind != b"blob":
            raise ValueError(f"Missing object for {path}")
        start = newline + 1
        end = start + int(size)
        if stream[end:end+1] != b"\n":
            raise ValueError(f"Incomplete object for {path}")
        yield path, stream[start:end]
        offset = end + 1


def zip_sources(file):
    with ZipFile(file) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            # GitHub adds a single top-level directory to its source archives.
            if not parts or entry.is_dir():
                continue
            path = PurePosixPath(*(parts if parts[0] == "cpp" else parts[1:]))
            if is_engine_file(path):
                yield path, archive.read(entry)


def inventory(files):
    counts = Counter()
    seen = set()
    for path, content in files:
        if path in seen:
            raise ValueError(f"Duplicate file {path}")
        seen.add(path)
        group = path.parts[1] if len(path.parts) > 2 else "(entry points)"
        counts[group] += count_lines(content)
    if not seen:
        raise ValueError("No first-party engine sources found under cpp/")
    return counts, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zips", nargs=2, type=Path, metavar=("UPSTREAM", "REFINED"))
    args = parser.parse_args()
    if args.zips:
        samples = [inventory(zip_sources(file)) for file in args.zips]
    else:
        samples = [inventory(git_sources(rev)) for rev in (UPSTREAM, REFINED)]
    (old, n_old), (new, n_new) = samples
    print(f"{'Source group':22} {'Upstream':>10} {'Refined':>10} {'Removed':>10}")
    for group in sorted(old.keys() | new.keys()):
        print(f"{group:22} {old[group]:10,d} {new[group]:10,d} {old[group]-new[group]:10,d}")
    a, b = sum(old.values()), sum(new.values())
    print(f"{'Total':22} {a:10,d} {b:10,d} {a-b:10,d}")
    print(f"Engine files {n_old} -> {n_new}. Reduction {(a-b)/a:.5%}.")
    if (n_old, a, n_new, b) != (226, 102822, 238, 87375):
        sys.exit("These counts differ from the published comparison. Check the input revisions.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit("Both Git snapshots are required. Use a full clone or pass --zips.")
