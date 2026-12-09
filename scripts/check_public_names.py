"""Reject retired identifier tokens in the paths and contents of tracked files."""

import hashlib
import os
import re
import subprocess
import sys

# Store the digest so the check itself can be published.
RETIRED = "f844ad6231ada5aa202a39fe48b28f113d32dfb0ab109e3d75110335b462e1a0"
WORDS = re.compile(rb"[a-zA-Z]+")
PARTS = re.compile(rb"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+")


def retired(word: bytes) -> bool:
    return len(word) == 3 and hashlib.sha256(word.lower()).hexdigest() == RETIRED


def contains_retired_name(data: bytes) -> bool:
    for match in WORDS.finditer(data):
        word = match.group()
        if retired(word) or any(retired(part) for part in PARTS.findall(word)):
            return True
    return False


def main() -> int:
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"])
    failed = False
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        mode, oid, _ = metadata.split()
        # Gitlinks identify external repositories. Only their paths belong to this tree.
        blob = b"" if mode == b"160000" else subprocess.check_output(["git", "cat-file", "blob", oid])
        if contains_retired_name(path) or contains_retired_name(blob):
            print(f"Retired public identifier in {os.fsdecode(path)!r}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
