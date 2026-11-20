#!/usr/bin/env python3
"""Git clean filter to strip outputs and execution counts from Jupyter notebooks.

Uses only the Python standard library so it works identically across macOS,
Linux, and supercomputer login nodes without requiring a conda environment
or external packages (like nbconvert or nbstripout).
"""

import json
import sys


def strip_notebook(raw_bytes: bytes) -> bytes:
    if not raw_bytes.strip():
        return raw_bytes

    try:
        nb = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        # If the file is not valid JSON (e.g., merge conflict markers),
        # return raw bytes unchanged so Git does not fail.
        return raw_bytes

    if not isinstance(nb, dict) or "cells" not in nb:
        return raw_bytes

    for cell in nb.get("cells", []):
        if not isinstance(cell, dict):
            continue
        if "outputs" in cell:
            cell["outputs"] = []
        if "execution_count" in cell:
            cell["execution_count"] = None

    cleaned = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    return cleaned.encode("utf-8")


def main() -> None:
    raw_bytes = sys.stdin.buffer.read()
    sys.stdout.buffer.write(strip_notebook(raw_bytes))


if __name__ == "__main__":
    main()
