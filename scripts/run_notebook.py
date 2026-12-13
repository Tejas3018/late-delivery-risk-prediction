"""Build notebooks/01_training.ipynb from its percent-format source and execute it locally.

Usage (from project root):  .venv\\Scripts\\python.exe scripts\\run_notebook.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import main as build  # noqa: E402

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

src, dst = ROOT / "notebooks" / "01_training.py", ROOT / "notebooks" / "01_training.ipynb"
build(str(src), str(dst))
nb = nbformat.read(dst, as_version=4)
start = time.time()
try:
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(dst.parent)}}).execute()
finally:
    nbformat.write(nb, dst)  # keep outputs (also of a failing run) for inspection
print(f"executed in {time.time() - start:.0f}s")
