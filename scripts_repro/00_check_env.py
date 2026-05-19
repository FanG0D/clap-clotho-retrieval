#!/usr/bin/env python
"""Check the local CLAP reproduction environment."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_import(name: str) -> str:
    if name == "laion_clap":
        if importlib.util.find_spec(name) is None:
            return "FAILED (ModuleNotFoundError: No module named 'laion_clap')"
        try:
            version = importlib.metadata.version("laion-clap")
        except Exception:
            version = "unknown"
        return f"OK ({version}; import deferred to avoid checkpoint/tokenizer downloads)"
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        return f"OK ({version})"
    except Exception as exc:
        return f"FAILED ({exc.__class__.__name__}: {exc})"


def main() -> None:
    print(f"Python version: {platform.python_version()}")
    print(f"Python executable: {sys.executable}")
    print(f"Platform: {platform.platform()}")
    try:
        import torch

        print(f"Torch version: {torch.__version__}")
        print(f"Torch CUDA: {torch.version.cuda}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU name: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"Torch import status: FAILED ({exc})")

    for package in ["laion_clap", "librosa", "soundfile", "webdataset", "gradio", "sklearn", "pandas"]:
        print(f"{package} import status: {check_import(package)}")


if __name__ == "__main__":
    main()
