from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_dummy_training(tmp_path):
    root = Path(__file__).resolve().parents[1]
    npz = tmp_path / "dummy.npz"
    out = tmp_path / "ckpt"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts_repro/11_make_dummy_data.py"),
            "--output",
            str(npz),
            "--num_samples",
            "40",
            "--embedding_dim",
            "16",
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts_repro/04_train_matching_head.py"),
            "--npz",
            str(npz),
            "--task",
            "binary_matching",
            "--epochs",
            "1",
            "--batch_size",
            "8",
            "--output_dir",
            str(out),
        ],
        cwd=root,
        check=True,
    )
    assert (out / "best.pt").exists()
