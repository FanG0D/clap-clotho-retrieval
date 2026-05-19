#!/usr/bin/env python
"""Download Clotho v2.1 files from Zenodo with resumable wget."""

from __future__ import annotations

import argparse
import hashlib
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.utils import setup_logging

LOGGER = logging.getLogger(__name__)

FILES = {
    "clotho_audio_development.7z": {
        "url": "https://zenodo.org/records/4783391/files/clotho_audio_development.7z?download=1",
        "md5": "c8b05bc7acdb13895bb3c6a29608667e",
        "split": "development",
    },
    "clotho_audio_validation.7z": {
        "url": "https://zenodo.org/records/4783391/files/clotho_audio_validation.7z?download=1",
        "md5": "7dba730be08bada48bd15dc4e668df59",
        "split": "validation",
    },
    "clotho_audio_evaluation.7z": {
        "url": "https://zenodo.org/records/4783391/files/clotho_audio_evaluation.7z?download=1",
        "md5": "4569624ccadf96223f19cb59fe4f849f",
        "split": "evaluation",
    },
    "clotho_captions_development.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_captions_development.csv?download=1",
        "md5": "d4090b39ce9f2491908eebf4d5b09bae",
        "split": "development",
    },
    "clotho_captions_validation.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_captions_validation.csv?download=1",
        "md5": "5879e023032b22a2c930aaa0528bead4",
        "split": "validation",
    },
    "clotho_captions_evaluation.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_captions_evaluation.csv?download=1",
        "md5": "1b16b9e57cf7bdb7f13a13802aeb57e2",
        "split": "evaluation",
    },
    "clotho_metadata_development.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_metadata_development.csv?download=1",
        "md5": "170d20935ecfdf161ce1bb154118cda5",
        "split": "development",
    },
    "clotho_metadata_validation.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_metadata_validation.csv?download=1",
        "md5": "2e010427c56b1ce6008b0f03f41048ce",
        "split": "validation",
    },
    "clotho_metadata_evaluation.csv": {
        "url": "https://zenodo.org/records/4783391/files/clotho_metadata_evaluation.csv?download=1",
        "md5": "13946f054d4e1bf48079813aac61bf77",
        "split": "evaluation",
    },
    "LICENSE": {
        "url": "https://zenodo.org/records/4783391/files/LICENSE?download=1",
        "md5": None,
        "split": "all",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data_repro/clotho_v2")
    parser.add_argument("--splits", nargs="+", default=["all"], choices=["development", "validation", "evaluation", "all"])
    parser.add_argument("--check_md5", action="store_true")
    parser.add_argument("--force", action="store_true", help="Download even if the target file already exists")
    parser.add_argument("--downloader", choices=["wget", "aria2c"], default="wget")
    parser.add_argument("--wget_bin", default="wget")
    parser.add_argument("--aria2c_bin", default="aria2c")
    return parser.parse_args()


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def selected_files(splits: list[str]) -> dict[str, dict[str, str | None]]:
    if "all" in splits:
        wanted = {"development", "validation", "evaluation", "all"}
    else:
        wanted = set(splits) | {"all"}
    return {name: meta for name, meta in FILES.items() if meta["split"] in wanted}


def download_file(args: argparse.Namespace, url: str, output_path: Path) -> None:
    if args.downloader == "aria2c":
        cmd = [
            args.aria2c_bin,
            "-c",
            "-x",
            "8",
            "-s",
            "8",
            "--max-tries=10",
            "--retry-wait=10",
            "--timeout=60",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "-d",
            str(output_path.parent),
            "-o",
            output_path.name,
            url,
        ]
    else:
        cmd = [args.wget_bin, "-c", "--tries=10", "--timeout=60", "-O", str(output_path), url]
    LOGGER.info("Downloading %s", output_path.name)
    subprocess.run(cmd, check=True)


def main() -> None:
    setup_logging()
    args = parse_args()
    root = Path(args.root)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (root / "audio").mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(parents=True, exist_ok=True)

    failures = []
    for file_name, meta in selected_files(args.splits).items():
        output_path = raw_dir / file_name
        expected_md5 = meta["md5"]
        if output_path.exists() and not args.force:
            if args.check_md5 and expected_md5:
                actual = md5sum(output_path)
                if actual == expected_md5:
                    LOGGER.info("Skipping existing verified file: %s", output_path)
                    continue
                LOGGER.warning("Existing file has wrong MD5: %s expected=%s actual=%s", output_path, expected_md5, actual)
            else:
                LOGGER.info("Skipping existing file: %s", output_path)
                continue
        try:
            download_file(args, str(meta["url"]), output_path)
            if args.check_md5 and expected_md5:
                actual = md5sum(output_path)
                if actual != expected_md5:
                    raise RuntimeError(f"MD5 mismatch for {file_name}: expected {expected_md5}, got {actual}")
                LOGGER.info("MD5 verified: %s", file_name)
        except Exception as exc:
            LOGGER.error("Failed to download %s: %s", file_name, exc)
            failures.append(file_name)

    if failures:
        raise SystemExit(f"Failed files: {', '.join(failures)}")
    LOGGER.info("Clotho download step completed")


if __name__ == "__main__":
    main()
