from pathlib import Path

from clap_repro.clotho import build_audio_level_manifest, build_pair_manifest


def test_build_clotho_manifests(tmp_path: Path):
    audio_dir = tmp_path / "audio" / "development"
    audio_dir.mkdir(parents=True)
    for name in ["a.wav", "b.wav"]:
        (audio_dir / name).write_bytes(b"dummy")

    captions_csv = tmp_path / "raw" / "clotho_captions_development.csv"
    captions_csv.parent.mkdir()
    captions_csv.write_text(
        "\n".join(
            [
                "file_name,caption_1,caption_2,caption_3,caption_4,caption_5",
                "a.wav,a sound one,a sound two,a sound three,a sound four,a sound five",
                "b.wav,b sound one,b sound two,b sound three,b sound four,b sound five",
            ]
        ),
        encoding="utf-8",
    )

    pair_rows, missing_rows = build_pair_manifest(captions_csv, audio_dir, "development")
    audio_rows = build_audio_level_manifest(pair_rows)

    assert not missing_rows
    assert len(pair_rows) == 10
    assert len(audio_rows) == 2
    assert {row["split"] for row in pair_rows} == {"train"}
    assert all(len(row["captions"]) == 5 for row in audio_rows)
