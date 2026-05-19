# Clotho v2.1

This directory stores the local Clotho v2.1 copy used by the CLAP reproduction workflow.

Expected layout:

```text
raw/
audio/
manifests/
```

Download raw files with:

```bash
python scripts_repro/12_download_clotho_v2.py --root data_repro/clotho_v2 --splits development validation evaluation --check_md5
```

Clotho audio files originate from Freesound and follow the original Freesound licenses listed in the metadata. Captions should be used with attribution for non-commercial research or coursework experiments.
