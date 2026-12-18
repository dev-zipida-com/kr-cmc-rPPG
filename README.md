# A webcam dataset for remote heart rate estimation in Korean hospital-clinic adults enriched for older participants

**Dataset:** KR-CMC-rPPG (Korean Catholic Medical Center remote photoplethysmography dataset).

This repository contains the analysis and benchmark code for the data descriptor.

## Run

From the repository root, use Python 3.10 with the extracted study data, validation supplement and external datasets.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r environment/requirements-analysis.txt
python analysis/reproduce.py --dataset /data/KR-CMC-rPPG --validation /data/KR-CMC-rPPG/validation \
  --external /data/benchmarks --output ./results
```

Run `python analysis/reproduce.py --help` for the expected input layout.

## Licences

Original code is MIT licensed. The adapted rPPG-Toolbox and other third-party components have separate terms. Data access is governed by the dataset record. See [licences](LICENSES.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
