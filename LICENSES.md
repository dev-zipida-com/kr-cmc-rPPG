# Licences in this repository

This repository mixes code under two licences. The licence of a file is determined by its folder:

| Path | Licence | Notes |
|---|---|---|
| everything **outside** `third_party/` (`benchmark/`, `analysis/`, `privacy/`, `checkpoints/*.py`, `tools/`, `tests/`, docs, configs) | **MIT** ([`LICENSE`](LICENSE)), Copyright (c) 2026 ZIPIDA and GIST | New code written for KR-CMC-rPPG. It may *call* the toolbox code below, but contains no copy of it. |
| `third_party/rPPG-Toolbox/` | **Responsible AI Source Code License v1.1** ([`third_party/rPPG-Toolbox/LICENSE`](third_party/rPPG-Toolbox/LICENSE), verbatim upstream text) | KR-CMC-rPPG adaptation of [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) at commit `b7500b8`. Changes are listed in [`NOTICE.md`](third_party/rPPG-Toolbox/NOTICE.md) and [`CHANGES/`](third_party/rPPG-Toolbox/CHANGES). The **use restrictions of Section 3.2** (no inference of health/medical conditions or age, no insurance decisions, no diagnosis without human oversight, no surveillance or criminal prediction) apply: see [`USE_RESTRICTIONS.md`](third_party/rPPG-Toolbox/USE_RESTRICTIONS.md). |

Running the benchmark executes the RAIL-licensed toolbox code, so in practice **anyone running the
benchmark is bound by the RAIL Section 3.2 restrictions**, even though the scripts that drive it are MIT.
If you copy code out of `third_party/rPPG-Toolbox/` into another file, that file becomes a derivative
work under RAIL v1.1, not MIT.

## Not covered by either licence

* **Study data** are distributed separately under the terms of the dataset record. The code licences apply only to software.
* **Model weights** are not part of this repository. Users train the KR-CMC-rPPG models themselves with the
  provided configs. The official rPPG-Toolbox weights used for two Table 8 rows are linked, with their sha256
  in [`checkpoints/checkpoints_manifest.csv`](checkpoints/checkpoints_manifest.csv), not re-hosted.
* **rPPG-Toolbox's `neural_methods/loss/PhysFormerLossComputer.py`** is not part of this repository: its header
  states that it was "modified based on" hr-cnn (GPL-3.0). The separately fetched, hash-verified upstream file
  stays under its upstream terms and is not redistributed with this repository. The KR-CMC-rPPG adaptation is applied by
  `third_party/rPPG-Toolbox/neural_methods/loss/PhysFormerLossAdapter.py` (RAIL v1.1 like the rest of that
  folder), which contains no copy of the upstream loss module. It applies `dldl-target-int-hoist-v1` in memory;
  the fetched source file remains unchanged. See the adapter entry in
  [`NOTICE.md`](third_party/rPPG-Toolbox/NOTICE.md).
* **Third-party components and datasets** referenced by the code: see
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
