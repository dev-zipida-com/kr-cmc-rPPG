"""Coverage and arithmetic checks on the supplement reader without participant data."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import reproduce


def test_a_changed_supplement_fails_its_checksum(tmp_path):
    digests = {}
    for name in reproduce.FILES:
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    (tmp_path / "validation_manifest.json").write_text(json.dumps({"format": 1, "sha256": digests}))
    reproduce.check_manifest(tmp_path)
    (tmp_path / "oof_errors.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        reproduce.check_manifest(tmp_path)


def test_privacy_percentages_use_their_own_denominators(tmp_path):
    rows = [(k, 4, 10, 2, 1) for k in (1.0, 0.3, 0.1, 0.02)]
    counts = pd.DataFrame(rows, columns=["keep_ratio", "participants", "trials", "detected", "correct"])
    path = tmp_path / "privacy_counts.csv"
    counts.to_csv(path, index=False)
    r = reproduce.privacy_metrics(tmp_path, 4, 10)
    assert r.coefficients.tolist() == [64, 19, 6, 1]
    assert r.iloc[-1][["detection_pct", "accuracy_detected_pct", "overall_pct"]].tolist() == [20, 50, 10]
    counts.loc[0, "correct"] = 3
    counts.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Invalid counts"):
        reproduce.privacy_metrics(tmp_path, 4, 10)
