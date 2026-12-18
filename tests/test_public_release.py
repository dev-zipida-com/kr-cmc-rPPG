"""Check the official-weight manifest, README content, published results, and license/attribution notices."""

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# The dataset's earlier name, in any spelling. Tracked files may contain it only if listed below, with the reason.
OLD_NAME = re.compile(r"kr[-_ ]?rppg", re.IGNORECASE)
OLD_NAME_ALLOWED = {
    # Records the real folder name, archive names and hashes of the data release behind the published values;
    # it changes only together with the data release it describes.
    "protocol/release_identity.json",
}
MANIFEST = REPO / "checkpoints" / "checkpoints_manifest.csv"
PUBLIC_COLUMNS = ["file", "architecture", "training_data", "bytes", "sha256", "n_params"]
DOCS = ("README.md", "LICENSES.md", "THIRD_PARTY_NOTICES.md", "third_party/rPPG-Toolbox/README.md",
        "third_party/rPPG-Toolbox/NOTICE.md", "third_party/rPPG-Toolbox/USE_RESTRICTIONS.md")
# Wording that would list or offer KR-CMC-rPPG-trained weights (the public repository offers none).
WEIGHT_OFFERS = (r"\bon request\b", r"available under the dua",
                 r"dua[- ]approved", r"\bdua recipients\b", r"fold weights", r"weights \(dua\)",
                 r"trained weights are available", r"obtained the weights")


def _manifest():
    with open(MANIFEST, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def test_manifest_has_only_public_columns():
    columns, _ = _manifest()
    assert columns == PUBLIC_COLUMNS


def test_manifest_lists_only_the_official_rppg_toolbox_weights():
    _, rows = _manifest()
    assert len(rows) == 10
    assert all(row["file"].startswith("upstream:final_model_release/") for row in rows)
    assert {row["training_data"] for row in rows} == {"PURE", "UBFC-rPPG"}


def test_manifest_values_are_well_formed():
    _, rows = _manifest()
    for row in rows:
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), row["file"]
        assert int(row["bytes"]) > 0 and int(row["n_params"]) > 0, row["file"]
        assert row["file"].endswith(".pth"), row["file"]
    assert len({row["sha256"] for row in rows}) == len(rows)
    assert len({row["file"] for row in rows}) == len(rows)


def test_readme_describes_running_the_code_and_its_licences():
    text = (REPO / "README.md").read_text(encoding="utf-8").lower()
    for required in ("kr-cmc-rppg (korean catholic medical center remote photoplethysmography dataset)",
                     "analysis/reproduce.py", "mit", "third-party"):
        assert required in text
    for excluded in ("reference heart rate", "table 7", "table 8", "table 10", "figure 3"):
        assert excluded not in text


def _tracked_files():
    if not (REPO / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git checkout")
    git = ["git", "-c", f"safe.directory={REPO}", "--no-optional-locks", "-C", str(REPO), "ls-files", "-z"]
    listed = subprocess.run(git, capture_output=True, check=True).stdout.decode("utf-8")
    return [name for name in listed.split("\0") if name]


def test_the_earlier_dataset_name_is_gone_outside_the_allowlist():
    files = _tracked_files()
    matching = {name for name in files
                if OLD_NAME.search((REPO / name).read_bytes().decode("utf-8", errors="replace"))}
    assert not matching - OLD_NAME_ALLOWED, sorted(matching - OLD_NAME_ALLOWED)
    # An allowlisted file that no longer needs the old name must leave the allowlist.
    assert OLD_NAME_ALLOWED <= matching, sorted(OLD_NAME_ALLOWED - matching)


def test_table8_matches_the_committed_summary():
    import json
    metrics = json.loads((REPO / "analysis" / "release_results" / "benchmark_metrics.json").read_text())
    models = ("physnet", "physformer", "deepphys", "tscan", "efficientphys")
    expected = {f"{b['training_set']} → {b['test_set']}": [f"{b['models'][m]['table8_mae']:.2f}" for m in models]
                for b in metrics["families"].values()}
    assert len(expected) == 9
    with open(REPO / "analysis" / "release_results" / "table8.csv", newline="", encoding="utf-8") as handle:
        printed = {f"{r['training_set']} → {r['test_set']}": [r[n] for n in ("PhysNet", "PhysFormer", "DeepPhys",
                                                                            "TS-CAN", "EfficientPhys")]
                   for r in csv.DictReader(handle)}
    assert printed == expected


def test_committed_statistics_reproduce_the_printed_values():
    with open(REPO / "analysis" / "release_results" / "manuscript_r103_check.csv", newline="",
              encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) > 100
    differing = {r["quantity"]: (r["manuscript_r103"], r["reproduced"]) for r in rows if r["matches"] != "True"}
    assert not differing


@pytest.mark.parametrize("doc", DOCS)
def test_reader_facing_documents_have_no_todo_markers(doc):
    text = (REPO / doc).read_text(encoding="utf-8")
    assert not re.search(r"\bTODO\b", text)


@pytest.mark.parametrize("doc", DOCS)
def test_no_instructions_to_download_weights_from_github(doc):
    text = (REPO / doc).read_text(encoding="utf-8").lower()
    assert "gh release" not in text and "releases/download" not in text and "release asset" not in text


@pytest.mark.parametrize("doc", DOCS)
def test_documents_do_not_offer_kr_cmc_rppg_trained_weights(doc):
    text = " ".join((REPO / doc).read_text(encoding="utf-8").lower().split())
    found = [pattern for pattern in WEIGHT_OFFERS if re.search(pattern, text)]
    assert not found, found


def test_code_and_toolbox_keep_their_separate_licenses():
    assert "MIT License" in (REPO / "LICENSE").read_text(encoding="utf-8")
    toolbox = REPO / "third_party" / "rPPG-Toolbox"
    assert "Responsible Artificial Intelligence Source Code License" in (toolbox / "LICENSE").read_text()
    assert "Section 3.2" in (toolbox / "USE_RESTRICTIONS.md").read_text()


def test_published_results_hold_no_absolute_paths():
    for path in sorted((REPO / "analysis" / "release_results").iterdir()):
        text = path.read_text(encoding="utf-8")
        found = [marker for marker in ("/mnt/", "/home/", "/tmp/", "/Users/", ":\\") if marker in text]
        assert not found, (path.name, found)


def test_release_identity_is_internally_consistent():
    import json
    identity = json.loads((REPO / "protocol" / "release_identity.json").read_text(encoding="utf-8"))
    session_files = identity["session_files"]
    assert session_files["count"] == 6 * identity["released_sessions"] == 6996
    assert len(session_files["files_per_session"]) == 6
    assert sum(a["member_count"] for a in identity["participant_archives"]) == session_files["count"]
    assert sum(identity["task_counts"].values()) == identity["released_sessions"]
    assert re.fullmatch(r"[0-9a-f]{64}", session_files["digest_sha256"])
    assert len(identity["participant_table"]["columns"]) == 13
