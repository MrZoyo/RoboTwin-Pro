"""Check scoring, synthetic labeling and offline exports without a simulator."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from robotwin_pro.protocol import PRECHECK

HERE = Path(__file__).resolve().parents[1] / "reports"


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import demo

    return demo


def test_synthetic_cli(tmp_path):
    out = tmp_path / "demo"
    command = [sys.executable, "-B", "-S", str(HERE / "demo.py"), "--out", str(out)]
    run = subprocess.run(command, cwd=tmp_path, env={}, capture_output=True, check=True)
    assert b"Synthetic demo" in run.stdout
    assert {p.stem for p in out.iterdir()} == {
        "RoboTwin-Pro",
        "episodes",
        "pairs",
        "by_condition",
        "by_task",
        "effects",
        "valid_effects",
    }
    page = (out / "RoboTwin-Pro.html").read_text(encoding="utf-8")
    assert page.count("Synthetic demo") >= 4
    assert "NVIDIA" not in page and "Verified evaluation" not in page
    assert "@@" not in page and "<script src=" not in page
    assert "synthetic-demo-" in page and "synthetic_demo" in page
    source = page.split('id="source">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(source)
    assert payload["synthetic"] is True
    manifest = json.loads((PRECHECK / "manifest.json").read_bytes())
    assert payload["cases"].keys() == manifest["tasks"].keys()
    for task, cases in payload["cases"].items():
        listing = json.loads((PRECHECK / task / "list.json").read_bytes())
        assert [seed for seed, _ in cases] == [r["seed"] for r in listing["selected"]]
        assert all(cell.keys() == payload["labels"].keys() for _, cell in cases)
    for path in out.glob("*.csv"):
        with path.open(encoding="utf-8-sig") as file:
            assert {row["source"] for row in csv.DictReader(file)} == {"synthetic_demo"}
    second = tmp_path / "second"
    subprocess.run([*command[:-1], str(second)], cwd=tmp_path, env={}, check=True)
    assert all(p.read_bytes() == (second / p.name).read_bytes() for p in out.iterdir())
    assert subprocess.run(command, cwd=tmp_path, env={}).returncode != 0


def test_scoring(report):
    data = report.summarize(report.examples())
    assert len(data["by_condition"]) == 8
    assert len(data["by_task"]) == 400
    assert len(data["episodes"]) == 20000 and len(data["pairs"]) == 17500
    for row in data["by_condition"]:
        assert row["success"] + row["policy_failed"] + row["unstable"] == row["n"] == 2500
    for row in data["valid_effects"]:
        assert sum(row[k] for k in ("retained", "lost", "gained", "both_failed")) == row["valid_n"]
        assert row["valid_n"] + row["unstable"] == 2500
        assert row["perturbed"] - row["valid_baseline"] == row["gained"] - row["lost"]


def test_reject_incomplete_or_unpaired(report):
    rows = list(report.examples())
    with pytest.raises(ValueError, match="Bad seed order"):
        report.summarize(rows[:-1])
    rows[-1], rows[-2] = rows[-2], rows[-1]
    with pytest.raises(ValueError, match="Bad seed order"):
        report.summarize(rows)
    rows[0].update(success=0, status="unstable", error="setup", steps=0, calls=0)
    with pytest.raises(ValueError, match="Invalid unstable"):
        report.summarize(rows)


def test_no_stable_pairs_and_html_escaping(report):
    from scoring import LABELS

    rows = list(report.examples())
    for row in rows:
        if row["condition"] == "layout":
            row.update(success=0, status="unstable", error="</script><script>unexpected", steps=0, calls=0)
    data = report.summarize(rows)
    layout = next(r for r in data["valid_effects"] if r["condition"] == "layout")
    assert layout["valid_n"] == 0 and layout["valid_delta_pp"] is None
    data.update(labels=LABELS, synthetic=True)
    page = report.render(data)
    assert "<script>unexpected" not in page
