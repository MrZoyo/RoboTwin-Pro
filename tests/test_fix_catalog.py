"""Both catalogs must describe the switches the program actually activates."""

import re
from pathlib import Path

import pytest

from robotwin_pro import patchset, pro_plus, protocol
from robotwin_pro.common import read

ROOT = Path(__file__).resolve().parents[1]
ISSUES = {
    "A01": 482,
    "A02": 486,
    "A05": 586,
    "A06": 587,
    "A07": 588,
    "E01": 591,
    "E03": 592,
    "E05": 589,
    "E06": 590,
    "S01": 575,
    "S03": 574,
    "U10": 594,
    "P01": 593,
    "P02": 572,
}


def short(identifier):
    return identifier.partition("-")[0]


@pytest.mark.parametrize("filename", ["bug-fixes.md", "bug-fixes.zh-CN.md"])
def test_fix_catalog(filename):
    doc = ROOT / "docs" / filename
    text = doc.read_text(encoding="utf-8")
    bundle = patchset.load_bundle()
    fixes = {short(f["id"]): f for f in bundle["fixes"]["fixes"]}
    sections = re.split(r'<a id="[a-z0-9-]+"></a>', text)
    assert len(sections) == 5
    _, core, upstream, plus, optional = sections

    def rows(section):
        return set(re.findall(r"^\| \[([A-Z]\d\d)\]", section, re.M))

    assert rows(core) == set(ISSUES)
    for code, issue in ISSUES.items():
        row = next(line for line in core.splitlines() if line.startswith(f"| [{code}]"))
        assert f"(https://github.com/RoboTwin-Platform/RoboTwin/issues/{issue})" in row
    assert rows(upstream) == {key for key, f in fixes.items() if "fidelity" in f}
    baseline = {short(k) for k, v in read(protocol.PROFILE)["fixes"].items() if v}
    assert baseline == rows(core) | (rows(upstream) - {"U07"})
    assert len(baseline) == 21
    modifiers = {short(k) for group in pro_plus.SWITCHES.values() for k in group[1:]}
    assert rows(plus) == modifiers and len(modifiers) == 6
    assert [short(k) for k in pro_plus.SWITCHES["language"]] == ["X14"]
    assert rows(optional) == {"A03", "E07", "E08", "X11", "X15"}
    links = re.findall(r"\[([A-Z]\d\d)\]\(([^)]+\.patch)\)", text)
    assert len(links) == len(dict(links)) == 34
    assert set(dict(links)) == set(fixes) - {f"X{i:02d}" for i in range(1, 8)}
    for code, path in links:
        assert (doc.parent / path).resolve() == patchset.BUNDLE / fixes[code]["patch"]
