"""RoboTwin patch set: all-off AST folding, bundle integrity, profiles and the switch module.

No network and no RoboTwin import. The end-to-end apply/verify test runs only when
MP_ROBOTWIN_UPSTREAM points to a local RoboTwin clone that contains the base commit.
"""

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from robotwin_pro import patchset
from robotwin_pro.common import sha

EXAMPLES = Path(__file__).resolve().parents[1] / "src/robotwin_pro/profiles"
CUROBO_MANIFEST = patchset.BUNDLE.parent / "curobo_patches_v1" / "manifest.json"
P01 = "P01-planner-attempt-bound"
P02 = "P02-curobo-reduction-fix"
# Tree of the 12-patch bundle that every cluster result before the P01 checks was measured on.
VERIFIED_TREE = "c5b4dc7b2110a0cc46f9b018e71bf9136ebe79b1"
# Tree of the 13-patch bundle that the P01 checks were measured on.
P01_TREE = "16bdb757b9c78d1e53528d01f9fe1a12028d825b"
# Tree of the 14-patch bundle that the P02 checks and the corrected.v4 regressions were measured on.
P02_TREE = "6bb1c0eb23041b38c75025f28299f35add645e35"
# The four task-scoped fixes added on 2026-12-10 (patches 0015-0018), each with the only tasks it acts in.
NEW_SCOPE = {
    "S01-pr537-settle-damping": [
        "dump_bin_bigbin",
        "shake_bottle",
        "shake_bottle_horizontally",
        "pick_diverse_bottles",
    ],
    "U10-pr534-gripper-friction": ["place_bread_skillet"],
    "S03-dump-bin-ball-inertia": ["dump_bin_bigbin"],
    "E01-scan-object-box-offset": ["scan_object"],
}
NEW = set(NEW_SCOPE)
# Tree of the 18-patch bundle that the four task-scoped fixes and corrected.v5 were checked on.
V5_TREE = "e00abe479f68aa89397f2f1c31d0da789ee70e20"
# Fixes adopted 2026-12-11/12 (patches 0019-0024): in the corrected profile corrected.v6 (since
# 2026-12-12, after its 50-task expert regression), off in corrected.v5. E03, A05 and
# E05 act only in the tasks of their TASK_SCOPE entry; A06 and A07 are asset fixes without a task scope (they
# act wherever their asset variant is loaded), listed with the tasks that draw that variant.
E03 = "E03-dump-bin-regrasp-point"
A05 = "A05-kitchenpot1-contact-tilt"
A06 = "A06-cup6-grasp-points"
E05 = "E05-place-shoe-shoe2-grasp"
A07 = "A07-cup7-scale"
E06 = "E06-place-shoe-shoe4-grasp"
PENDING_SCOPE = {E03: ["dump_bin_bigbin"], A05: ["lift_pot"], E05: ["place_shoe"], E06: ["place_shoe"]}
PENDING_ASSET = {A06: ["place_container_plate"], A07: ["place_container_plate"]}
PENDING = set(PENDING_SCOPE) | set(PENDING_ASSET)
# Candidate tree (18 patches plus four candidates) that E03 was measured on.
E03_CANDIDATE_TREE = "e1344f2397e36de6f5812680538cb813a914cd97"
# Tree of the 19-patch bundle (patch 0019 = E03).
E03_TREE = "f594e72de9f2c98e5b9b7d01f778697c3fe04a6d"
# Candidate tree (19 patches plus the A05 candidate) that A05 was measured on. The 20-patch bundle has the
# same applied tree: its patch 0020 differs from the candidate patch only in the commit message.
A05_CANDIDATE_TREE = "fb139da5592b77a9650596a7f46ead09d2e0ac56"
A05_TREE = "fb139da5592b77a9650596a7f46ead09d2e0ac56"
# Candidate tree (19 patches plus the candidate patches of A06 and E05) that A06 and E05 were measured on.
# It is not the 22-patch tree: it lacks patch 0020 and calls the cup fix A05-cup67-grasp-points; both fixes
# were rechecked on the 22-patch tree.
CUPSHOE_CANDIDATE_TREE = "cda6d7b3f5adedbd1db9eda3a38b3b9897ab2499"
# Tree of the 22-patch bundle (patch 0021 = A06, 0022 = E05).
A06_E05_TREE = "a7c3e0465830653b8834951ab9e008039ca3058f"
# Candidate tree of the cupshoe round 2 (19 patches plus the candidate patches of A06, E05, A07 and E06) that
# A07 was measured on; not the 23-patch tree (no patch 0020, other cup fix ID, E06), so A07 was rechecked.
ROUND2_CANDIDATE_TREE = "514119d9d95f701dbdbda2cd2c1cc56215c8db40"
# Tree of the 23-patch bundle (patch 0023 = A07).
A07_TREE = "580bcd625824eba841e1d54243661c48f88c243f"
# Candidate tree of the shoe-4 work (22 patches plus the candidate patches of E06 and A08) that E06 was
# measured on; not the 24-patch tree (no patch 0023, A08), so E06 was rechecked on the 24-patch tree.
SHOE4_CANDIDATE_TREE = "227c68b2153f82a73b0e14bd341d01ffd5943824"
# Tree of the 24-patch bundle (patch 0024 = E06).
E06_TREE = "3cc1c6914dfdb7df755c0fda53e7ab6247d90c4f"
# Per pending fix: the candidate tree it was measured on and the bundle tree it was added with.
PENDING_TREES = {
    E03: (E03_CANDIDATE_TREE, E03_TREE),
    A05: (A05_CANDIDATE_TREE, A05_TREE),
    A06: (CUPSHOE_CANDIDATE_TREE, A06_E05_TREE),
    E05: (CUPSHOE_CANDIDATE_TREE, A06_E05_TREE),
    A07: (ROUND2_CANDIDATE_TREE, A07_TREE),
    E06: (SHOE4_CANDIDATE_TREE, E06_TREE),
}
# Number of patches of the bundle each recheck ran on.
RECHECK_PATCHES = {A06_E05_TREE: 22, A07_TREE: 23, E06_TREE: 24}
# Added on 2026-12-14 (patch 0025), after the first baseline (3cc1c691 with corrected.v6); tried in
# corrected.v7 and not adopted, off in the corrected profile corrected.v6. Acts only in open_microwave and
# only together with U04.
E07 = "E07-open-microwave-no-slip"
U04 = "U04-up-0381302-microwave-arc"
LATER_SCOPE = {E07: ["open_microwave"]}
LATER = set(LATER_SCOPE)
# Tree of the 25-patch bundle (patch 0025 = E07); also the candidate tree E07 was measured on, since the
# bundle patch differs from the candidate patch only in its commit message.
E07_TREE = "ca356caf48d6fc4d2b7462211f1d17f77e8c08f5"
# Added on 2026-12-21 (patch 0026): tried in corrected.v8 (corrected.v7 plus E08) and not adopted. Acts only
# in open_microwave and only together with U04 and E07.
E08 = "E08-open-microwave-aligned-approach"
CANDIDATE_SCOPE = {E08: ["open_microwave"]}
CANDIDATE = set(CANDIDATE_SCOPE)
# Tree of the 26-patch bundle (patch 0026 = E08); also the candidate tree E08 was measured on, since the
# bundle patch differs from the candidate patch only in its commit message.
E08_TREE = "676de0bd3a4845ae5e8ad72e5a9aec5663a1914e"
# X01–X16 follow E08 in this bundle. The X code and instruction pools are tested in test_robotwin_plus.py.
PLUS_IDS = [
    "X01-plus-noise",
    "X02-plus-light",
    "X03-plus-camera",
    "X04-plus-robot-init",
    "X05-plus-background",
    "X06-plus-layout",
    "X07-plus-language",
    "X08-plus-noise-fix",
    "X09-plus-layout-yaw-fix",
    "X10-plus-light-direction-fix",
    "X11-plus-light-specular-fix",
    "X12-plus-robot-gripper-fix",
    "X13-plus-background-ground-fix",
    "X14-plus-language-templated",
    "X15-plus-background-wall-tint-fix",
    "X16-plus-robot-physical",
]
PLUS = set(PLUS_IDS)
# Fixes of the X layer that are our own (no upstream commit of the repository they modify).
OWN_PLUS = set(PLUS_IDS[8:])
PLUS_DIR = "description/task_instruction_plus/"
# X14's language pool: 50 task files and _pool.json (version selfbuilt-610d43f-raw).
TEMPLATED_DIR = "description/task_instruction_plus_templated/"
TEMPLATED_LISTING = "fa72fb096a984e277b60f8d5231171e890e45fcb5b3ceefdfd5992dc2ef3e5d8"
# Trees of the combined bundle, including the original 26 patches up to E08.
X08_TREE = "c94f5d274adbc68e8b3f20659324c7d2a7a81e70"
X09_TREE = "03b6e69fe602ff1261ff4199a25bced0ff5ecf57"
X14_TREE = "b5ae9bafdeb4e98eecca939d95bdfc30f6f69d02"
X15_TREE = "a82cae149b4f4f8abfb618b4a766d225b9d3fd75"
PLUS_TREE = "e5607fc35615aa9bc5ccc02df0e52445025303e6"
# Example profiles of the X layer: corrected.v6 plus these X switches. Pinned by their bytes, since cluster
# results are recorded by them.
PLUS_PROFILES = {
    "noise": (["X01-plus-noise"], "ff0124121801200797b9d632b05c9edf18bb342cb0ace212670a4170e9010dbc"),
    "light": (["X02-plus-light"], "ecd2e163654321a43f7e284c63a52f2fa108ba9493b03eac6559a8a1a84dae90"),
    "camera": (["X03-plus-camera"], "30d33b080daac730dd1dc5675af97b646dcd81e6164fecbb53d924519a8d82bd"),
    "robot": (["X04-plus-robot-init"], "669c6cfbaa75d11833cec0d45cf375f2ee2fdcf6276a79d88378762a7576c57e"),
    "background": (
        ["X05-plus-background"],
        "a5b6b50cb7dabb6621a4120aaf36db9472bf6f753bdf38f7f8fbdc41fba143e1",
    ),
    "layout": (["X06-plus-layout"], "1e6ac6ff730d5e2972081974e903ebe027a73c8b52864ad37a3026ae6d2eb499"),
    "language": (["X07-plus-language"], "3d6cdfc8e077535b2b8a8faa9d58c63d77187be6a18ac424918cb20c9cf0793e"),
    "noisefix": (
        ["X01-plus-noise", "X08-plus-noise-fix"],
        "3d9d39ba6bd2f9a60197a4f7e582c80866360ff8e1e2c46bd7ac3805c59c15c7",
    ),
    "layoutfix": (
        ["X06-plus-layout", "X09-plus-layout-yaw-fix"],
        "32cc5f5f4e0efd8b6898b720978ffb3c8b0654fd55e293f67c7ec1601df23e7a",
    ),
    "record": (["X08-plus-noise-fix"], "ed9ed25d1609a1452b51bb3da5befe6b1e6a3dc6e37fdd52e776228835a7e767"),
    "lightfix": (
        ["X02-plus-light", "X10-plus-light-direction-fix", "X11-plus-light-specular-fix"],
        "1bb533c23f5a6d479e5e4ff21a071060910cf64ca005f5a25dcb370e7150fd21",
    ),
    "robotfix": (
        ["X04-plus-robot-init", "X12-plus-robot-gripper-fix"],
        "4b13f6ad3c2f7b019582adce9c115059555323386b5319ae0ce2e00844bf7a26",
    ),
    "robotphysical": (
        ["X04-plus-robot-init", "X12-plus-robot-gripper-fix", "X16-plus-robot-physical"],
        "9e89496362a8323892bb8e41e3f15e125d9df7ecdc9b74b7e61ed2890b94ee74",
    ),
    "backgroundfix": (
        ["X05-plus-background", "X13-plus-background-ground-fix", "X15-plus-background-wall-tint-fix"],
        "4e9f018ce6794954ecc49ed7c8cedec2d95c15c378d8d0f653d66fdd373c8d5d",
    ),
    "languagetpl": (
        ["X14-plus-language-templated"],
        "aa99aae851f62774b76601400df8349ab1a010930cdc36b683bbb0def88d30ab",
    ),
}


def compare(base, patched):
    return patchset.compare_all_off(textwrap.dedent(base), textwrap.dedent(patched))


BASE = """
    import json

    def load(path):
        try:
            data = json.load(open(path))
        except Exception:
            data = None
        size = len(data or [])
        return data, size
"""

EQUIVALENT = {
    "if_else": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                if _mp_fixes.on("A01-x"):
                    data = json.loads(open(path).read())
                else:
                    data = json.load(open(path))
            except Exception:
                data = None
            size = len(data or [])
            return data, size
    """,
    "if_added": """
        import json
        from .. import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if _mp_fixes.on_any(*_mp_fixes.ASSET_FIX_IDS):
                data = _mp_fixes.apply_asset_overrides("m", 1, data)
            size = len(data or [])
            return data, size
    """,
    "ifexp_and_not": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = {} if _mp_fixes.on("A01-x") else None
            if not _mp_fixes.on("A01-x"):
                size = len(data or [])
            else:
                size = 0
            return data, size
    """,
    "leading_and_and_elif": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if _mp_fixes.on_any("A01-x", "A02-y") and data is not None:
                print("never when off")
            if _mp_fixes.on("A01-x") and data:
                size = 1
            elif _mp_fixes.on("A02-y"):
                size = 2
            else:
                size = len(data or [])
            return data, size
    """,
    "task_scoped": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if _mp_fixes.on("S01-x") and _mp_fixes.in_scope("S01-x", path):
                restore = [data]
            size = len(data or [])
            if _mp_fixes.on("S01-x") and _mp_fixes.in_scope("S01-x", path):
                data = restore[0]
            return data, size
    """,
}

DIFFERENT = {
    "line_outside_switch": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = {}
            if _mp_fixes.on("A01-x"):
                data = None
            size = len(data or [])
            return data, size
    """,
    "statement_outside_switch": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if _mp_fixes.on("A01-x"):
                data = data or []
            json.dumps(data)
            size = len(data or [])
            return data, size
    """,
    "trailing_switch_not_folded": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if data and _mp_fixes.on("A01-x"):
                data = []
            size = len(data or [])
            return data, size
    """,
    "switch_value_used": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            size = len(data or []) + _mp_fixes.on("A01-x")
            return data, size
    """,
    "scope_test_without_switch": """
        import json
        from . import _mp_fixes

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            if _mp_fixes.in_scope("S01-x", path):
                data = []
            size = len(data or [])
            return data, size
    """,
    "other_import": """
        import json
        from . import _mp_fixes, other

        def load(path):
            try:
                data = json.load(open(path))
            except Exception:
                data = None
            size = len(data or [])
            return data, size
    """,
}


@pytest.mark.parametrize("name", sorted(EQUIVALENT))
def test_switch_forms_fold_to_base(name):
    result = compare(BASE, EQUIVALENT[name])
    assert result["difference"] is None and result["errors"] == []


def test_switch_ids_collected():
    assert compare(BASE, EQUIVALENT["leading_and_and_elif"])["switch_ids"] == ["A01-x", "A02-y"]
    assert compare(BASE, EQUIVALENT["if_added"])["switch_ids"] == []


@pytest.mark.parametrize("name", sorted(DIFFERENT))
def test_changes_outside_switches_are_reported(name):
    assert compare(BASE, DIFFERENT[name])["difference"] is not None


def test_first_difference_names_lines():
    diff = compare(BASE, DIFFERENT["line_outside_switch"])["difference"]
    assert (diff["patched_line"], diff["base_line"]) == (9, 8)
    assert (diff["patched"], diff["base"]) == ("{}", "None")
    diff = compare(BASE, DIFFERENT["statement_outside_switch"])["difference"]
    assert diff["patched"] == "json.dumps(data)" and diff["patched_line"] == 12


def test_upstream_constant_branches_are_not_folded():
    base = "if False:\n    x = 1\ny = 2\n"
    assert compare(base, "from . import _mp_fixes\n" + base)["difference"] is None
    assert compare(base, "y = 2\n")["difference"] is not None


@pytest.mark.parametrize(
    "call", ["_mp_fixes.on(name)", '_mp_fixes.on("A01-x", strict=True)', "_mp_fixes.on_any()"]
)
def test_switch_arguments_must_be_literal(call):
    result = compare("y = 2\n", f"if {call}:\n    y = 3\ny = 2\n")
    assert result["errors"] and result["difference"] is None


# ---------------------------------------------------------------------------
# Fidelity: one fix on, every other switch off, against the upstream file

PATCHED = """
    from envs import _mp_fixes

    class Task:
        if _mp_fixes.on("U04-x"):

            def helper(self):
                return 1

        def play(self, a):
            if _mp_fixes.on("U04-x"):
                # new way
                a = self.helper()
            else:
                a = a + 1
            if _mp_fixes.on("U07-y") and a > 0:
                a = -a
            if not _mp_fixes.on("U07-y"):
                b = 2
            return place(a, pre_dis=0.10 if _mp_fixes.on("U03-z") else 0.13)
"""
UPSTREAM_U04 = """
    class Task:
        def helper(self):
            return 1

        def play(self, a):
            a = self.helper()
            b = 2
            return place(a, pre_dis=0.13)
"""
UPSTREAM_U07 = """
    class Task:
        def play(self, a):
            a = a + 1
            if a > 0:
                a = -a
            return place(a, pre_dis=0.13)
"""


def fold_compare(upstream, enabled):
    return patchset.compare_all_off(textwrap.dedent(upstream), textwrap.dedent(PATCHED), enabled=enabled)


def test_one_fix_on_folds_to_its_upstream_version():
    assert fold_compare(UPSTREAM_U04, {"U04-x"})["difference"] is None
    assert fold_compare(UPSTREAM_U07, {"U07-y"})["difference"] is None
    upstream_u03 = UPSTREAM_U07.replace(
        "a = a + 1\n            if a > 0:\n                a = -a", "a = a + 1\n            b = 2"
    )
    assert fold_compare(upstream_u03.replace("0.13", "0.1"), {"U03-z"})["difference"] is None


def test_fidelity_detects_wrong_fix_or_value():
    assert fold_compare(UPSTREAM_U04, {"U07-y"})["difference"] is not None
    assert fold_compare(UPSTREAM_U04, set())["difference"] is not None
    assert fold_compare(UPSTREAM_U04.replace("return 1", "return 2"), {"U04-x"})["difference"] is not None
    assert fold_compare(UPSTREAM_U04.replace("0.13", "0.1"), {"U04-x", "U03-z"})["difference"] is None


def test_starred_switch_cannot_be_folded_on():
    patched = "if _mp_fixes.on_any(*_mp_fixes.ASSET_FIX_IDS):\n    y = 3\ny = 2\n"
    assert compare("y = 2\n", patched)["errors"] == []
    assert patchset.compare_all_off("y = 2\n", patched, enabled={"A01-x"})["errors"]


# ---------------------------------------------------------------------------
# Bundle and profiles


def test_bundle_hashes_series_and_fix_table_agree():
    b = patchset.load_bundle()
    m = b["manifest"]
    names = (patchset.BUNDLE / "series").read_text().split()
    assert names == [p["file"] for p in m["patches"]]
    assert sorted(names) == sorted(p.name for p in patchset.BUNDLE.glob("*.patch"))
    assert all(sha(patchset.BUNDLE / p["file"]) == p["sha256"] for p in m["patches"])
    assert m["patches"][0]["fix_ids"] == [] and all(len(p["fix_ids"]) == 1 for p in m["patches"][1:])
    assert m["upstream"]["base_commit"] == "ea8b21121ebb3cd201ff5b3fe361944ac94eda3f"
    assert [f for f in m["new_files"] if not f.startswith((PLUS_DIR, TEMPLATED_DIR))] == [
        "description/task_instruction/hanging_mug.mp_u09.json",
        patchset.SWITCH_FILE,
        "envs/_mp_plus.py",
        "envs/_mp_robot_init.py",
    ]
    assert len([f for f in m["new_files"] if f.startswith(PLUS_DIR)]) == 50
    templated = [f for f in m["new_files"] if f.startswith(TEMPLATED_DIR)]
    assert len(templated) == 51 and TEMPLATED_DIR + "_pool.json" in templated
    pool = m["x14_language_pool"]
    assert pool["version"] == "selfbuilt-610d43f-raw" and pool["listing_sha256"] == TEMPLATED_LISTING
    assert pool["directory"] + "/" == TEMPLATED_DIR and pool["task_files"] == 50
    assert TEMPLATED_LISTING in (patchset.BUNDLE / "NOTICE.md").read_text()
    assert m["git_identity"] == patchset.GIT_IDENTITY
    # Pin the public series after removing historical site names from the commit messages.
    legacy = "".join(f"{p['file']} {p['sha256']}\n" for p in m["patches"][:26])
    assert (
        hashlib.sha256(legacy.encode()).hexdigest()
        == "9024f68ce36c2bbc61f752bbdd3782dbb5149c2183bddf01cd317fe818408fb3"
    )
    # The 41-patch prefix still reconstructs the historical robot perturbation tree.
    assert (
        patchset.series_identity(m["patches"][:41])
        == "31bd43506e0fe95d1b5ce5aa83fd1b85b3a7e71656c880ce67d8aa1dc481c30a"
    )
    assert m["series_sha256"] == "9f13906ed6562c0475a67c180989b807d18d113b7c1444e7c7d36409dd113cfd"
    assert len(m["applied_tree"]) == 40
    assert len(m["patches"]) == 42 and [p["fix_ids"] for p in m["patches"][12:14]] == [[P01], [P02]]
    assert [p["fix_ids"] for p in m["patches"][14:18]] == [[i] for i in NEW_SCOPE]
    assert [p["fix_ids"] for p in m["patches"][18:26]] == [
        [i] for i in (E03, A05, A06, E05, A07, E06, E07, E08)
    ]
    assert [p["fix_ids"] for p in m["patches"][26:]] == [[i] for i in PLUS_IDS]
    corrected = json.loads((EXAMPLES / "corrected.v6.json").read_text())["fixes"]
    v7 = json.loads((EXAMPLES / "corrected.v7.json").read_text())["fixes"]
    v8 = json.loads((EXAMPLES / "corrected.v8.json").read_text())["fixes"]
    verification = b["fixes"]["verification"]
    assert not any(key.startswith("candidate_profile") for key in verification)
    assert verification["corrected_profile_note"]
    regressions = ("regression_50_tasks_corrected_v6", "regression_50_tasks_corrected_v7")
    assert all(verification["run_labels"][key] for key in regressions)
    assert all(verification[key]["total_of_1000"] for key in regressions)
    assert verification["applied_tree"] == VERIFIED_TREE != m["applied_tree"]
    assert P01_TREE in verification["applied_tree_note_2"] and P01_TREE != m["applied_tree"]
    assert VERIFIED_TREE[:8] in verification["applied_tree_note_2"]
    assert P02_TREE in verification["applied_tree_note_3"] and P02_TREE != m["applied_tree"]
    assert P01_TREE[:8] in verification["applied_tree_note_3"]
    assert V5_TREE in verification["applied_tree_note_4"] and V5_TREE != m["applied_tree"]
    assert P02_TREE[:8] in verification["applied_tree_note_4"]
    assert E03_TREE in verification["applied_tree_note_5"] and E03_TREE != m["applied_tree"]
    assert V5_TREE[:8] in verification["applied_tree_note_5"]
    assert E03_CANDIDATE_TREE[:8] in verification["applied_tree_note_5"]
    assert A05_TREE in verification["applied_tree_note_6"] and A05_TREE != m["applied_tree"]
    assert E03_TREE[:8] in verification["applied_tree_note_6"]
    assert A05_CANDIDATE_TREE[:8] in verification["applied_tree_note_6"]
    assert A06_E05_TREE in verification["applied_tree_note_7"] and A06_E05_TREE != m["applied_tree"]
    assert A05_TREE[:8] in verification["applied_tree_note_7"]
    assert CUPSHOE_CANDIDATE_TREE[:8] in verification["applied_tree_note_7"]
    assert A07_TREE in verification["applied_tree_note_8"] and A07_TREE != m["applied_tree"]
    assert E06_TREE in verification["applied_tree_note_9"] and E06_TREE != m["applied_tree"]
    assert E07_TREE in verification["applied_tree_note_10"] and E07_TREE != m["applied_tree"]
    assert E08_TREE in verification["applied_tree_note_11"] and E08_TREE != m["applied_tree"]
    assert E07_TREE[:8] in verification["applied_tree_note_11"]
    # Each X-layer checkpoint records its combined tree and the unchanged E08 prefix.
    checkpoints = ((34, X08_TREE), (35, X09_TREE), (40, X14_TREE), (41, X15_TREE), (42, PLUS_TREE))
    for n, (count, tree) in enumerate(checkpoints, 12):
        note = verification[f"applied_tree_note_{n}"]
        assert tree in note and E08_TREE[:8] in note and f"{count:04}" in note
    assert m["applied_tree"] == PLUS_TREE
    assert verification["plus_layer"]["fixes"] == PLUS_IDS
    assert verification["plus_layer"]["state"] == "CPU regression tests"
    assert E06_TREE[:8] in verification["applied_tree_note_10"]
    assert A07_TREE[:8] in verification["applied_tree_note_9"]
    assert SHOE4_CANDIDATE_TREE[:8] in verification["applied_tree_note_9"]
    assert A06_E05_TREE[:8] in verification["applied_tree_note_8"]
    assert ROUND2_CANDIDATE_TREE[:8] in verification["applied_tree_note_8"]
    assert verification["corrected_profile"] == "src/robotwin_pro/profiles/corrected.v6.json"
    assert verification["corrected_profile_sha256"] == sha(EXAMPLES / "corrected.v6.json")
    superseded = verification["superseded_profiles"]
    assert sorted(superseded) == [f"corrected.v{n}.json" for n in (1, 2, 3, 4, 5, 7, 8)]
    for name, entry in superseded.items():
        assert entry["sha256"] == sha(EXAMPLES / name) and entry["note"]
    p01_jobs = ("tree_build_13_patches", "all_off_check_13_patches", "planner_timeout")
    assert all(verification["run_labels"][key] for key in (*p01_jobs, "expert_reproducibility"))
    v4_jobs = ("tree_build_14_patches", "curobo_overlay_build", "p02_switch_and_twins")
    assert all(verification["run_labels"][key] for key in (*v4_jobs, "regression_50_tasks_corrected_v4"))
    v5_jobs = ("tree_build_18_patches", "stage2_task_scoped_fixes_final_tree")
    assert all(verification["run_labels"][key] for key in v5_jobs)
    e03_jobs = ("tree_build_19_patches", "e03_regrasp_point_candidate")
    assert all(verification["run_labels"][key] for key in e03_jobs)
    a05_jobs = ("tree_build_20_patches", "a05_kitchenpot1_contact_tilt_candidate")
    assert all(verification["run_labels"][key] for key in a05_jobs)
    a06_e05_jobs = ("tree_build_22_patches", "a06_e05_cupshoe_candidate", "a06_e05_bundle_tree_check")
    assert all(verification["run_labels"][key] for key in a06_e05_jobs)
    assert verification["a06_e05_bundle_tree_check"]
    a07_jobs = ("tree_build_23_patches", "a07_cupshoe_candidate", "a07_bundle_tree_check")
    assert all(verification["run_labels"][key] for key in a07_jobs)
    assert verification["a07_bundle_tree_check"]
    e06_jobs = ("tree_build_24_patches", "e06_cupshoe_candidate", "e06_bundle_tree_check")
    assert all(verification["run_labels"][key] for key in e06_jobs)
    assert verification["e06_bundle_tree_check"]
    assert all(verification["run_labels"][key] for key in ("e07_mwfix_candidate", "e07_candidate_tree_build"))
    e07 = verification["e07_open_microwave_no_slip"]
    assert [e07["eval_v3list50_of_50"][side]["success"] for side in ("off", "on")] == [49, 50]
    assert [e07["seeds_0_99_of_100"][side]["success"] for side in ("off", "on")] == [97, 100]
    assert e07["seeds_100_199_of_100"]["worse"] == ["100"]
    assert all(
        verification["run_labels"][key] for key in ("e08_mwfix2_candidate", "e08_candidate_tree_build")
    )
    e08 = verification["e08_open_microwave_aligned_approach"]
    sets = ("eval_v4list50_of_50", "seeds_0_99_of_100", "seeds_100_199_of_100")
    assert [[e08[s][side]["success"] for s in sets] for side in ("e07", "e08")] == [[50, 100, 99]] * 2
    assert [e08[s]["e08"]["first_swing_slip"] for s in sets] == [0, 0, 1]
    assert [e08[s]["e08"]["regrasp"] for s in sets] == [1, 1, 1]
    # No fix waits for a later profile.
    assert "pending_for_next_profile" not in verification
    for fix in b["fixes"]["fixes"]:
        if fix["id"] in PLUS:
            assert fix["layer"] == "Plus perturbation"
            assert fix["verified"] in {"tests/test_robotwin_plus.py", "tests/test_robotwin_physical.py"}
            assert (Path(__file__).resolve().parents[1] / fix["verified"]).is_file()
            assert fix["in_corrected_profile"] is False and "adopted" not in fix
            assert fix["fidelity_not_checked"] and "fidelity" not in fix and "task_scope" not in fix
            reference = fix["upstream_reference"]
            if fix["id"] in OWN_PLUS:
                # Our own fixes of the X ports (X10, X12, X13 and X14's pool taken from the self-built Plus):
                # no upstream version.
                assert reference["fixed_upstream"] is False and "repository_commit" not in reference
                assert reference["based_on"].endswith("@8f077616e5c3c1cb29b88db2323212d51243438a")
            else:
                assert "commit" not in reference and len(reference["repository_commit"]) == 40
            assert fix["change_kind"] and fix["when_on"] and fix["deviations"]
            continue
        assert fix["verified"] and not fix["verified"].lower().startswith("not yet")
        assert fix["in_corrected_profile"] is corrected.get(fix["id"], False)
        assert "in_candidate_profile" not in fix
        # Tried and not adopted: corrected.v7 adds exactly E07 to corrected.v6 (test_corrected_v6_... checks
        # v6 against v5), corrected.v8 adds exactly E08 to corrected.v7.
        assert v7.get(fix["id"], False) is (corrected.get(fix["id"], False) or fix["id"] in LATER)
        assert v8.get(fix["id"], False) is (v7.get(fix["id"], False) or fix["id"] in CANDIDATE)
        if fix["id"] == P02:
            # P02 was verified with its switch on the 14-patch tree.
            assert P02_TREE[:8] in fix["verified"] and P01_TREE[:8] not in fix["verified"]
        if fix["id"] == P01:
            # P01 was verified on the 13-patch tree, not on the tree of the earlier results.
            assert P01_TREE[:8] in fix["verified"] and VERIFIED_TREE[:8] not in fix["verified"]
        if fix["id"] in NEW:
            # Task-scoped, checked on the cluster on the 18-patch tree; no upstream commit to compare with.
            assert fix["task_scope"] == NEW_SCOPE[fix["id"]] and fix["change_kind"]
            assert V5_TREE[:8] in fix["verified"] and "fidelity" not in fix
            assert fix["fidelity_not_checked"]
            assert "commit" not in fix["upstream_reference"]
            if "pull_request" in fix["upstream_reference"]:
                ref = fix["upstream_reference"]
                assert len(ref["pull_request_head"]) == 40 and ref["merged"] is False
                assert ref["pull_request"].split("#")[1] in fix["id"]
        elif fix["id"] in PENDING:
            # Adopted, measured on a candidate tree; in corrected.v6, off in corrected.v5.
            assert fix.get("task_scope") == PENDING_SCOPE.get(fix["id"]) and fix["change_kind"]
            if fix["id"] in PENDING_ASSET:
                assert fix["tasks_that_draw_it"] == PENDING_ASSET[fix["id"]]
            candidate_tree, bundle_tree = PENDING_TREES[fix["id"]]
            assert candidate_tree[:8] in fix["verified"] and bundle_tree[:8] in fix["verified"]
            if bundle_tree in RECHECK_PATCHES:
                # The candidate tree differs from the bundle tree, so the fix was rechecked on it.
                n = RECHECK_PATCHES[bundle_tree]
                assert f"Rechecked on the {n}-patch tree {bundle_tree[:8]}" in fix["verified"]
            assert fix["adopted"] and fix["in_corrected_profile"] is True and "corrected.v6" in fix["adopted"]
            assert fix["fidelity_not_checked"] and "fidelity" not in fix
            assert "commit" not in fix["upstream_reference"]
        elif fix["id"] in LATER:
            # Added 2026-12-14, measured on a tree with the bundle's applied tree; tried in corrected.v7.
            assert fix["task_scope"] == LATER_SCOPE[fix["id"]] and fix["change_kind"] == "expert script"
            assert E07_TREE[:8] in fix["verified"] and E06_TREE[:8] in fix["verified"]
            assert "not adopted" in fix["adopted"] and fix["in_corrected_profile"] is False
            assert "corrected.v7" in fix["adopted"] and "corrected.v6" in fix["adopted"]
            assert fix["values"]["requires"] == U04
            assert fix["fidelity_not_checked"] and "fidelity" not in fix
            assert "commit" not in fix["upstream_reference"]
        elif fix["id"] in CANDIDATE:
            # Added 2026-12-21, measured on a tree with the bundle's applied tree; tried in corrected.v8.
            assert fix["task_scope"] == CANDIDATE_SCOPE[fix["id"]] and fix["change_kind"] == "expert script"
            assert E08_TREE[:8] in fix["verified"] and E07_TREE[:8] in fix["verified"]
            assert "not adopted" in fix["adopted"] and fix["in_corrected_profile"] is False
            assert "corrected.v8" in fix["adopted"] and "corrected.v7" in fix["adopted"]
            assert fix["values"]["requires"] == [U04, E07]
            assert fix["fidelity_not_checked"] and "fidelity" not in fix
            assert "commit" not in fix["upstream_reference"]
        elif fix["id"].startswith("U"):
            commit = fix["upstream_reference"]["commit"]
            assert len(commit) == 40 and commit[:7] in fix["id"]
            assert fix["fidelity"]["files"] and fix["fidelity"]["result"].startswith("passed")
            patched = set(patchset._patched_files((patchset.BUNDLE / fix["patch"]).read_text()))
            listed = {f["path"] for f in fix["fidelity"]["files"] + fix["fidelity"]["not_compared"]}
            assert patched - {patchset.SWITCH_FILE} == listed
    assert all(len(d["commit"]) == 40 for d in b["fixes"]["deferred"])
    for p in m["patches"]:
        text = (patchset.BUNDLE / p["file"]).read_text()
        assert patchset._fix_ids_of(text) == p["fix_ids"]
        assert not any(word in text for word in ("Claude", "Co-Authored-By"))


def test_tampered_bundle_is_rejected(tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(patchset.BUNDLE, copy)
    first = copy / patchset.load_bundle()["manifest"]["patches"][1]["file"]
    first.write_bytes(first.read_bytes().replace(b"0.15", b"0.16"))
    with pytest.raises(ValueError, match="Patch file changed"):
        patchset.load_bundle(copy)


def test_profiles_use_registered_ids(tmp_path):
    ids = patchset.load_bundle()["fix_ids"]
    upstream = patchset.validate_profile(EXAMPLES / "upstream.v1.json", ids)
    corrected = patchset.validate_profile(EXAMPLES / "corrected.v1.json", ids)
    corrected_v2 = patchset.validate_profile(EXAMPLES / "corrected.v2.json", ids)
    corrected_v3 = patchset.validate_profile(EXAMPLES / "corrected.v3.json", ids)
    corrected_v4 = patchset.validate_profile(EXAMPLES / "corrected.v4.json", ids)
    corrected_v5 = patchset.validate_profile(EXAMPLES / "corrected.v5.json", ids)
    corrected_v6 = patchset.validate_profile(EXAMPLES / "corrected.v6.json", ids)
    corrected_v7 = patchset.validate_profile(EXAMPLES / "corrected.v7.json", ids)
    corrected_v8 = patchset.validate_profile(EXAMPLES / "corrected.v8.json", ids)
    all_on = patchset.validate_profile(EXAMPLES / "all-on.v1.json", ids)
    assert upstream["enabled"] == [] and upstream["name"] == "upstream"
    later = NEW | PENDING | LATER | CANDIDATE | PLUS
    off_v1 = {"A03-basket1-contact", P01, P02}
    assert corrected["enabled"] == sorted(i for i in ids if i not in later | off_v1)
    off_v2 = {"A03-basket1-contact", "U07-up-b7de34c-antiparallel"}
    assert corrected_v2["enabled"] == sorted(i for i in ids if i not in later | off_v2 | {P01, P02})
    assert corrected_v3["enabled"] == sorted(i for i in ids if i not in later | off_v2 | {P02})
    assert corrected_v4["enabled"] == sorted(i for i in ids if i not in later | off_v2)
    assert corrected_v5["enabled"] == sorted(
        i for i in ids if i not in PENDING | LATER | CANDIDATE | PLUS | off_v2
    )
    assert corrected_v6["enabled"] == sorted(i for i in ids if i not in LATER | CANDIDATE | PLUS | off_v2)
    assert corrected_v7["enabled"] == sorted(i for i in ids if i not in CANDIDATE | PLUS | off_v2)
    assert corrected_v8["enabled"] == sorted(i for i in ids if i not in PLUS | off_v2)
    # all-on.v1 keeps all 25 non-perturbation fixes, including E08.
    assert len(ids) == 41 and all_on["enabled"] == sorted(set(ids) - PLUS)
    bad = tmp_path / "bad.json"
    for value in (
        {"schema": 1, "name": "x", "fixes": {"Z99-unknown": True}},
        {"schema": 1, "name": "x", "fixes": {ids[0]: "yes"}},
        {"schema": 2, "name": "x", "fixes": {}},
        {"schema": 1, "name": "x", "fixes": {}, "extra": 1},
    ):
        bad.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            patchset.validate_profile(bad, ids)


def test_plus_example_profiles_are_v6_plus_x_switches():
    ids = patchset.load_bundle()["fix_ids"]
    v6_path = EXAMPLES / "corrected.v6.json"
    v6 = json.loads(v6_path.read_text())
    names = sorted(p.name for p in EXAMPLES.glob("corrected.v6.plus-*.json"))
    assert names == sorted(f"corrected.v6.plus-{c}.v1.json" for c in PLUS_PROFILES)
    for cls, (on, digest) in PLUS_PROFILES.items():
        path = EXAMPLES / f"corrected.v6.plus-{cls}.v1.json"
        assert sha(path) == digest, path.name
        profile = json.loads(path.read_text())
        assert list(profile) == ["schema", "name", "description", "fixes"]
        assert profile["schema"] == v6["schema"] and profile["name"] == f"corrected-v6-plus-{cls}-v1"
        # The fixes of corrected.v6 in its order, then the X switches, all true.
        assert list(profile["fixes"]) == list(v6["fixes"]) + on
        assert {k: profile["fixes"][k] for k in v6["fixes"]} == v6["fixes"]
        assert all(profile["fixes"][i] is True for i in on)
        assert path.read_text() == json.dumps(profile, indent=2, ensure_ascii=False) + "\n"
        enabled = patchset.validate_profile(path, ids)["enabled"]
        assert enabled == sorted(patchset.validate_profile(v6_path, ids)["enabled"] + on)
    # The modifiers come only with what they modify, except in the record-only control.
    assert PLUS_PROFILES["record"][0] == ["X08-plus-noise-fix"]


def test_corrected_profile_is_pinned_and_keeps_a03_off():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v1.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected"
    # Cluster results are tied to these exact bytes.
    assert sha(path) == "ec19e956c89c9a75f472f1318ebd28ffdb22ae458c10ca227d13f412282735d4"
    fixes = json.loads(path.read_text())["fixes"]
    assert "A03-basket1-contact" in ids and fixes["A03-basket1-contact"] is False


def test_corrected_v2_is_pinned_and_differs_from_v1_only_in_u07():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v2.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v2"
    assert sha(path) == "91bf9a856fd82b2b42ec44b96624919e12016323991ce9b94313a7af2053f536"
    v1 = json.loads((EXAMPLES / "corrected.v1.json").read_text())["fixes"]
    v2 = json.loads(path.read_text())["fixes"]
    # v1 and v2 predate P01, P02 and the fixes of 2026-12-10 and later and do not name them, so they are off.
    named = sorted(i for i in ids if i not in NEW | PENDING | LATER | CANDIDATE | PLUS | {P01, P02})
    assert sorted(v1) == sorted(v2) == named
    assert {i for i in v1 if v1[i] != v2[i]} == {"U07-up-b7de34c-antiparallel"}
    assert v1["U07-up-b7de34c-antiparallel"] is True and v2["U07-up-b7de34c-antiparallel"] is False
    assert v2["A03-basket1-contact"] is False


def test_corrected_v3_is_pinned_and_differs_from_v2_only_in_p01():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v3.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v3"
    # The P01 checks are tied to these exact bytes.
    assert sha(path) == "31d08359521edaf60a1575b60eaca01d4d574d6f7f517b8b1e546b91305fa629"
    v2 = json.loads((EXAMPLES / "corrected.v2.json").read_text())["fixes"]
    v3 = json.loads(path.read_text())["fixes"]
    # v3 predates P02 and the fixes of 2026-12-10 and later and does not name them, so they are off.
    assert sorted(v3) == sorted(i for i in ids if i not in NEW | PENDING | LATER | CANDIDATE | PLUS | {P02})
    assert {i for i in ids if v2.get(i, False) != v3.get(i, False)} == {P01}
    assert P01 not in v2 and v3[P01] is True
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert "corrected.v2.json" in verification["superseded_profiles"]
    assert verification["superseded_profiles"]["corrected.v3.json"]["sha256"] == sha(path)


def test_corrected_v4_is_pinned_and_differs_from_v3_only_in_p02():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v4.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v4"
    # The two 50-task regressions of 812 of 1000 are tied to these exact bytes.
    assert sha(path) == "d685055b5ce9321fcefe71b8942058771ae5b370480771eddebd3ef785b4e1f4"
    v3 = json.loads((EXAMPLES / "corrected.v3.json").read_text())["fixes"]
    v4 = json.loads(path.read_text())["fixes"]
    # v4 predates the fixes of 2026-12-10 and later and does not name them, so they are off.
    assert sorted(v4) == sorted(i for i in ids if i not in NEW | PENDING | LATER | CANDIDATE | PLUS)
    assert {i for i in ids if v3.get(i, False) != v4.get(i, False)} == {P02}
    assert P02 not in v3 and v4[P02] is True
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert verification["superseded_profiles"]["corrected.v4.json"]["sha256"] == sha(path)


def test_corrected_v5_is_pinned_and_differs_from_v4_only_in_the_task_scoped_fixes():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v5.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v5"
    # Superseded by corrected.v6 on 2026-12-12; kept to reproduce the results of 2026-12-10/11 (these bytes).
    assert sha(path) == "a6f4c2b314db13c6f5263c0c2d0cfc84b1955391480d6f5a3f0c52c8380e6cd2"
    v4 = json.loads((EXAMPLES / "corrected.v4.json").read_text())["fixes"]
    v5 = json.loads(path.read_text())["fixes"]
    # v5 predates E03, A05, A06, E05, A07 and E06 (adopted 2026-12-11/12) and does not name them (off).
    assert sorted(v5) == sorted(i for i in ids if i not in PENDING | LATER | CANDIDATE | PLUS)
    assert {i for i in ids if v4.get(i, False) != v5.get(i, False)} == NEW
    assert all(v5[i] is True and i not in v4 for i in NEW)
    description = json.loads(path.read_text())["description"]
    assert all(task in description for tasks in NEW_SCOPE.values() for task in tasks)
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert verification["superseded_profiles"]["corrected.v5.json"]["sha256"] == sha(path)


def test_corrected_v6_is_pinned_and_differs_from_v5_only_in_the_adopted_fixes():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v6.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v6"
    # The corrected profile; its 50-task expert regression and the first baseline are tied to these bytes.
    assert sha(path) == "c030c9515ba334dd8dbdefc04dd9aba1d7b6597e9cb305812320afedbf21c1b0"
    v5 = json.loads((EXAMPLES / "corrected.v5.json").read_text())["fixes"]
    v6 = json.loads(path.read_text())["fixes"]
    # v6 predates E07, E08 and the X layer. It adds six adopted fixes to v5.
    assert sorted(v6) == sorted(i for i in ids if i not in LATER | CANDIDATE | PLUS)
    assert not any(i in v6 for i in LATER | CANDIDATE | PLUS)
    assert {i for i in ids if v5.get(i, False) != v6.get(i, False)} == PENDING
    assert all(v6[i] is True and i not in v5 for i in PENDING)
    assert all(v6[i] == v5[i] for i in v5)
    assert v6["A03-basket1-contact"] is False and v6["U07-up-b7de34c-antiparallel"] is False
    description = json.loads(path.read_text())["description"]
    tasks = {t for ts in PENDING_SCOPE.values() for t in ts} | {
        t for ts in PENDING_ASSET.values() for t in ts
    }
    assert all(task in description for task in tasks)
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert verification["corrected_profile"].endswith("corrected.v6.json")
    assert verification["corrected_profile_sha256"] == sha(path)


def test_corrected_v7_is_pinned_and_differs_from_v6_only_in_e07():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v7.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v7"
    # Not adopted; its regression, seed list, demonstrations and evaluations are tied to these exact bytes.
    assert sha(path) == "66330c5f80543945b6d2e1d23b19504c093190da5805829c9ac1f64341d60e34"
    v6 = json.loads((EXAMPLES / "corrected.v6.json").read_text())["fixes"]
    v7 = json.loads(path.read_text())["fixes"]
    # v7 names every fix registered before E08 (added 2026-12-21, after v7; off); it differs from v6 only in
    # E07, on (U04, which E07 needs, is on as in v6).
    assert sorted(v7) == sorted(set(ids) - CANDIDATE - PLUS)
    assert not any(i in v7 for i in CANDIDATE | PLUS)
    assert {i for i in ids if v6.get(i, False) != v7.get(i, False)} == LATER
    assert all(v7[i] is True and i not in v6 for i in LATER)
    assert all(v7[i] == v6[i] for i in v6) and v7[U04] is True
    assert v7["A03-basket1-contact"] is False and v7["U07-up-b7de34c-antiparallel"] is False
    description = json.loads(path.read_text())["description"]
    assert E07 in description and all(task in description for tasks in LATER_SCOPE.values() for task in tasks)
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert verification["superseded_profiles"]["corrected.v7.json"]["sha256"] == sha(path)


def test_corrected_v8_is_pinned_and_differs_from_v7_only_in_e08():
    ids = patchset.load_bundle()["fix_ids"]
    path = EXAMPLES / "corrected.v8.json"
    assert patchset.validate_profile(path, ids)["name"] == "corrected-v8"
    # Tried and not adopted; its seed list, demonstrations and evaluations are tied to these exact bytes.
    assert sha(path) == "9d8404c9d382ac714c3c1edeb155ed4f1568105eb96d659960df416bde63ed14"
    v7 = json.loads((EXAMPLES / "corrected.v7.json").read_text())["fixes"]
    v8 = json.loads(path.read_text())["fixes"]
    # v8 names every non-X fix. E08 is the only addition to v7, which already enables U04 and E07.
    assert sorted(v8) == sorted(set(ids) - PLUS)
    assert {i for i in ids if v7.get(i, False) != v8.get(i, False)} == CANDIDATE
    assert all(v8[i] is True and i not in v7 for i in CANDIDATE)
    assert all(v8[i] == v7[i] for i in v7) and v8[U04] is True and v8[E07] is True
    description = json.loads(path.read_text())["description"]
    assert E08 in description and "CANDIDATE" in description
    assert all(task in description for tasks in CANDIDATE_SCOPE.values() for task in tasks)
    verification = patchset.load_bundle()["fixes"]["verification"]
    assert verification["superseded_profiles"]["corrected.v8.json"]["sha256"] == sha(path)


def test_export_copies_verified_bundle(tmp_path):
    result = patchset.export(tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(result["files"])
    assert patchset.load_bundle(tmp_path / "out")["manifest"] == patchset.load_bundle()["manifest"]
    notice = tmp_path / "out" / "NOTICE.md"
    assert "The RoboTwin 2.0-Plus authors (Huawei Technologies)" in notice.read_text()
    notice.write_text("changed")
    with pytest.raises(ValueError, match="attribution notice"):
        patchset.load_bundle(tmp_path / "out")
    with pytest.raises(FileExistsError):
        patchset.export(tmp_path / "out")


@pytest.fixture
def local_series(tmp_path, monkeypatch):
    """A real Git checkout and a one-patch bundle, independent of the upstream clone."""
    monkeypatch.chdir(tmp_path)
    tree = tmp_path / "checkout"
    tree.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(tree), *args], env={**os.environ, **patchset.GIT_IDENTITY}, text=True
        ).strip()

    git("init", "-q")
    base = git("commit-tree", git("write-tree"), "-m", "empty base")
    git("update-ref", "HEAD", base)
    first = patchset.load_bundle()["manifest"]["patches"][0]
    original = patchset.BUNDLE / first["file"]
    git(*patchset.AM, str(original))  # Adds just envs/_mp_fixes.py.
    bundle = tmp_path / "exported patches"
    bundle.mkdir()
    shutil.copyfile(original, bundle / "old.patch")
    (bundle / patchset.FIXES).write_text('{"fixes": []}')
    (bundle / patchset.SERIES).write_text("old.patch\n")
    patches = [dict(first, file="old.patch")]
    manifest = dict(
        schema_version=1,
        upstream=dict(base_commit=base),
        patches=patches,
        fixes_sha256=sha(bundle / patchset.FIXES),
        series_sha256=patchset.series_identity(patches),
        applied_tree=git("rev-parse", "HEAD^{tree}"),
    )
    (bundle / patchset.MANIFEST).write_text(json.dumps(manifest))
    return tree, bundle, git, manifest


def test_patch_apply_relative_bundle_from_callers_directory(local_series):
    tree, bundle, git, manifest = local_series
    git("checkout", "-q", "--detach", manifest["upstream"]["base_commit"])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "robotwin_pro",
            "patch-apply",
            "--source",
            tree.name,
            "--patches",
            bundle.name,
        ],
        env={**os.environ, "PYTHONPATH": str(Path(patchset.__file__).parents[1])},
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["applied_tree"] == manifest["applied_tree"]
    assert git("rev-parse", "HEAD^{tree}") == manifest["applied_tree"]


def test_refresh_validates_updated_fix_table_and_replaces_only_owned_files(local_series):
    tree, bundle, _, _ = local_series
    (bundle / patchset.FIXES).write_text('{"fixes": [], "revision": 2}')
    (bundle / "notes.txt").write_text("local notes")
    result = patchset.refresh(tree, bundle.name)
    checked = patchset.load_bundle(bundle)
    assert result["ok"] and len(checked["manifest"]["patches"]) == 1
    assert checked["fixes"]["revision"] == 2
    assert not (bundle / "old.patch").exists()
    assert (bundle / "notes.txt").read_text() == "local notes"


@pytest.mark.parametrize("problem", ["empty", "bad_fixes", "unowned", "traversal", "symlink", "edited"])
def test_refresh_failure_preserves_existing_files(local_series, problem):
    tree, bundle, git, manifest = local_series
    outside = bundle.parent / "outside.patch"
    outside.write_bytes((bundle / "old.patch").read_bytes())
    if problem == "empty":
        git("checkout", "-q", "--detach", manifest["upstream"]["base_commit"])
    elif problem == "bad_fixes":
        (bundle / patchset.FIXES).write_text('{"fixes": [{"id":"missing"}]}')
    elif problem == "unowned":
        (bundle / "unrelated.patch").write_text("not part of this series")
    elif problem == "traversal":
        manifest["patches"][0]["file"] = "../outside.patch"
        (bundle / patchset.MANIFEST).write_text(json.dumps(manifest))
    elif problem == "symlink":
        (bundle / "old.patch").unlink()
        (bundle / "old.patch").symlink_to(outside)
    elif problem == "edited":
        (bundle / "old.patch").write_text("uncommitted local edit")

    def snapshot():
        return {p.name: (p.is_symlink(), p.read_bytes()) for p in [*bundle.iterdir(), outside]}

    before = snapshot()
    with pytest.raises(ValueError):
        patchset.refresh(tree, bundle)
    assert snapshot() == before


def test_refresh_rolls_back_if_publishing_the_manifest_fails(local_series, monkeypatch):
    tree, bundle, _, _ = local_series
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    replace = Path.replace

    def fail_manifest(path, destination):
        if destination == bundle / patchset.MANIFEST and path.parent.name != "previous":
            raise OSError("manifest write failed")
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    with pytest.raises(OSError, match="manifest write failed"):
        patchset.refresh(tree, bundle)
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before


# ---------------------------------------------------------------------------
# envs/_mp_fixes.py rebuilt from the patches alone (it only touches new code)


@pytest.fixture
def switch_file(tmp_path):
    pytest.importorskip("numpy")
    work = tmp_path / "tree"
    work.mkdir()
    for p in patchset.load_bundle()["manifest"]["patches"]:
        subprocess.run(
            ["git", "apply", f"--include={patchset.SWITCH_FILE}", str(patchset.BUNDLE / p["file"])],
            cwd=work,
            check=True,
        )
    return work / patchset.SWITCH_FILE


@pytest.fixture
def mp_fixes(switch_file, monkeypatch):
    def load(profile=None):
        if profile is None:
            monkeypatch.delenv("MP_ROBOTWIN_FIX_PROFILE", raising=False)
        else:
            monkeypatch.setenv("MP_ROBOTWIN_FIX_PROFILE", str(profile))
        spec = importlib.util.spec_from_file_location("mp_fixes_under_test", switch_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


UPRIGHT = SimpleNamespace(q=[0.707, 0.707, 0.0, 0.0])


def contact(y, angle=0.3):
    import math

    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0, 0.01], [s, c, 0.0, y], [0.0, 0.0, 1.0, -0.02], [0.0, 0.0, 0.0, 1.0]]


def test_switch_module_registry_matches_bundle(mp_fixes):
    m = mp_fixes()
    assert sorted(m.KNOWN) == sorted(patchset.load_bundle()["fix_ids"])
    assert m.on_any(*m.ASSET_FIX_IDS) is False
    assert list(m.PLUS_IDS) == PLUS_IDS and m.plus_switches() == dict.fromkeys(PLUS_IDS, False)
    assert m.on_any(*m.PLUS_IDS) is False
    data = {"scale": [0.132] * 3, "contact_points_pose": [contact(0.8149)]}
    assert m.apply_asset_overrides("001_bottle", 19, data) is data
    assert m.record() == {
        "profile_path": None,
        "profile_sha256": None,
        "profile_name": None,
        "enabled": [],
        "asset_overrides_applied": [],
    }
    with pytest.raises(KeyError):
        m.on("Z99-unknown")


def test_task_scope_matches_fix_table(mp_fixes):
    m = mp_fixes(EXAMPLES / "corrected.v5.json")
    fixes = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}
    assert {k: list(v) for k, v in m.TASK_SCOPE.items()} == {
        **NEW_SCOPE,
        **PENDING_SCOPE,
        **LATER_SCOPE,
        **CANDIDATE_SCOPE,
    }
    assert all(fixes[i]["task_scope"] == NEW_SCOPE[i] for i in NEW)
    assert all(fixes[i]["task_scope"] == PENDING_SCOPE[i] for i in PENDING_SCOPE)
    assert all(fixes[i]["task_scope"] == LATER_SCOPE[i] for i in LATER_SCOPE)
    assert all(fixes[i]["task_scope"] == CANDIDATE_SCOPE[i] for i in CANDIDATE_SCOPE)
    assert all("task_scope" not in fixes[i] and i not in m.TASK_SCOPE for i in PENDING_ASSET)
    for fix_id, tasks in NEW_SCOPE.items():
        assert m.on(fix_id) is True
        assert all(m.in_scope(fix_id, task) for task in tasks)
        assert not m.in_scope(fix_id, "stamp_seal") and not m.in_scope(fix_id, None)
    with pytest.raises(KeyError):
        m.in_scope("A01-bottle19-contact", "pick_diverse_bottles")
    assert m.SETTLE_ANGULAR_DAMPING == fixes["S01-pr537-settle-damping"]["values"]["angular_damping"] == 5.0
    assert m.GRIPPER_FRICTION == fixes["U10-pr534-gripper-friction"]["values"]["static_friction"] == 1.0
    ball = fixes["S03-dump-bin-ball-inertia"]["values"]
    assert m.GARBAGE_BALL_RADIUS == ball["ball_radius_m"] == 0.008
    assert abs(0.4 * ball["ball_mass_kg"] * m.GARBAGE_BALL_RADIUS**2 - ball["inertia_after_kg_m2"]) < 1e-15
    assert m.SCAN_BOX_TARGET_SHIFT == fixes["E01-scan-object-box-offset"]["values"]["shift_m"] == 0.05
    regrasp = fixes[E03]["values"]["regrasp_contact_point_id"]
    assert m.DUMP_BIN_REGRASP_CONTACT_ID == regrasp["after"] == 4 and regrasp["before"] == 1
    tilt = fixes[A05]["values"]
    assert m.URDF_CONTACT_TILTS == {
        (tilt["modelname"], tilt["model_id"]): {"fix": A05, "x_deg": tuple(tilt["x_deg"])}
    }
    assert tilt["x_deg"] == [30.0, -30.0]
    shoe = fixes[E05]["values"]
    assert m.SHOE2_GRASP == {
        arm: (shoe[arm]["asset_contact_point"], shoe[arm]["local_z"]) for arm in ("left", "right")
    }
    assert m.SHOE2_GRASP == {"left": (1, -0.15), "right": (0, -0.15)}
    shoe4 = fixes[E06]["values"]
    axes = ("local_x", "local_y", "local_z")
    assert m.SHOE4_GRASP == {
        arm: (shoe4[arm]["asset_contact_point"], *(shoe4[arm][a] for a in axes)) for arm in ("left", "right")
    }
    assert m.SHOE4_GRASP == {"left": (1, None, None, -0.15), "right": (0, -0.033, 0.425, -0.315)}
    assert abs(-shoe["left"]["local_z"] * shoe["scale"] - shoe["shift_m"]) < 1e-12
    microwave = fixes[E07]["values"]
    assert m.MICROWAVE_FIRST_GRASP_PRE == microwave["pre_grasp_dis"]["after"] == 0.05
    assert microwave["pre_grasp_dis"]["before"] == 0.08
    assert list(m.MICROWAVE_FIRST_GRASP_SHIFT) == microwave["shift_local"] == [0.0, 0.0, -0.008]
    assert abs(-m.MICROWAVE_FIRST_GRASP_SHIFT[2] - microwave["shift_m"]) < 1e-12
    approach = fixes[E08]["values"]
    assert list(m.MICROWAVE_APPROACH_FAR) == approach["far_point_m"] == [0.07, 0.06]
    assert m.MICROWAVE_APPROACH_HOLD == approach["hold_constraint"] == [1, 1, 1, 0, 1, 1]
    assert m.MICROWAVE_APPROACH_ELBOW_MAX == approach["elbow_max_rad"] == 3.0
    assert m.MICROWAVE_APPROACH_REPLANS == approach["plans_max"] == 8
    # The fixes adopted after corrected.v5 are off in it; E07 is off in corrected.v6 as well and on in
    # corrected.v7; E08 is off in corrected.v7 and on only in corrected.v8.
    assert not any(m.on(i) for i in PENDING | LATER | CANDIDATE)
    off = mp_fixes(EXAMPLES / "corrected.v4.json")
    assert not any(off.on(i) for i in NEW | PENDING | LATER | CANDIDATE)
    v6 = mp_fixes(EXAMPLES / "corrected.v6.json")
    assert all(v6.on(i) for i in PENDING) and not any(v6.on(i) for i in LATER | CANDIDATE) and v6.on(U04)
    v7 = mp_fixes(EXAMPLES / "corrected.v7.json")
    assert all(v7.on(i) for i in PENDING | LATER) and v7.on(U04) and not any(v7.on(i) for i in CANDIDATE)
    assert all(v7.in_scope(i, t) for i, ts in LATER_SCOPE.items() for t in ts)
    assert not v7.in_scope(E07, "stamp_seal")
    v8 = mp_fixes(EXAMPLES / "corrected.v8.json")
    assert all(v8.on(i) for i in PENDING | LATER | CANDIDATE) and v8.on(U04)
    assert all(v8.in_scope(i, t) for i, ts in CANDIDATE_SCOPE.items() for t in ts)
    assert not v8.in_scope(E08, "stamp_seal")
    on = mp_fixes(EXAMPLES / "all-on.v1.json")
    assert all(not profile.on_any(*PLUS_IDS) for profile in (off, m, v6, v7, v8, on))
    for fix_id, tasks in {**PENDING_SCOPE, **LATER_SCOPE, **CANDIDATE_SCOPE}.items():
        assert on.on(fix_id) is True
        assert all(on.in_scope(fix_id, task) for task in tasks)
        assert not on.in_scope(fix_id, "stamp_seal") and not on.in_scope(fix_id, None)


def test_asset_overrides_values(mp_fixes):
    import numpy as np

    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    cases = [
        ("001_bottle", np.int64(19), [0.132] * 3, [0.8149] * 8, 0.15, 1.1363636),
        ("077_phone", 4, [0.078] * 3, [-0.0362, -0.0324], 0.0179, 0.2294872),
        ("110_basket", 1, 0.12, [1.3504, 1.3504], 0.1719, 1.4325),
    ]
    for name, model_id, scale, ys, height, local_y in cases:
        data = {"scale": scale, "contact_points_pose": [contact(y) for y in ys]}
        before = json.loads(json.dumps(data))
        out = m.apply_asset_overrides(name, model_id, data, UPRIGHT)
        assert data == before
        new, old = np.array(out["contact_points_pose"]), np.array(before["contact_points_pose"])
        assert np.allclose(new[:, 1, 3], local_y, atol=1e-6)
        scale_y = scale[1] if isinstance(scale, list) else scale
        assert np.allclose(new[:, 1, 3] * scale_y, height)
        flip = np.diag([1.0, -1.0, -1.0]) if name == "077_phone" else np.eye(3)
        assert np.allclose(new[:, :3, :3], old[:, :3, :3] @ flip, atol=1e-15)
        keep = np.ones((4, 4), bool)
        keep[1, 3] = False
        keep[:3, :3] = False
        assert np.array_equal(new[:, keep], old[:, keep])
    record = m.record()
    # all-on.v1 names every switch registered before the X layer.
    assert record["profile_name"] == "all-on" and record["enabled"] == sorted(set(m.KNOWN) - PLUS)
    assert [(r["modelname"], r["model_id"]) for r in record["asset_overrides_applied"]] == [
        ("001_bottle", 19),
        ("077_phone", 4),
        ("110_basket", 1),
    ]
    for data in ({"scale": [0.1] * 3}, {"scale": [0.1] * 3, "contact_points_pose": []}, None):
        assert m.apply_asset_overrides("001_bottle", 19, data) is data
    with pytest.raises(ValueError):
        m.apply_asset_overrides("001_bottle", 19, {"scale": [0.1, 0.2], "contact_points_pose": [contact(1)]})


def pot_contacts():
    # Shape of 060_kitchenpot's URDF annotation: contact_points with a link name and a 4x4 matrix.
    return [
        {"id": 0, "base": "link_0", "matrix": contact(0.009, 0.2), "group": 0},
        {"id": 1, "base": "link_0", "matrix": contact(-0.009, -0.4), "group": 0},
    ]


def x_turn(degree):
    import math

    import numpy as np

    a = math.radians(degree)
    return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])


def test_urdf_contact_tilt_off_returns_input_unchanged(mp_fixes):
    data = {"scale": [1.0] * 3, "contact_points": pot_contacts()}
    before = json.loads(json.dumps(data))
    for m in (mp_fixes(), mp_fixes(EXAMPLES / "corrected.v5.json")):
        assert m.on(A05) is False
        assert m.apply_urdf_contact_tilt("060_kitchenpot", 1, data) is data
        assert data == before and m.record()["asset_overrides_applied"] == []


def test_urdf_contact_tilt_turns_rotation_only(mp_fixes):
    import numpy as np

    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    assert m.on(A05) is True and A05 not in m.ASSET_FIX_IDS
    data = {"scale": [1.0] * 3, "contact_points": pot_contacts(), "other": [1, 2]}
    before = json.loads(json.dumps(data))
    out = m.apply_urdf_contact_tilt("060_kitchenpot", np.int64(1), data)
    assert out is not data and data == before
    assert out["other"] == before["other"] and out["scale"] == before["scale"]
    assert len(out["contact_points"]) == 2
    for point, old, degree in zip(out["contact_points"], before["contact_points"], (30.0, -30.0)):
        rest = {k: v for k, v in old.items() if k != "matrix"}
        assert {k: v for k, v in point.items() if k != "matrix"} == rest
        new, ref = np.array(point["matrix"]), np.array(old["matrix"])
        assert np.allclose(new[:3, :3], ref[:3, :3] @ x_turn(degree), atol=1e-15)
        assert np.allclose(new[:3, :3] @ new[:3, :3].T, np.eye(3), atol=1e-12)
        assert np.array_equal(new[:, 3], ref[:, 3]) and np.array_equal(new[3], ref[3])
        # Turned about the contact point's own x axis: that axis stays where it was.
        assert np.allclose(new[:3, 0], ref[:3, 0], atol=1e-15)
    (log,) = m.record()["asset_overrides_applied"]
    assert log["fix"] == A05 and (log["modelname"], log["model_id"]) == ("060_kitchenpot", 1)
    assert log["field"] == "contact_points" and log["x_deg"] == [30.0, -30.0]
    assert log["before"] == [p["matrix"] for p in before["contact_points"]]
    assert log["after"] == [p["matrix"] for p in out["contact_points"]]
    m.reset_asset_record()
    assert m.record()["asset_overrides_applied"] == []


def test_urdf_contact_tilt_leaves_other_assets_and_rejects_bad_input(mp_fixes):
    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    data = {"contact_points": pot_contacts()}
    for name, model_id in (("060_kitchenpot", 0), ("060_kitchenpot", 2), ("001_bottle", 1)):
        assert m.apply_urdf_contact_tilt(name, model_id, data) is data
    assert m.apply_urdf_contact_tilt("060_kitchenpot", None, data) is data
    assert m.apply_urdf_contact_tilt("060_kitchenpot", 1, None) is None
    for empty in ({}, {"contact_points": []}):
        assert m.apply_urdf_contact_tilt("060_kitchenpot", 1, empty) is empty
    assert m.record()["asset_overrides_applied"] == []
    three = {"contact_points": pot_contacts() + pot_contacts()[:1]}
    with pytest.raises(ValueError, match="3 contact points but 2 angles"):
        m.apply_urdf_contact_tilt("060_kitchenpot", 1, three)
    with pytest.raises(ValueError, match="not a finite 4x4"):
        bad = pot_contacts()
        bad[1]["matrix"] = bad[1]["matrix"][:3]
        m.apply_urdf_contact_tilt("060_kitchenpot", 1, {"contact_points": bad})
    assert m.record()["asset_overrides_applied"] == []


def cup_model_data():
    # Shape of 021_cup variant 6's model_data.json: two points of another convention, no groups or target.
    return {
        "scale": [0.04] * 3,
        "contact_points_pose": [contact(1.2), contact(0.5, -0.3)],
        "contact_points_discription": ["handle", "inside"],
        "functional_matrix": [contact(1.625, 0.0)],
        "functional_point_discription": [""],
        "center": [0.0, 0.7, 0.28],
        "extents": [1.3, 1.5, 1.6],
    }


def test_asset_replace_fields_off_returns_input_unchanged(mp_fixes):
    data = cup_model_data()
    before = json.loads(json.dumps(data))
    for m in (mp_fixes(), mp_fixes(EXAMPLES / "corrected.v5.json")):
        assert m.on(A06) is False
        assert m.apply_asset_overrides("021_cup", 6, data, UPRIGHT) is data
        assert data == before and m.record()["asset_overrides_applied"] == []


def test_asset_replace_fields_replaces_whole_fields(mp_fixes):
    import numpy as np

    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    fixes = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}
    assert m.on(A06) is True and A06 in m.ASSET_FIX_IDS
    assert [key for key, entry in m.ASSET_OVERRIDES.items() if entry["fix"] == A06] == [("021_cup", 6)]
    fields = m.ASSET_OVERRIDES[("021_cup", 6)]["replace_fields"]
    assert sorted(fields) == sorted(fixes[A06]["values"]["fields"])
    data = cup_model_data()
    before = json.loads(json.dumps(data))
    # No pose needed: replace_fields has no placement condition.
    out = m.apply_asset_overrides("021_cup", np.int64(6), data)
    assert out is not data and data == before
    assert {k: v for k, v in out.items() if k not in fields} == {
        k: v for k, v in before.items() if k not in fields
    }
    for key, value in fields.items():
        assert out[key] == value and out[key] is not value
    # The result holds deep copies: changing it leaves the table and the next result alone.
    out["contact_points_pose"][0][0][3] = 99.0
    assert fields["contact_points_pose"][0][0][3] != 99.0
    assert m.apply_asset_overrides("021_cup", 6, data)["contact_points_pose"] == fields["contact_points_pose"]
    first, second = m.record()["asset_overrides_applied"]
    assert first == second
    assert first["fix"] == A06 and (first["modelname"], first["model_id"]) == ("021_cup", 6)
    assert first["field"] == sorted(fields)
    # Fields the asset does not have are logged as None before.
    assert first["before"] == {key: before.get(key) for key in fields}
    assert first["before"]["contact_points_group"] is None and first["before"]["target_pose"] is None
    assert first["after"] == fields
    m.reset_asset_record()
    assert m.record()["asset_overrides_applied"] == []


def profile_without(tmp_path, *fix_ids):
    # all-on.v1.json with the given fixes switched off.
    data = json.loads((EXAMPLES / "all-on.v1.json").read_text())
    data["name"] = "all-on-without"
    for fix_id in fix_ids:
        data["fixes"][fix_id] = False
    path = tmp_path / ("all-on-without-" + "-".join(fix_ids) + ".json")
    path.write_text(json.dumps(data))
    return path


def test_asset_replace_fields_leaves_other_assets(mp_fixes, tmp_path):
    m = mp_fixes(profile_without(tmp_path, A07))
    assert m.on(A06) is True and m.on(A07) is False
    data = cup_model_data()
    # Variant 7 is not in CUP67_LAYOUT: it keeps the upstream annotation.
    for name, model_id in (
        ("021_cup", 7),
        ("021_cup", 5),
        ("021_cup", 0),
        ("002_bowl", 6),
        ("021_cup", None),
    ):
        assert m.apply_asset_overrides(name, model_id, data, UPRIGHT) is data
    assert m.apply_asset_overrides("021_cup", 6, None) is None
    assert m.record()["asset_overrides_applied"] == []


def test_cup6_layout_values(mp_fixes):
    import numpy as np

    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    values = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}[A06]["values"]
    g = values["geometry"]
    assert m.CUP67_LAYOUT == {6: values["layout"]} == {6: "body"}
    assert {k: m.CUP67_RIM[6][k] for k in ("y_top", "zc", "scale")} == {
        k: g[k] for k in ("y_top", "zc", "scale")
    }
    f = m.cup67_fields(6)
    assert f == m.ASSET_OVERRIDES[("021_cup", 6)]["replace_fields"]
    poses = np.array(f["contact_points_pose"])
    assert poses.shape == (4, 4, 4)
    # All four points on the body axis, 1 cm below the rim (model units: 0.01 / scale).
    assert m.CUP67_BODY_DEPTH_M == 0.01
    assert np.allclose(poses[:, :3, 3], [0.0, g["y_top"] - 0.01 / g["scale"], g["zc"]])
    # Points 0/2 and 1/3 are the same; 0 and 1 are turned 90 and 270 degrees about local y (fingers along x).
    assert np.array_equal(poses[0], poses[2]) and np.array_equal(poses[1], poses[3])
    assert np.allclose(poses[0, :3, :3], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-12)
    assert np.allclose(poses[1, :3, :3], [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-12)
    assert np.allclose(poses[:, 3], [0, 0, 0, 1])
    assert f["contact_points_group"] == [[0, 1], [2, 3]] and f["contact_points_mask"] == [True, True]
    assert len(f["contact_points_discription"]) == 4
    (functional,) = np.array(f["functional_matrix"])
    (target,) = np.array(f["target_pose"])
    assert np.allclose(functional[:3, 3], [0.0, 0.0, g["zc"]]) and np.allclose(
        target[:3, 3], [0.0, 0.0, g["zc"]]
    )
    assert np.allclose(functional[:3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    assert np.allclose(target[:3, :3], np.eye(3))


def shoe4_model_data():
    # Shape of 041_shoe variant 4's model_data.json: one point with the two finger orientations.
    data = shoe_model_data()
    data["contact_points_pose"] = [contact(0.45, 0.25), contact(0.45, -0.25)]
    return data


def test_shoe4_grasp_config_keeps_the_point_of_the_arm(mp_fixes):
    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    values = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}[E06]["values"]
    data = shoe4_model_data()
    before = json.loads(json.dumps(data))
    out = {}
    for arm in ("left", "right"):
        out[arm] = m.shoe4_grasp_config(data, arm)
        assert out[arm] is not data and data == before
        v = values[arm]
        expected = json.loads(json.dumps(before["contact_points_pose"][v["asset_contact_point"]]))
        for row, axis in enumerate(("local_x", "local_y", "local_z")):
            if v[axis] is not None:
                expected[row][3] = v[axis]
        assert out[arm]["contact_points_pose"] == [expected]
        assert out[arm]["contact_points_group"] == [[0]] and out[arm]["contact_points_mask"] == [True]
        # The rotation is the asset point's; only the listed translation entries change.
        point = out[arm]["contact_points_pose"][0]
        asset = before["contact_points_pose"][v["asset_contact_point"]]
        assert [row[:3] for row in point] == [row[:3] for row in asset] and point[3] == asset[3]
        rest = {
            k: v
            for k, v in before.items()
            if k not in ("contact_points_pose", "contact_points_group", "contact_points_mask")
        }
        assert {k: v for k, v in out[arm].items() if k in rest} == rest and set(out[arm]) == set(before)
    # Left: the asset's point 1, x and y kept, z -0.15; right: the asset's point 0 at (-0.033, 0.425, -0.315).
    left, right = out["left"]["contact_points_pose"][0], out["right"]["contact_points_pose"][0]
    assert [left[0][3], left[1][3], left[2][3]] == [0.01, 0.45, -0.15]
    assert [right[0][3], right[1][3], right[2][3]] == [-0.033, 0.425, -0.315]
    # The kept point is a copy.
    right[0][0] = 5.0
    assert data == before
    with pytest.raises(KeyError):
        m.shoe4_grasp_config(data, "both")


def place_shoe_e06_block():
    # The statements patch 0024 adds to place_shoe.load_actors (after E05's), as they are in the bundle.
    name = next(p["file"] for p in patchset.load_bundle()["manifest"]["patches"] if p["fix_ids"] == [E06])
    diff = (patchset.BUNDLE / name).read_text().split("diff --git a/envs/place_shoe.py", 1)[1]
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    block = textwrap.dedent("\n".join(added))
    assert block.startswith(f'if _mp_fixes.on("{E06}") and _mp_fixes.in_scope("{E06}", self.task_name):')
    return compile(block, "place_shoe.py (E06 call site)", "exec")


@pytest.mark.parametrize(
    "profile, task, shoe_id, x, expected",
    [
        (None, "place_shoe", 4, -0.1, None),
        ("corrected.v5.json", "place_shoe", 4, -0.1, None),
        ("without-E06", "place_shoe", 4, -0.1, None),
        ("all-on.v1.json", "place_shoe", 4, -0.1, ("shoe4", "left")),
        ("all-on.v1.json", "place_shoe", 4, 0.1, ("shoe4", "right")),
        ("all-on.v1.json", "place_shoe", "int64", 0.1, ("shoe4", "right")),
        ("all-on.v1.json", "place_dual_shoes", 4, -0.1, None),
        ("all-on.v1.json", "place_shoe", 3, -0.1, None),
        # Both on: each acts only on its own variant.
        ("all-on.v1.json", "place_shoe", 2, -0.1, ("shoe2", "left")),
        ("all-on.v1.json", "place_shoe", 2, 0.1, ("shoe2", "right")),
        # E06 on and E05 off: shoe 2 keeps the asset's points; E05 on and E06 off: shoe 4 does.
        ("without-E05", "place_shoe", 2, 0.1, None),
        ("without-E05", "place_shoe", 4, 0.1, ("shoe4", "right")),
        ("without-E06", "place_shoe", 2, 0.1, ("shoe2", "right")),
    ],
)
def test_place_shoe_e05_e06_call_sites(mp_fixes, tmp_path, profile, task, shoe_id, x, expected):
    import numpy as np

    if profile in ("without-E05", "without-E06"):
        path = profile_without(tmp_path, E05 if profile == "without-E05" else E06)
    else:
        path = None if profile is None else EXAMPLES / profile
    m = mp_fixes(path)
    data = shoe4_model_data() if shoe_id in (4, "int64") else shoe_model_data()
    before = json.loads(json.dumps(data))
    pose = SimpleNamespace(p=np.array([x, -0.1, 0.75]))
    shoe = SimpleNamespace(config=data, get_pose=lambda: pose)
    sid = np.int64(4) if shoe_id == "int64" else shoe_id
    task_self = SimpleNamespace(shoe=shoe, shoe_id=sid, task_name=task)
    # As in place_shoe.load_actors: the E05 statements, then the E06 statements.
    namespace = {"_mp_fixes": m, "self": task_self}
    exec(place_shoe_e05_block(), namespace)
    exec(place_shoe_e06_block(), namespace)
    assert data == before
    if expected is None:
        # Switch off, another shoe, or a task outside the scope: the config is the loaded one, untouched.
        assert shoe.config is data
    else:
        which, arm = expected
        config = m.shoe4_grasp_config if which == "shoe4" else m.shoe2_grasp_config
        assert shoe.config == config(data, arm)


def open_microwave_e07_blocks():
    # The code patch 0025 adds to envs/open_microwave.py, as it is in the bundle: the method defined in the
    # class body under both switches, and the first-grasp call site inside U04's branch of play_once.
    name = next(p["file"] for p in patchset.load_bundle()["manifest"]["patches"] if p["fix_ids"] == [E07])
    diff = (patchset.BUNDLE / name).read_text().split("diff --git a/envs/open_microwave.py", 1)[1]
    hunk = [ln for ln in diff.splitlines() if not ln.startswith(("---", "+++", "@@", "index"))][1:]
    added = [ln[1:] for ln in hunk if ln.startswith("+")]
    split = next(i for i, ln in enumerate(added) if ln.strip().startswith(f'if _mp_fixes.on("{E07}") and'))
    method = textwrap.dedent("\n".join(added[:split]))
    assert method.startswith(f'if _mp_fixes.on("{U04}") and _mp_fixes.on("{E07}"):')
    # The call site: an if/else whose else branch is U04's line (removed and added back, indented).
    u04_grasp = (
        "self.move(self.grasp_actor(self.microwave, arm_tag=arm_tag, pre_grasp_dis=0.08, contact_point_id=0))"
    )
    assert [ln[1:].strip() for ln in hunk if ln.startswith("-")] == [u04_grasp]
    call = textwrap.dedent("\n".join(added[split:]))
    assert call.startswith(f'if _mp_fixes.on("{E07}") and _mp_fixes.in_scope("{E07}", self.task_name):')
    assert call.rstrip().endswith("else:\n    " + u04_grasp)
    return (
        compile(method, "open_microwave.py (E07 method)", "exec"),
        compile(call, "open_microwave.py (E07 call site)", "exec"),
    )


class FakeQuaternions:
    @staticmethod
    def mat2quat(m):
        import numpy as np

        return np.array([1.0, 0.0, 0.0, 0.0])


class FakeMicrowave:
    def __init__(self, matrix):
        self.matrix = matrix
        self.name = "044_microwave"

    def get_contact_point(self, idx, ret="list"):
        import numpy as np

        if ret == "matrix":
            return np.array(self.matrix[idx])
        return ("asset", idx, ret)


def e07_task(mp, matrix, task_name="open_microwave"):
    import numpy as np

    method, call = open_microwave_e07_blocks()
    namespace = {
        "_mp_fixes": mp,
        "np": np,
        "t3d": SimpleNamespace(quaternions=FakeQuaternions),
        "sapien": SimpleNamespace(Pose=lambda p, q: ("Pose", p, q)),
    }
    exec(method, namespace)
    calls, moves = [], []
    attrs = {"task_name": task_name, "microwave": FakeMicrowave(matrix)}

    def grasp_actor(actor, arm_tag=None, pre_grasp_dis=None, contact_point_id=None):
        calls.append((actor, arm_tag, pre_grasp_dis, contact_point_id))
        return "grasp"

    task = SimpleNamespace(**attrs, grasp_actor=grasp_actor, move=moves.append)
    if "e07_first_grasp" in namespace:
        task.e07_first_grasp = lambda arm: namespace["e07_first_grasp"](task, arm)
    return namespace, call, task, calls, moves


@pytest.mark.parametrize(
    "profile, task_name, method, shifted",
    [
        (None, "open_microwave", False, False),
        ("corrected.v6.json", "open_microwave", False, False),
        ("corrected.v7.json", "open_microwave", True, True),
        ("all-on.v1.json", "open_microwave", True, True),
        ("all-on.v1.json", "open_microwave_other", True, False),
        ("without-E07", "open_microwave", False, False),
        # U04 off: the method is not defined (in play_once the call site is inside U04's branch).
        ("without-U04", "open_microwave", False, None),
    ],
)
def test_open_microwave_e07_first_grasp(mp_fixes, tmp_path, profile, task_name, method, shifted):
    import numpy as np

    if profile and profile.startswith("without-"):
        path = profile_without(tmp_path, E07 if profile == "without-E07" else U04)
    else:
        path = None if profile is None else EXAMPLES / profile
    m = mp_fixes(path)
    # Contact point 0 turned by 0.4 rad about y, so its local z axis is not the world z axis.
    c, s = np.cos(0.4), np.sin(0.4)
    point0 = [[c, 0.0, s, 0.3], [0.0, 1.0, 0.0, -0.1], [-s, 0.0, c, 0.9], [0.0, 0.0, 0.0, 1.0]]
    matrix = [point0, np.eye(4).tolist()]
    namespace, call, task, calls, moves = e07_task(m, matrix, task_name)
    assert ("e07_first_grasp" in namespace) is method
    if shifted is None:
        return
    exec(call, {"_mp_fixes": m, "self": task, "arm_tag": "left"})
    assert moves == ["grasp"] and len(calls) == 1
    actor, arm, pre, cid = calls[0]
    assert arm == "left" and cid == 0
    if not shifted:
        # Switch off or task outside the scope: U04's grasp of the microwave itself from 0.08.
        assert actor is task.microwave and pre == 0.08
        return
    assert actor is not task.microwave and pre == m.MICROWAVE_FIRST_GRASP_PRE == 0.05
    moved = np.array(actor.get_contact_point(0, "matrix"))
    original = np.array(point0)
    # Moved by 8 mm along contact point 0's own z axis, towards the hinge (-z); rotation unchanged.
    assert np.allclose(moved[:3, :3], original[:3, :3])
    assert np.allclose(moved[:3, 3] - original[:3, 3], original[:3, 2] * -0.008)
    assert abs(np.linalg.norm(moved[:3, 3] - original[:3, 3]) - 0.008) < 1e-12
    assert np.array_equal(np.array(task.microwave.get_contact_point(0, "matrix")), original)
    assert actor.get_contact_point(0, "list")[:3] == moved[:3, 3].tolist()
    assert actor.get_contact_point(0, "pose")[0] == "Pose"
    # Other contact points and attributes are the microwave's.
    assert actor.get_contact_point(1, "list") == ("asset", 1, "list")
    assert actor.name == "044_microwave"


def cup7_model_data():
    # Shape of 021_cup variant 7's model_data.json: scale 0.08, two points of another convention.
    data = cup_model_data()
    data["scale"] = [0.08] * 3
    data["functional_matrix"] = [contact(1.719, 0.0)]
    return data


def test_cup7_scale_off_returns_input_unchanged(mp_fixes, tmp_path):
    data = cup7_model_data()
    before = json.loads(json.dumps(data))
    for profile in (None, EXAMPLES / "corrected.v5.json", profile_without(tmp_path, A07)):
        m = mp_fixes(profile)
        assert m.on(A07) is False
        assert m.apply_asset_overrides("021_cup", 7, data, UPRIGHT) is data
        assert data == before and m.record()["asset_overrides_applied"] == []


def test_cup7_scale_replaces_scale_and_points(mp_fixes):
    import numpy as np

    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    values = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}[A07]["values"]
    assert m.on(A07) is True and A07 in m.ASSET_FIX_IDS
    assert [key for key, entry in m.ASSET_OVERRIDES.items() if entry["fix"] == A07] == [("021_cup", 7)]
    fields = m.ASSET_OVERRIDES[("021_cup", 7)]["replace_fields"]
    assert sorted(fields) == sorted(values["fields"])
    assert m.CUP7_SCALE == 0.04 and fields["scale"] == values["scale"]["after"] == [0.04] * 3
    assert m.CUP67_RIM[7]["scale"] == values["scale"]["before"][0] == 0.08
    data = cup7_model_data()
    before = json.loads(json.dumps(data))
    out = m.apply_asset_overrides("021_cup", np.int64(7), data)
    assert out is not data and data == before
    assert out["scale"] == [0.04] * 3
    assert {k: v for k, v in out.items() if k not in fields} == {
        k: v for k, v in before.items() if k not in fields
    }
    # A06's body layout computed for scale 0.04: points on the body axis, 1 cm below the rim at that scale.
    assert {k: v for k, v in out.items() if k != "scale"} == {
        **{k: v for k, v in before.items() if k not in fields},
        **m.cup67_fields(7, "body", scale=0.04),
    }
    g = m.CUP67_RIM[7]
    assert {"y_top": g["y_top"], "zc": g["zc"]} == {k: values["geometry"][k] for k in ("y_top", "zc")}
    poses = np.array(out["contact_points_pose"])
    assert poses.shape == (4, 4, 4)
    assert np.allclose(poses[:, :3, 3], [0.0, g["y_top"] - 0.01 / 0.04, g["zc"]])
    assert np.allclose(poses[0, :3, :3], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-12)
    assert np.allclose(poses[1, :3, :3], [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-12)
    assert out["contact_points_group"] == [[0, 1], [2, 3]] and out["contact_points_mask"] == [True, True]
    (functional,) = np.array(out["functional_matrix"])
    assert np.allclose(functional[:3, 3], [0.0, 0.0, g["zc"]])
    (log,) = m.record()["asset_overrides_applied"]
    assert log["fix"] == A07 and (log["modelname"], log["model_id"]) == ("021_cup", 7)
    assert log["field"] == sorted(fields) and "scale" in log["field"]
    assert log["before"]["scale"] == [0.08] * 3 and log["after"]["scale"] == [0.04] * 3
    assert log["before"] == {key: before.get(key) for key in fields} and log["after"] == fields


def test_cup7_scale_acts_only_on_variant_7(mp_fixes, tmp_path):
    m = mp_fixes(profile_without(tmp_path, A06))
    assert m.on(A07) is True and m.on(A06) is False
    for name, model_id in (
        ("021_cup", 6),
        ("021_cup", 5),
        ("021_cup", 1),
        ("002_bowl", 7),
        ("021_cup", None),
    ):
        data = cup_model_data()
        assert m.apply_asset_overrides(name, model_id, data, UPRIGHT) is data
    assert m.record()["asset_overrides_applied"] == []
    assert m.apply_asset_overrides("021_cup", 7, cup7_model_data())["scale"] == [0.04] * 3


def test_cup67_fields_with_scale(mp_fixes):
    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    rim = json.loads(json.dumps(m.CUP67_RIM, default=list))
    # Variant 6 is loaded at 0.04 already: A06's data do not change with an explicit scale.
    assert (
        m.cup67_fields(6)
        == m.cup67_fields(6, scale=0.04)
        == m.ASSET_OVERRIDES[("021_cup", 6)]["replace_fields"]
    )
    a, b = m.cup67_fields(7, "body"), m.cup67_fields(7, "body", scale=0.04)
    # Only the height of the points below the rim depends on the scale (0.01 m / scale).
    shift = a["contact_points_pose"][0][1][3] - b["contact_points_pose"][0][1][3]
    assert abs(shift - (0.01 / 0.04 - 0.01 / 0.08)) < 1e-12
    assert a["functional_matrix"] == b["functional_matrix"] and a["target_pose"] == b["target_pose"]
    # The table itself is not changed by a call with a scale.
    assert json.loads(json.dumps(m.CUP67_RIM, default=list)) == rim and m.CUP67_RIM[7]["scale"] == 0.08


def create_actor_a07_block():
    # The statements patch 0023 adds to create_actor in envs/utils/create_actor.py, as they are in the bundle.
    name = next(p["file"] for p in patchset.load_bundle()["manifest"]["patches"] if p["fix_ids"] == [A07])
    diff = (patchset.BUNDLE / name).read_text().split("diff --git a/envs/utils/create_actor.py", 1)[1]
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    block = textwrap.dedent("\n".join(added))
    assert block.startswith(f'if _mp_fixes.on("{A07}") and isinstance(model_data, dict):')
    return compile(block, "create_actor.py (A07 statements)", "exec")


@pytest.mark.parametrize(
    "profile, modelname, model_id, data, expected",
    [
        (None, "021_cup", 7, "cup7", [0.08] * 3),
        ("corrected.v5.json", "021_cup", 7, "cup7", [0.08] * 3),
        ("all-on.v1.json", "021_cup", 7, "cup7", [0.04] * 3),
        ("all-on.v1.json", "021_cup", 6, "cup6", [0.04] * 3),
        ("all-on.v1.json", "001_bottle", 3, "other", [0.132] * 3),
        ("all-on.v1.json", "021_cup", 7, None, (1, 1, 1)),
    ],
)
def test_create_actor_rereads_the_scale(mp_fixes, profile, modelname, model_id, data, expected):
    m = mp_fixes(None if profile is None else EXAMPLES / profile)
    model_data = {
        "cup7": cup7_model_data(),
        "cup6": cup_model_data(),
        "other": {"scale": [0.132] * 3, "contact_points_pose": [contact(0.5)]},
        None: None,
    }[data]
    # As in create_actor: scale comes from the asset file when it has one, else the argument (1, 1, 1).
    scale = model_data["scale"] if model_data is not None else (1, 1, 1)
    if m.on_any(*m.ASSET_FIX_IDS):
        model_data = m.apply_asset_overrides(modelname, model_id, model_data, UPRIGHT)
    namespace = {"_mp_fixes": m, "model_data": model_data, "scale": scale}
    exec(create_actor_a07_block(), namespace)
    assert namespace["scale"] == expected


def shoe_model_data():
    # Shape of 041_shoe variant 2's model_data.json: one point with the two finger orientations.
    return {
        "scale": [0.11] * 3,
        "contact_points_pose": [contact(0.367, 0.2), contact(0.367, -0.2)],
        "contact_points_group": [[0, 1]],
        "contact_points_mask": [True],
        "contact_points_discription": ["", ""],
        "functional_matrix": [contact(0.1, 0.0)],
        "extents": [1.0, 2.0, 3.0],
    }


def test_shoe2_grasp_config_keeps_the_point_of_the_arm(mp_fixes):
    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    values = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}[E05]["values"]
    data = shoe_model_data()
    before = json.loads(json.dumps(data))
    out = {}
    for arm in ("left", "right"):
        out[arm] = m.shoe2_grasp_config(data, arm)
        assert out[arm] is not data and data == before
        expected = json.loads(json.dumps(before["contact_points_pose"][values[arm]["asset_contact_point"]]))
        expected[2][3] = values[arm]["local_z"]
        assert out[arm]["contact_points_pose"] == [expected]
        assert out[arm]["contact_points_group"] == [[0]] and out[arm]["contact_points_mask"] == [True]
        # Only the position along local z moves (-0.02 to -0.15 here); rotation and other entries stay.
        assert out[arm]["contact_points_pose"][0][:2] == expected[:2]
        rest = {
            k: v
            for k, v in before.items()
            if k not in ("contact_points_pose", "contact_points_group", "contact_points_mask")
        }
        assert {k: v for k, v in out[arm].items() if k in rest} == rest and set(out[arm]) == set(before)
    assert out["left"]["contact_points_pose"] != out["right"]["contact_points_pose"]
    # The kept point is a copy.
    out["left"]["contact_points_pose"][0][0][0] = 5.0
    assert data == before
    with pytest.raises(KeyError):
        m.shoe2_grasp_config(data, "both")


def place_shoe_e05_block():
    # The statements patch 0022 adds to place_shoe.load_actors, as they are in the bundle.
    name = next(p["file"] for p in patchset.load_bundle()["manifest"]["patches"] if p["fix_ids"] == [E05])
    diff = (patchset.BUNDLE / name).read_text().split("diff --git a/envs/place_shoe.py", 1)[1]
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert added[0] == "from . import _mp_fixes"
    block = textwrap.dedent("\n".join(added[1:]))
    assert block.startswith(f'if _mp_fixes.on("{E05}") and _mp_fixes.in_scope("{E05}", self.task_name):')
    return compile(block, "place_shoe.py (E05 call site)", "exec")


@pytest.mark.parametrize(
    "profile, task, shoe_id, x, arm",
    [
        (None, "place_shoe", 2, -0.1, None),
        ("corrected.v5.json", "place_shoe", 2, -0.1, None),
        ("all-on.v1.json", "place_shoe", 2, -0.1, "left"),
        ("all-on.v1.json", "place_shoe", 2, 0.1, "right"),
        ("all-on.v1.json", "place_shoe", "int64", 0.1, "right"),
        ("all-on.v1.json", "place_shoe", 3, -0.1, None),
        ("all-on.v1.json", "place_shoe", 4, 0.1, None),
        ("all-on.v1.json", "place_dual_shoes", 2, -0.1, None),
    ],
)
def test_place_shoe_call_site(mp_fixes, profile, task, shoe_id, x, arm):
    import numpy as np

    m = mp_fixes(None if profile is None else EXAMPLES / profile)
    data = shoe_model_data()
    before = json.loads(json.dumps(data))
    pose = SimpleNamespace(p=np.array([x, -0.1, 0.75]))
    shoe = SimpleNamespace(config=data, get_pose=lambda: pose)
    task_self = SimpleNamespace(
        shoe=shoe, shoe_id=np.int64(2) if shoe_id == "int64" else shoe_id, task_name=task
    )
    exec(place_shoe_e05_block(), {"_mp_fixes": m, "self": task_self})
    assert data == before
    if arm is None:
        # Switch off, another shoe, or a task outside the scope: the config is the loaded one, untouched.
        assert shoe.config is data
    else:
        assert shoe.config == m.shoe2_grasp_config(data, arm)


@pytest.mark.parametrize(
    "pose, applied",
    [
        (SimpleNamespace(q=[0.707, 0.707, 0.0, 0.0]), True),
        ([0.1, -0.1, 0.74, 0.5, 0.5, 0.5, 0.5], True),
        (SimpleNamespace(q=[0.5, -0.5, 0.5, -0.5]), False),
        (None, False),
    ],
)
def test_phone_override_needs_local_y_up(mp_fixes, pose, applied):
    m = mp_fixes(EXAMPLES / "all-on.v1.json")
    data = {"scale": [0.078] * 3, "contact_points_pose": [contact(-0.0362), contact(-0.0324)]}
    out = m.apply_asset_overrides("077_phone", 4, data, pose)
    (log,) = m.record()["asset_overrides_applied"]
    if applied:
        assert out is not data and log["local_axis_world_z"] > 0.99
        assert [p[1][3] for p in out["contact_points_pose"]] == [0.0179 / 0.078] * 2
    else:
        assert out is data and "before" not in log
        assert log["skipped"] == ("no pose given" if pose is None else "local +y not up")
        assert log["local_axis_world_z"] is None if pose is None else log["local_axis_world_z"] < -0.99
    for name, model_id, y in (("001_bottle", 19, 0.15 / 0.132), ("110_basket", 1, 0.1719 / 0.12)):
        other = {
            "scale": [0.132 if name == "001_bottle" else 0.12] * 3,
            "contact_points_pose": [contact(1.0)],
        }
        assert m.apply_asset_overrides(name, model_id, other, pose)["contact_points_pose"][0][1][3] == y


def test_switch_module_rejects_bad_profiles(mp_fixes, tmp_path):
    for name, text in {
        "unknown": json.dumps({"schema": 1, "name": "x", "fixes": {"Z99-unknown": True}}),
        "non_bool": json.dumps({"schema": 1, "name": "x", "fixes": {"A01-bottle19-contact": 1}}),
        "schema": json.dumps({"schema": 2, "name": "x", "fixes": {}}),
        "broken": "{",
    }.items():
        path = tmp_path / f"{name}.json"
        path.write_text(text)
        with pytest.raises((KeyError, ValueError)):
            mp_fixes(path).on("A01-bottle19-contact")
    with pytest.raises(OSError):
        mp_fixes(tmp_path / "missing.json").on("A01-bottle19-contact")


# ---------------------------------------------------------------------------
# P02: selecting the patched cuRobo overlay. Fake overlays only; no cuRobo, no GPU.

RUNNER = """
import importlib.util, json, sys

spec = importlib.util.spec_from_file_location("mp_fixes_under_test", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
out = {}


def attempt(name, fn):
    try:
        out[name] = {"ok": fn()}
    except RuntimeError as error:
        out[name] = {"error": str(error)}

"""


def curobo_bundle():
    return json.loads(CUROBO_MANIFEST.read_text())


def fake_overlay(root, marker=True, **override):
    """<root>/src/curobo/__init__.py plus <root>/MP_OVERLAY.json, like native/curobo_overlay.py builds."""
    (root / "src" / "curobo").mkdir(parents=True)
    (root / "src" / "curobo" / "__init__.py").write_text(f"WHERE = {str(root)!r}\n")
    if marker:
        m = curobo_bundle()
        data = {"base_commit": m["upstream"]["base_commit"], "applied_tree": m["applied_tree"], **override}
        (root / "MP_OVERLAY.json").write_text(json.dumps(data))
    return root


def run_switch(switch_file, cwd, body, profile=None, overlay=None, pythonpath=None, arg=""):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"MP_ROBOTWIN_FIX_PROFILE", "MP_CUROBO_OVERLAY", "PYTHONPATH"}
    }
    for key, value in (
        ("MP_ROBOTWIN_FIX_PROFILE", profile),
        ("MP_CUROBO_OVERLAY", overlay),
        ("PYTHONPATH", pythonpath),
    ):
        if value is not None:
            env[key] = str(value)
    script = RUNNER + textwrap.dedent(body) + "\nprint(json.dumps(out))\n"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(switch_file), arg],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.splitlines()[-1])


def test_curobo_constants_match_curobo_bundle(mp_fixes):
    m, c = mp_fixes(), curobo_bundle()
    assert m.CUROBO_FIX_ID == P02 and P02 in m.KNOWN
    assert m.CUROBO_BASE_COMMIT == c["upstream"]["base_commit"]
    assert m.CUROBO_PATCHED_TREE == c["applied_tree"]
    assert P02 in [i for p in c["patches"] for i in p["fix_ids"]]
    assert (m.CUROBO_OVERLAY_ENV, m.CUROBO_OVERLAY_MARKER) == (c["overlay"]["env"], c["overlay"]["marker"])


def test_p02_on_imports_curobo_from_overlay(switch_file, tmp_path):
    overlay = fake_overlay(tmp_path / "overlay")
    body = """
    attempt("on", lambda: m.on(m.CUROBO_FIX_ID))
    attempt("first", m.use_patched_curobo)
    attempt("again", m.use_patched_curobo)
    import curobo

    out["curobo_file"] = curobo.__file__
    out["where"] = curobo.WHERE
    attempt("after_import", m.use_patched_curobo)
    out["state"] = m.curobo_state()
    out["path0"] = sys.path[0]
    out["copies"] = sys.path.count(sys.path[0])
    """
    out = run_switch(switch_file, tmp_path, body, profile=EXAMPLES / "corrected.v4.json", overlay=overlay)
    selected = {
        "overlay": str(overlay),
        "package": os.path.realpath(overlay / "src" / "curobo"),
        "applied_tree": curobo_bundle()["applied_tree"],
        "marker_sha256": sha(overlay / "MP_OVERLAY.json"),
    }
    assert out["on"] == {"ok": True}
    assert out["first"] == out["again"] == out["after_import"] == {"ok": selected}
    assert os.path.realpath(out["curobo_file"]) == os.path.realpath(overlay / "src/curobo/__init__.py")
    assert out["where"] == str(overlay)
    assert out["state"] == {"p02": True, **selected}
    assert (out["path0"], out["copies"]) == (str(overlay / "src"), 1)


@pytest.mark.parametrize(
    "case, expected",
    [
        ("unset", "None"),
        ("relative", "'relative/overlay'"),
        ("missing_marker", "MP_OVERLAY.json"),
        ("wrong_tree", "applied_tree '0000000000000000000000000000000000000000'"),
        ("wrong_base", "base_commit '1111111111111111111111111111111111111111'"),
        ("imported_elsewhere", "already imported"),
    ],
)
def test_p02_on_refuses_bad_overlay(switch_file, tmp_path, case, expected):
    marker = {"missing_marker": False}.get(case, True)
    wrong = {"wrong_tree": {"applied_tree": "0" * 40}, "wrong_base": {"base_commit": "1" * 40}}
    override = wrong.get(case, {})
    overlay = fake_overlay(tmp_path / "overlay", marker=marker, **override)
    stock = tmp_path / "stock"
    (stock / "curobo").mkdir(parents=True)
    (stock / "curobo" / "__init__.py").write_text("WHERE = 'stock'\n")
    env_overlay = {"unset": None, "relative": "relative/overlay"}.get(case, overlay)
    body = """
    if sys.argv[2] == "import":
        import curobo
    attempt("use", m.use_patched_curobo)
    out["curobo_from"] = getattr(sys.modules.get("curobo"), "WHERE", None)
    """
    out = run_switch(
        switch_file,
        tmp_path,
        body,
        profile=EXAMPLES / "corrected.v4.json",
        overlay=env_overlay,
        pythonpath=stock if case == "imported_elsewhere" else None,
        arg="import" if case == "imported_elsewhere" else "",
    )
    message = out["use"]["error"]
    assert "MP_CUROBO_OVERLAY" in message and expected in message
    if case not in ("unset", "relative"):
        assert str(overlay) in message
    assert out["curobo_from"] == ("stock" if case == "imported_elsewhere" else None)


@pytest.mark.parametrize("profile", [None, EXAMPLES / "corrected.v3.json"])
def test_p02_off_refuses_overlay_on_sys_path(switch_file, tmp_path, profile):
    overlay = fake_overlay(tmp_path / "overlay")
    body = """
    attempt("first", lambda: m.on("A01-bottle19-contact"))
    attempt("second", lambda: m.on("A01-bottle19-contact"))
    out["imported"] = "curobo" in sys.modules
    """
    out = run_switch(switch_file, tmp_path, body, profile=profile, pythonpath=overlay / "src")
    for name in ("first", "second"):
        message = out[name]["error"]
        assert P02 in message and str(overlay / "MP_OVERLAY.json") in message
    assert out["imported"] is False


@pytest.mark.parametrize("stock", [False, True])
def test_p02_off_with_stock_or_no_curobo(switch_file, tmp_path, stock):
    pythonpath = None
    if stock:
        pythonpath = tmp_path / "site"
        (pythonpath / "curobo").mkdir(parents=True)
        (pythonpath / "curobo" / "__init__.py").write_text("")
    body = """
    out["found"] = importlib.util.find_spec("curobo") is not None
    attempt("on", lambda: m.on(m.CUROBO_FIX_ID))
    attempt("state", m.curobo_state)
    out["imported"] = "curobo" in sys.modules
    """
    out = run_switch(switch_file, tmp_path, body, pythonpath=pythonpath)
    if out["found"] is not stock:
        pytest.skip("a cuRobo package is installed in the test interpreter")
    package = os.path.realpath(pythonpath / "curobo") if stock else None
    assert out["on"] == {"ok": False}
    assert out["state"] == {
        "ok": {"p02": False, "package": package, "overlay": None, "applied_tree": None, "marker_sha256": None}
    }
    assert out["imported"] is False


# ---------------------------------------------------------------------------
# Real upstream checkout (opt-in)


def test_apply_and_verify_on_upstream_clone(tmp_path):
    upstream = os.environ.get("MP_ROBOTWIN_UPSTREAM")
    if not upstream:
        pytest.skip("Set MP_ROBOTWIN_UPSTREAM to a local RoboTwin clone to run")
    base = patchset.load_bundle()["manifest"]["upstream"]["base_commit"]
    if subprocess.run(["git", "-C", upstream, "cat-file", "-e", base + "^{commit}"]).returncode:
        pytest.skip("The clone does not contain the base commit")
    checkout = tmp_path / "robotwin"
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", upstream, str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "checkout", "-q", "--detach", base], check=True)
    applied = patchset.apply(checkout)
    assert applied["tree_matches_manifest"]
    trees = subprocess.check_output(
        ["git", "-C", str(checkout), "log", "--reverse", "--format=%T", f"{base}..HEAD"], text=True
    ).splitlines()
    assert len(trees) == 42
    assert [trees[i - 1] for i in (24, 25, 26, 34, 35, 40, 41, 42)] == [
        E06_TREE,
        E07_TREE,
        E08_TREE,
        X08_TREE,
        X09_TREE,
        X14_TREE,
        X15_TREE,
        PLUS_TREE,
    ]
    result = patchset.verify(checkout)
    assert result["ok"] and result["tree_matches_manifest"], result["problems"]
    checks = {f["path"]: f for f in result["files"]}
    planner = checks["envs/robot/planner.py"]
    assert planner["check"] == "AST equal with every switch off" and planner["switch_ids"] == [P01, P02]
    scoped = {
        "envs/_base_task.py": [
            "S01-pr537-settle-damping",
            "U01-up-4babee9-grasp-none",
            "U10-pr534-gripper-friction",
            # The three per-episode tests name every X ID (X03 acts in camera.py, X08 in envs/_mp_plus.py).
            *PLUS_IDS,
        ],
        "envs/camera/camera.py": ["X03-plus-camera"],
        "envs/utils/create_actor.py": [A07, "X05-plus-background"],
        "envs/dump_bin_bigbin.py": [E03, "S03-dump-bin-ball-inertia"],
        "envs/lift_pot.py": [A05],
        "envs/open_microwave.py": [E07, E08, U04],
        "envs/pick_dual_bottles.py": PLUS_PROFILES["robotphysical"][0],
        "envs/place_shoe.py": [E05, E06],
        "envs/scan_object.py": ["E01-scan-object-box-offset"],
    }
    for path, ids in scoped.items():
        assert (
            checks[path]["check"] == "AST equal with every switch off" and checks[path]["switch_ids"] == ids
        )

    # E08 (patch 0026) acts only with U04 and E07 on: with any other set of switches open_microwave.py folds
    # to what the 25-patch file folds to.
    def folded(rev, enabled, path="envs/open_microwave.py"):
        text = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{rev}:{path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        tree, _, errors = patchset.fold_switches(ast.parse(text), enabled)
        assert not errors
        return ast.dump(tree)

    for enabled in (set(), {U04}, {U04, E07}, {E07}, {E08}, {E07, E08}, {U04, E08}):
        assert folded("HEAD", enabled) == folded(E07_TREE, enabled - {E08})
    assert folded("HEAD", {U04, E07, E08}) != folded(E07_TREE, {U04, E07})

    # Old robot profiles must still execute the 41-patch setup code, including the original X04+X12.
    x04, x12, x16 = PLUS_PROFILES["robotphysical"][0]
    for path in ("envs/_base_task.py", "envs/pick_dual_bottles.py"):
        for enabled in (set(), {x04}, {x12}, {x04, x12}, {x04, x16}, {x12, x16}):
            assert folded("HEAD", enabled, path) == folded(X15_TREE, enabled - {x16}, path)
        assert folded("HEAD", {x04, x12, x16}, path) != folded(X15_TREE, {x04, x12}, path)

    commits = {
        f["upstream_reference"]["commit"] for f in patchset.load_bundle()["fixes"]["fixes"] if "fidelity" in f
    }
    if all(subprocess.run(["git", "-C", upstream, "cat-file", "-e", c]).returncode == 0 for c in commits):
        faithful = patchset.fidelity(checkout)
        assert faithful["ok"], faithful["problems"]
    target = checkout / "envs/utils/create_actor.py"
    text = target.read_text()
    target.write_text(text.replace("        model_data = None\n", "        model_data = {}\n", 1))
    result = patchset.verify(checkout)
    assert not result["ok"] and "create_actor.py" in result["problems"][0]
    env = {**os.environ, "PYTHONPATH": str(Path(patchset.__file__).parents[1])}
    cli = [sys.executable, "-m", "robotwin_pro", "patch-verify", "--source", str(checkout)]
    assert subprocess.run(cli, env=env, capture_output=True).returncode == 1
    target.write_text(text)
    assert subprocess.run(cli, env=env, capture_output=True).returncode == 0
