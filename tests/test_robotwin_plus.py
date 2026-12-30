"""RoboTwin patch set, X layer: envs/_mp_plus.py and the X call sites, without SAPIEN.

envs/_mp_plus.py and the Plus instruction files are new files, rebuilt here from the bundled patches alone.
The statements the X patches add to upstream files are taken from the patches as they are in the bundle and
run against small fakes of the SAPIEN objects they touch. This checks the Python of the ported blocks, the
randomness design (derived streams, global np.random state kept) and the record; it does not check SAPIEN
behaviour. Needs numpy; the noise tests also need cv2 (OpenCV) and are skipped without it.
"""

import hashlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robotwin_pro import patchset

np = pytest.importorskip("numpy")

PLUS_FILE = "envs/_mp_plus.py"
PLUS_DIR = "description/task_instruction_plus"
TEMPLATED_DIR = "description/task_instruction_plus_templated"
POOL_VERSION = "selfbuilt-610d43f-raw"
X = [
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
X01, X02, X03, X04, X05, X06, X07, X08, X09, X10, X11, X12, X13, X14, X15, X16 = X
# Our own X fixes (no upstream commit); X10, X12, X13 and X14's pool come from the self-built Plus.
OWN = {X09, X10, X11, X12, X13, X14, X15, X16}
PLUS_COMMIT = "8f077616e5c3c1cb29b88db2323212d51243438a"
FORK_COMMIT = "e05a854c7850fcc787c2e1a5ab70f2730f1e4a3c"


def bundle_patches():
    return patchset.load_bundle()["manifest"]["patches"]


def patch_of(fix_id):
    return patchset.BUNDLE / next(p["file"] for p in bundle_patches() if p["fix_ids"] == [fix_id])


@pytest.fixture(scope="module")
def plus_tree(tmp_path_factory):
    work = tmp_path_factory.mktemp("plus_tree")
    for p in bundle_patches():
        files = patchset._patched_files((patchset.BUNDLE / p["file"]).read_text())
        dirs = (PLUS_DIR + "/", TEMPLATED_DIR + "/")
        if not any(f == PLUS_FILE or f.startswith(dirs) for f in files):
            continue
        subprocess.run(
            [
                "git",
                "apply",
                f"--include={PLUS_FILE}",
                f"--include={PLUS_DIR}/*",
                f"--include={TEMPLATED_DIR}/*",
                str(patchset.BUNDLE / p["file"]),
            ],
            cwd=work,
            check=True,
        )
    return work


@pytest.fixture
def plus(plus_tree, monkeypatch):
    """A fresh envs/_mp_plus.py module (no episode yet), without MP_PLUS_RECORD."""
    monkeypatch.delenv("MP_PLUS_RECORD", raising=False)
    spec = importlib.util.spec_from_file_location("mp_plus_under_test", plus_tree / PLUS_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def global_state():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return name, keys.copy(), pos, has_gauss, cached


def same_state(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def switches(*on):
    return {i: i in on for i in X}


# ---------------------------------------------------------------------------
# Registry and sources


def test_x_patches_and_registry(plus_tree):
    patches = bundle_patches()
    assert [p["fix_ids"] for p in patches[26:]] == [[i] for i in X]
    fixes = {f["id"]: f for f in patchset.load_bundle()["fixes"]["fixes"]}
    for i in X:
        f = fixes[i]
        assert f["layer"] == "Plus perturbation" and f["id"][0] == "X"
        assert f["in_corrected_profile"] is False
        expected_test = "physical" if i == X16 else "plus"
        assert f["verified"] == f"tests/test_robotwin_{expected_test}.py"
        assert "fidelity" not in f and f["fidelity_not_checked"]
        assert "commit" not in f["upstream_reference"]
        text = patch_of(i).read_text()
        if i in OWN:
            # Our own fixes of the ports: no upstream commit; they name the Plus lines they correct (X14: the
            # self-built Plus it is based on).
            assert "repository_commit" not in f["upstream_reference"]
            assert f["upstream_reference"]["fixed_upstream"] is False
            assert f["upstream_reference"]["based_on"].endswith("@" + PLUS_COMMIT)
            assert "Upstream:" not in text
            if i == X14:
                assert "Based-on: MrZoyo/FastWAM feature/robotwin-plus@610d43f" in text
            else:
                assert "Corrects: Robot-Robustness/RoboTwin2.0-Plus@8f07761" in text
            if i in (X10, X12, X13, X14):
                assert "610d43f" in f["upstream_reference"]["taken_from"]
            continue
        commit = FORK_COMMIT if i == X08 else PLUS_COMMIT
        assert f["upstream_reference"]["repository_commit"] == commit
        assert (
            f"Upstream: {'MrZoyo' if i == X08 else 'Robot-Robustness'}/RoboTwin2.0-Plus@{commit[:7]}" in text
        )
    new = patchset.load_bundle()["manifest"]["new_files"]
    assert PLUS_FILE in new
    plus_files = sorted(p for p in new if p.startswith(PLUS_DIR + "/"))
    assert len(plus_files) == 50
    # The instruction files are only added by X07, the templated pool only by X14.
    assert set(plus_files) <= set(patchset._patched_files(patch_of(X07).read_text()))
    templated = sorted(p for p in new if p.startswith(TEMPLATED_DIR + "/"))
    assert len(templated) == 51 and set(templated) <= set(patchset._patched_files(patch_of(X14).read_text()))


def test_plus_ids_in_switch_module(plus_tree, tmp_path, monkeypatch):
    monkeypatch.delenv("MP_ROBOTWIN_FIX_PROFILE", raising=False)
    # PLUS_IDS of envs/_mp_fixes.py rebuilt from the patches (it only touches new code).
    work = tmp_path / "switch"
    work.mkdir()
    for p in bundle_patches():
        subprocess.run(
            ["git", "apply", f"--include={patchset.SWITCH_FILE}", str(patchset.BUNDLE / p["file"])],
            cwd=work,
            check=True,
        )
    spec = importlib.util.spec_from_file_location("mp_fixes_plus_ids", work / patchset.SWITCH_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert list(m.PLUS_IDS) == X and all(i in m.KNOWN for i in X)
    assert m.plus_switches() == switches()


def test_episode_gates_name_the_x_ids_so_far():
    # _init_task_env_ (start and end) and close_env call envs/_mp_plus.py under _mp_fixes.on_any() with the
    # X IDs as literals (patch-fidelity folds envs/_base_task.py with U01 on); every X patch adds its own ID.
    for n, fix_id in enumerate(X, 1):
        diff = patch_of(fix_id).read_text().split("diff --git a/envs/_base_task.py", 1)[1]
        diff = diff.split("\ndiff --git", 1)[0]
        gates = []
        for hunk in diff.split("\n@@ ")[1:]:
            lines = [(ln[:1] == "+", ln[1:]) for ln in hunk.splitlines()[1:] if ln[:1] in (" ", "+")]
            starts = [i for i, (_, line) in enumerate(lines) if "_mp_fixes.on_any(" in line]
            # A gate whose first line lies before the hunk's context (only its last line changed) starts at
            # the hunk's first line; then only the tail of its IDs is visible.
            first = 0 if lines and lines[0][1].startswith(" " * 28 + '"X') else None
            for i in ([first] if first is not None else []) + starts:
                j = i
                while not lines[j][1].rstrip().endswith("):"):
                    j += 1
                if any(changed for changed, _ in lines[i : j + 1]):
                    ids = re.findall(r'"([^"]+)"', " ".join(text for _, text in lines[i : j + 1]))
                    gates.append((i in starts, ids))
        assert len(gates) == 3, fix_id
        for whole, ids in gates:
            assert (ids == X[:n]) if whole else (ids == X[n - len(ids) : n] and len(ids) >= 2), fix_id


def test_plus_source_and_params(plus):
    assert plus.PLUS_SOURCE["commit"] == PLUS_COMMIT
    assert plus.PLUS_SOURCE["repository"].endswith("Robot-Robustness/RoboTwin2.0-Plus")
    assert plus.SEED_RULE == "mp-plus:v1:{switch_id}:{stream}:{task}:{seed}"
    assert sorted(plus.PARAMS) == X
    p = plus.PARAMS
    # Values of the Plus task configs (demo_vision_noise, demo_camera, demo_robot_state, demo_background_plus,
    # demo_objects_plus, demo_language_plus) at 8f07761 and of the fork commit for X08.
    assert p[X01]["probability"] == 1.0 and p[X01]["types"] == ("motion", "gaussian", "zoom", "fog", "glass")
    assert p[X01]["severity_randint"] == (2, 3) and p[X08]["severity_randint"] == (2, 4)
    assert (
        p[X02]["l1_color_uniform"] == (0.0, 3.5)
        and p[X02]["l3_probability"] == p[X02]["l4_probability"] == 0.5
    )
    assert p[X03]["c1"] == {"enabled": True, "prob": 1.0, "min_scale": 0.85, "max_scale": 1.0}
    assert p[X03]["c3"] == {"enabled": True, "prob": 1.0, "max_angle_deg": 5, "min_angle_deg": 0}
    assert "c2" not in p[X03]
    assert (p[X04]["joint_std"], p[X04]["max_clip_rad"], p[X04]["gripper_extreme_prob"]) == (0.1, 0.225, 0.25)
    assert p[X04]["apply_to_both_arms"] is True
    assert p[X05]["clean_background_rate"] == 0.02 and p[X05]["tint_range"] == (0.4, 1.8)
    assert p[X05]["metallic_range"] == (0.0, 0.8) and p[X05]["roughness_range"] == (0.05, 0.95)
    assert all(p[X05][k] is True for k in ("color_tint", "surface_material", "floor_texture"))
    assert p[X06]["clean_background_rate"] == 0.02
    assert (p[X06]["distractor_min"], p[X06]["distractor_max"]) == (3, 15)
    assert (p[X06]["target_position_std"], p[X06]["target_rotation_max_deg"]) == (0.02, 15)
    assert p[X07]["pools"] == ("r1_distraction", "r2_commonsense", "r3_reasoning")
    assert p[X07]["directory"] == PLUS_DIR
    assert p[X08]["requires"] == X01 and p[X09]["requires"] == X06
    assert p[X10]["requires"] == p[X11]["requires"] == X02
    assert p[X12]["requires"] == X04 and p[X13]["requires"] == p[X15]["requires"] == X05
    assert p[X14]["replaces"] == X07
    assert p[X14]["directory"] == TEMPLATED_DIR and p[X14]["pool_file"] == "_pool.json"
    assert p[X16]["requires"] == (X04, X12)
    assert p[X16]["arm_tolerance_rad"] == 0.01 and p[X16]["finger_tolerance_m"] == 0.001


# ---------------------------------------------------------------------------
# Randomness design


def test_seed_derivation_is_the_documented_hash(plus):
    for args in [(X01, "frames", "beat_block_hammer", 0), (X06, "layout", "place_shoe", 100123)]:
        text = "mp-plus:v1:{}:{}:{}:{}".format(*args)
        expected = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        assert plus.derive_seed(*args) == expected < 2**32
    values = {
        plus.derive_seed(s, stream, task, seed)
        for s in (X01, X02)
        for stream in ("a", "b")
        for task in ("t1", "t2")
        for seed in (0, 1)
    }
    assert len(values) == 16
    # numpy integer seeds give the same streams as Python ints.
    assert plus.derive_seed(X01, "a", "t", np.int64(7)) == plus.derive_seed(X01, "a", "t", 7)


def draws_in_episode(plus, task, seed, on=(X02,)):
    plus.begin_episode(task, seed, switches(*on))
    with plus.swapped(X02, "light"):
        return np.random.rand(5).tolist()


def test_swapped_draws_are_a_function_of_task_seed_and_switch(plus):
    a = draws_in_episode(plus, "lift_pot", 5)
    # Different global history, other episodes before, other switches on, other episode info: same draws.
    np.random.seed(1234)
    np.random.normal()
    draws_in_episode(plus, "lift_pot", 6)
    draws_in_episode(plus, "place_shoe", 5)
    assert draws_in_episode(plus, "lift_pot", 5, on=(X02, X04, X06)) == a
    plus.begin_episode("lift_pot", 5, switches(X02), ep_num=77)
    with plus.swapped(X02, "light"):
        assert np.random.rand(5).tolist() == a
    assert draws_in_episode(plus, "lift_pot", 6) != a and draws_in_episode(plus, "place_shoe", 5) != a
    with plus.swapped(X03, "light"):
        assert np.random.rand(5).tolist() != a


def test_swapped_restores_the_global_state(plus):
    plus.begin_episode("stamp_seal", 3, switches(X02))
    np.random.seed(42)
    np.random.normal()  # leaves a cached Gaussian in the legacy state
    before = global_state()
    reference = np.random.RandomState()
    reference.set_state(np.random.get_state())
    with plus.swapped(X02, "light"):
        np.random.normal(size=3)
        np.random.rand()
    assert same_state(global_state(), before)
    with pytest.raises(ZeroDivisionError):
        with plus.swapped(X02, "light"):
            np.random.rand(7)
            1 / 0
    assert same_state(global_state(), before)
    assert np.random.normal(size=4).tolist() == reference.normal(size=4).tolist()


def test_no_episode_context_raises(plus):
    with pytest.raises(RuntimeError, match="episode context"):
        plus.current()
    with pytest.raises(RuntimeError):
        with plus.swapped(X02, "light"):
            pass
    assert plus.record() == {}


def test_require_base_off(plus):
    plus.require_base_off(X02, "random_light", False)
    with pytest.raises(ValueError, match="random_light"):
        plus.require_base_off(X02, "random_light", True)


# ---------------------------------------------------------------------------
# X01 / X08: sensor noise


def test_noise_type_severity_and_zoom(plus):
    types = plus.PARAMS[X01]["types"]
    for seed in range(20):
        n = plus.noise_episode("click_bell", seed)
        assert n["type"] == types[seed % 5] and n["severity"] == 2 and n["s"] == 0.25
        assert n["motion_kernel"] == "isotropic"
        if n["type"] == "zoom":
            assert 1.0 <= n["zoom_factor"] <= 1.1 + 0.25 * (1.56 - 1.11)
        else:
            assert n["zoom_factor"] is None
    fixed = [plus.noise_episode("click_bell", seed, True) for seed in range(200)]
    assert {n["severity"] for n in fixed} == {2, 3}
    assert all(n["s"] == (n["severity"] - 1) / 4 and n["motion_kernel"] == "directional" for n in fixed)
    assert 60 < sum(n["severity"] == 3 for n in fixed) < 140
    assert [n["type"] for n in fixed] == [types[s % 5] for s in range(200)]
    assert plus.noise_episode("click_bell", 7, True) == plus.noise_episode("click_bell", 7, True)


def test_missing_cv2_is_a_clear_error(plus, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(RuntimeError, match="OpenCV"):
        plus.begin_episode("click_bell", 0, switches(X01))
    plus.begin_episode("click_bell", 0, switches(X02))  # the other switches do not need cv2


def second_moments(kernel):
    k = np.asarray(kernel, dtype=np.float64)
    k = k / k.sum()
    n = k.shape[0]
    c = (n - 1) / 2
    y, x = np.mgrid[0:n, 0:n] - c
    return np.array([[(k * x * x).sum(), (k * x * y).sum()], [(k * x * y).sum(), (k * y * y).sum()]])


def test_motion_kernels(plus):
    pytest.importorskip("cv2")
    for severity in (2, 3):
        s = (severity - 1) / 4
        r, sigma = int(3 + s * 12), 1.0 + s * 7.0
        iso = [plus.motion_kernel(r, sigma, angle) for angle in (0.0, 17.0, -30.0)]
        for k in iso:
            assert k.shape == (2 * r + 1, 2 * r + 1) and abs(float(k.sum()) - 1) < 1e-5
            eig = np.linalg.eigvalsh(second_moments(k))
            assert eig.max() / eig.min() < 1.1  # isotropic: the rotation has (almost) no effect
        assert np.allclose(iso[0], iso[1], atol=2e-3)
        flat = plus.motion_kernel(r, sigma, 0.0, directional=True)
        m = second_moments(flat)
        assert abs(float(flat.sum()) - 1) < 1e-5 and m[0, 0] > 20 * m[1, 1]  # along x only at angle 0
        turned = second_moments(plus.motion_kernel(r, sigma, 90.0, directional=True))
        assert turned[1, 1] > 20 * turned[0, 0]
        eig, vec = np.linalg.eigh(second_moments(plus.motion_kernel(r, sigma, 30.0, directional=True)))
        main = vec[:, np.argmax(eig)]
        assert (
            abs(abs(math.degrees(math.atan2(main[1], main[0]))) - 30) < 3
            or abs(abs(math.degrees(math.atan2(main[1], main[0]))) - 150) < 3
        )


def image(h=24, w=32):
    return (np.random.RandomState(0).rand(h, w, 3) * 255).astype(np.uint8)


@pytest.mark.parametrize(
    "noise_type, draws", [("motion", 1), ("gaussian", 0), ("zoom", 0), ("fog", 0), ("glass", 4)]
)
def test_corrupt_image(plus, noise_type, draws):
    pytest.importorskip("cv2")
    img = image()
    rng = np.random.RandomState(9)
    out = plus.corrupt_image(img.copy(), noise_type, 0.25, rng)
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
    # Per-frame draws come from rng only: motion one angle, glass two maps per iteration (2 at s 0.25).
    check = np.random.RandomState(9)
    for _ in range(draws):
        check.uniform(-1, 1, (24, 32)) if noise_type == "glass" else check.uniform(-30, 30)
    assert rng.rand() == check.rand()
    assert np.array_equal(plus.corrupt_image(img.copy(), noise_type, 0.25, np.random.RandomState(9)), out)
    with pytest.raises(ValueError):
        plus.corrupt_image(img.copy(), "rain", 0.25, rng)


def rgb_frame():
    return {"head_camera": {"rgb": image()}, "left_camera": {"rgb": image()[::-1].copy()}}


def test_corrupt_rgb_counts_and_streams(plus):
    pytest.importorskip("cv2")
    np.random.seed(3)
    before = global_state()
    frames = []
    for _ in range(2):
        plus.begin_episode("place_fan", 10, switches(X01))  # seed 10: motion
        run = []
        for _ in range(3):
            rgb = rgb_frame()
            plus.corrupt_rgb(rgb)
            run.append(rgb["head_camera"]["rgb"])
        frames.append(run)
        rec = plus.record()[X01]
        assert (rec["frames"], rec["frames_corrupted"], rec["images_corrupted"]) == (3, 3, 6)
        assert rec["cameras"] == ["head_camera", "left_camera"] and rec["type"] == "motion"
    assert all(np.array_equal(a, b) for a, b in zip(*frames))
    assert not np.array_equal(frames[0][0], frames[0][1])  # a new angle per frame
    assert same_state(global_state(), before)


def test_x08_changes_only_severity_and_kernel(plus):
    pytest.importorskip("cv2")
    plus.begin_episode("place_fan", 10, switches(X08))
    assert plus.record()[X08] == {"active": False} and X01 not in plus.record()
    seeds = [s for s in range(5, 200, 5) if plus.noise_episode("place_fan", s, True)["severity"] == 2]
    plus.begin_episode("place_fan", seeds[0], switches(X01, X08))
    rec = plus.record()
    assert rec[X08] == {"active": True} and rec[X01]["motion_kernel"] == "directional"
    rgb_fix = rgb_frame()
    plus.corrupt_rgb(rgb_fix)
    plus.begin_episode("place_fan", seeds[0], switches(X01))
    rgb_plain = rgb_frame()
    plus.corrupt_rgb(rgb_plain)
    assert not np.array_equal(rgb_fix["head_camera"]["rgb"], rgb_plain["head_camera"]["rgb"])
    # Non-motion types are the same with X08 when the severity is the same.
    seed = next(s for s in range(1, 400, 5) if plus.noise_episode("place_fan", s, True)["severity"] == 2)
    out = []
    for on in ((X01,), (X01, X08)):
        plus.begin_episode("place_fan", seed, switches(*on))  # seed % 5 == 1: gaussian
        rgb = rgb_frame()
        plus.corrupt_rgb(rgb)
        out.append(rgb["head_camera"]["rgb"])
    assert np.array_equal(*out)


# ---------------------------------------------------------------------------
# Record


def test_record_lines_and_stdout(plus, tmp_path, monkeypatch, capsys):
    path = tmp_path / "plus.jsonl"
    monkeypatch.setenv("MP_PLUS_RECORD", str(path))
    profile = {"profile_path": "/p.json", "profile_sha256": "ab", "profile_name": "plus", "enabled": [X02]}
    plus.begin_episode("lift_pot", 4, switches(X02, X08), profile=profile, ep_num=2, eval_mode=True)
    plus.note(X02, l4_shadows=True, lights={"point": []})
    np.random.seed(0)
    plus.setup_done([("table", np.zeros(3, np.float32), np.array([1.0, 0, 0, 0]))])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("MP_PLUS ")
    summary = json.loads(out[0][len("MP_PLUS ") :])
    assert summary == {
        "task": "lift_pot",
        "seed": 4,
        "on": ["X02", "X08"],
        "X02": {"l4_shadows": True},
        "X08": {"active": False},
    }
    plus.finish("close_env")
    plus.finish("close_env")  # once only
    plus.begin_episode("lift_pot", 5, switches(X02))  # unstable seed: no setup line
    plus.begin_episode("lift_pot", 6, switches(X02))  # ends the previous one
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["event"], r["seed"], r.get("reason")) for r in lines] == [
        ("setup", 4, None),
        ("final", 4, "close_env"),
        ("final", 5, "next_episode"),
    ]
    first = lines[0]
    assert first["setup_complete"] is True and lines[2]["setup_complete"] is False
    assert first["profile"] == {"profile_path": "/p.json", "profile_sha256": "ab", "profile_name": "plus"}
    assert first["ep_num"] == 2 and first["eval_mode"] is True and first["switches_on"] == [X02, X08]
    assert first["scene_actors_after_setup"] == [["table", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]
    assert first["plus_source"].endswith("@" + PLUS_COMMIT) and first["seed_rule"] == plus.SEED_RULE
    assert re.fullmatch("[0-9a-f]{16}", first["global_np_random_after_setup"])
    # The fingerprint is that of the global np.random state at the end of the setup.
    plus.begin_episode("lift_pot", 4, switches(X08))
    np.random.seed(0)
    plus.setup_done()
    assert plus.record()["global_np_random_after_setup"] == first["global_np_random_after_setup"]
    rec = plus.record()
    rec["seed"] = -1
    assert plus.record()["seed"] == 4  # a copy
    monkeypatch.setenv("MP_PLUS_RECORD", "relative.jsonl")
    with pytest.raises(ValueError, match="absolute"):
        plus.finish("close_env")


# ---------------------------------------------------------------------------
# X07: instruction pools


def test_plus_instruction_pools(plus, plus_tree):
    names = sorted(p.stem for p in (plus_tree / PLUS_DIR).glob("*.json"))
    assert len(names) == 50
    for task in names:
        pool = plus.plus_pool(task)
        assert len(pool) == (51 if task == "stack_blocks_three" else 50)
        assert [k for k, _, _ in pool] == sorted((k for k, _, _ in pool), key=plus.PARAMS[X07]["pools"].index)
    plus.begin_episode("beat_block_hammer", 100003, switches(X07))
    chosen = plus.plus_instruction("Pick up the hammer.")
    rec = plus.record()[X07]
    pool = plus.plus_pool("beat_block_hammer")
    assert (rec["pool"], rec["pool_index"], rec["instruction"]) in pool and rec["instruction"] == chosen
    assert (
        rec["original"] == "Pick up the hammer." and rec["pool_size"] == 50 and rec["mode"] == "language_plus"
    )
    assert rec["file"] == f"{PLUS_DIR}/beat_block_hammer.json"
    plus.begin_episode("beat_block_hammer", 100003, switches(X07, X02))
    assert plus.plus_instruction("other") == chosen
    picks = set()
    for seed in range(300):
        plus.begin_episode("beat_block_hammer", seed, switches(X07))
        plus.plus_instruction(None)
        picks.add(plus.record()[X07]["pool"])
    assert picks == set(plus.PARAMS[X07]["pools"])


def test_plus_instruction_missing_or_empty_raises(plus, plus_tree):
    plus.begin_episode("no_such_task", 1, switches(X07))
    with pytest.raises(FileNotFoundError):
        plus.plus_instruction("x")
    empty = plus_tree / PLUS_DIR / "mp_empty_task.json"
    empty.write_text(json.dumps({"r1_distraction": [], "r2_commonsense": [], "r3_reasoning": []}))
    bad = plus_tree / PLUS_DIR / "mp_bad_task.json"
    bad.write_text(json.dumps({"r1_distraction": ["ok", ""]}))
    try:
        with pytest.raises(ValueError, match="empty"):
            plus.plus_pool("mp_empty_task")
        with pytest.raises(ValueError, match="non-empty strings"):
            plus.plus_pool("mp_bad_task")
    finally:
        empty.unlink()
        bad.unlink()


# ---------------------------------------------------------------------------
# The statements the X patches add to upstream files, run against fakes


def added_block_sources(fix_id, path):
    """Every `if _mp_fixes.on...` block that the patch of fix_id adds to `path`, naming fix_id or PLUS_IDS.

    Taken from the new-file side of the patch hunks (context and added lines), as they are in the bundle; only
    blocks the patch adds as a whole count. An `else:` branch at the block's indentation is not part of it.
    """
    diff = (
        patch_of(fix_id).read_text().split(f"diff --git a/{path} b/{path}", 1)[1].split("\ndiff --git ", 1)[0]
    )
    blocks = []
    for hunk in diff.split("\n@@ ")[1:]:
        new = [ln[1:] for ln in hunk.splitlines()[1:] if ln[:1] in (" ", "+")]
        added = [ln[:1] == "+" for ln in hunk.splitlines()[1:] if ln[:1] in (" ", "+")]
        i = 0
        while i < len(new):
            line = new[i]
            gate = "_mp_fixes.on_any(" in line and f'"{fix_id}"' in line
            names = f'_mp_fixes.on("{fix_id}")' in line or gate
            if added[i] and line.lstrip().startswith(("if _mp_fixes.on", "if (_mp_fixes.on")) and names:
                indent = len(line) - len(line.lstrip())
                j = i + 1
                while j < len(new) and (not new[j].strip() or len(new[j]) - len(new[j].lstrip()) > indent):
                    j += 1
                if not all(added[k] for k in range(i, j) if new[k].strip()):
                    # A block of an earlier patch whose test this patch changes (a new X ID in the gate).
                    i = j
                    continue
                blocks.append("\n".join(new[i:j]))
                i = j
            else:
                i += 1
    return blocks


def compile_block(text, name):
    text = textwrap.dedent(text)
    # The relative import of the module under test is provided by the namespace instead.
    text = re.sub(r"^(\s*)from \.+ import _mp_(?:plus|robot_init)$", r"\1pass", text, flags=re.M)
    return compile(text, name, "exec")


def added_blocks(fix_id, path):
    return [
        compile_block(text, f"{path} ({fix_id} block {k})")
        for k, text in enumerate(added_block_sources(fix_id, path))
    ]


def block_with_later_patches(fix_id, path, later, trim=False, index=None):
    """The one block that fix_id's patch adds to `path`, with the hunks of the `later` patches that change it.

    Returns (compiled block, number of hunks applied); a hunk applies if its old side lies in the block. With
    trim, context lines at the ends of a hunk that lie outside the block (e.g. a following `else:`) are
    dropped until the rest fits. index picks one of several blocks.
    """
    sources = added_block_sources(fix_id, path)
    (text,) = sources if index is None else (sources[index],)
    applied = 0
    for other in later:
        diff = (
            patch_of(other)
            .read_text()
            .split(f"diff --git a/{path} b/{path}", 1)[1]
            .split("\ndiff --git ", 1)[0]
        )
        for hunk in diff.split("\n@@ ")[1:]:
            lines = [ln for ln in hunk.splitlines()[1:] if ln[:1] in (" ", "-", "+")]
            while lines:
                old = "\n".join(ln[1:] for ln in lines if ln[:1] in (" ", "-"))
                new = "\n".join(ln[1:] for ln in lines if ln[:1] in (" ", "+"))
                if text.count(old) == 1:
                    text = text.replace(old, new)
                    applied += 1
                    break
                if not trim or not (lines[0][:1] == " " or lines[-1][:1] == " "):
                    break
                lines = lines[:-1] if lines[-1][:1] == " " else lines[1:]
    return compile_block(text, f"{path} ({fix_id} block with {', '.join(later)})"), applied


class FakePose:
    def __init__(self, p=None, q=None):
        if p is not None and np.asarray(p).shape == (4, 4):
            m = np.asarray(p)
            self.matrix = m
            p, q = m[:3, 3], [1.0, 0.0, 0.0, 0.0]
        self.p = np.asarray([0.0, 0.0, 0.0] if p is None else p, dtype=np.float64)
        self.q = np.asarray([1.0, 0.0, 0.0, 0.0] if q is None else q, dtype=np.float64)


class FakeActor:
    def __init__(self, name, p=(0.0, 0.0, 0.75), q=(1.0, 0.0, 0.0, 0.0)):
        self.name = name
        self.pose = FakePose(p, q)

    def get_name(self):
        return self.name

    def get_pose(self):
        return self.pose

    def set_pose(self, pose):
        self.pose = pose


class FakeScene:
    def __init__(self, actors=()):
        self.actors = list(actors)
        self.directional, self.point = [], []

    def get_all_actors(self):
        return list(self.actors)

    def add_directional_light(self, direction, color, shadow=False):
        self.directional.append((list(direction), list(color), shadow))
        return ("directional", len(self.directional))

    def add_point_light(self, position, color, shadow=False):
        self.point.append((list(position), list(color), shadow))
        return ("point", len(self.point))


def qmult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def euler2quat(ai, aj, ak):
    assert ai == 0 and aj == 0  # the X blocks only turn about z
    return np.array([math.cos(ak / 2), 0.0, 0.0, math.sin(ak / 2)])


def axangle2mat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


FAKE_T3D = SimpleNamespace(
    euler=SimpleNamespace(euler2quat=euler2quat),
    quaternions=SimpleNamespace(qmult=qmult),
    axangles=SimpleNamespace(axangle2mat=axangle2mat),
)


def fake_fixes(*on):
    return SimpleNamespace(
        on=lambda i: i in on,
        on_any=lambda *ids: any(i in on for i in ids),
        PLUS_IDS=tuple(X),
        plus_switches=lambda: switches(*on),
        record=lambda: {
            "profile_path": "/x.json",
            "profile_sha256": "00",
            "profile_name": "x",
            "enabled": list(on),
        },
    )


def run(block, plus, on, **names):
    namespace = {
        "_mp_fixes": fake_fixes(*on),
        "_mp_plus": plus,
        "np": np,
        "t3d": FAKE_T3D,
        "sapien": SimpleNamespace(Pose=FakePose),
        **names,
    }
    exec(block, namespace)
    return namespace


def test_episode_blocks_of_x01(plus, capsys):
    pytest.importorskip("cv2")
    begin, done = added_blocks(X01, "envs/_base_task.py")[:2]
    obs = added_blocks(X01, "envs/_base_task.py")[2]
    close = added_blocks(X01, "envs/_base_task.py")[3]
    assert len(added_blocks(X01, "envs/_base_task.py")) == 4
    task = SimpleNamespace(
        task_name="click_bell", ep_num=9, eval_mode=True, scene=FakeScene([FakeActor("bell")])
    )
    # Off: nothing runs.
    run(begin, plus, (), self=task, kwags={"seed": 12})
    assert plus._episode is None
    run(begin, plus, (X01,), self=task, kwags={"seed": 12})
    assert plus.current().seed == 12 and plus.current().task == "click_bell"
    assert plus.record()["switches_on"] == [X01] and plus.record()["ep_num"] == 9
    rgb = rgb_frame()
    run(obs, plus, (X01,), rgb=rgb)
    assert plus.record()[X01]["frames"] == 1
    run(done, plus, (X01,), self=task)
    assert plus.record()["setup_complete"] and plus.record()["scene_actors_after_setup"][0][0] == "bell"
    assert capsys.readouterr().out.startswith("MP_PLUS ")
    run(close, plus, (X01,))
    assert plus.current().finished


def test_x02_light_block(plus):
    (block,) = added_blocks(X02, "envs/_base_task.py")
    results = []
    for seed in range(200):
        plus.begin_episode("lift_pot", seed, switches(X02))
        np.random.seed(seed)
        before = global_state()
        task = SimpleNamespace(random_light=False, scene=FakeScene([FakeActor("ground")]))
        run(block, plus, (X02,), self=task, kwargs={})
        assert same_state(global_state(), before)
        rec = plus.record()[X02]
        scene = task.scene
        assert len(scene.directional) == 1 and len(scene.point) == 2
        assert task.direction_light_lst == [("directional", 1)] and len(task.point_light_lst) == 2
        shadows = {light[2] for light in scene.directional + scene.point}
        assert shadows == {rec["l4_shadows"]} and rec["l2_direction"] == rec["l4_shadows"]
        assert all(0 <= c <= 3.5 for light in scene.directional + scene.point for c in light[1])
        direction = scene.directional[0][0]
        if rec["l2_direction"]:
            theta = math.degrees(math.acos(direction[2]))
            assert 8 <= theta <= 82 and direction[2] > 0  # upwards, as in Plus
        else:
            assert direction == [0, 0.5, -1]
        if rec["l3_specular"]:
            assert rec["l3"]["actors"] == ["ground"] and rec["l3_materials_touched"] == 0
        else:
            assert rec["l3"] is None
        results.append((rec["l3_specular"], rec["l4_shadows"]))
    assert 60 < sum(a for a, _ in results) < 140 and 60 < sum(b for _, b in results) < 140
    with pytest.raises(ValueError, match="random_light"):
        run(block, plus, (X02,), self=SimpleNamespace(random_light=True, scene=FakeScene()), kwargs={})


def head_camera():
    forward = np.array([0.0, 0.6, -0.8])
    left = np.array([-1.0, 0.0, 0.0])
    return {
        "cam_pos": np.array([-0.032, -0.45, 1.35]),
        "cam_forward": forward,
        "cam_left": left,
        "up": np.cross(forward, left),
    }


def test_x03_camera_block(plus):
    (block,) = added_blocks(X03, "envs/camera/camera.py")
    for seed in range(50):
        plus.begin_episode("stack_blocks_two", seed, switches(X03))
        np.random.seed(seed)
        before = global_state()
        cam = head_camera()
        ns = run(
            block,
            plus,
            (X03,),
            self=SimpleNamespace(table_z_bias=0.0),
            camera_info={"name": "head_camera"},
            **{k: v.copy() for k, v in cam.items()},
        )
        assert same_state(global_state(), before)
        rec = plus.record()[X03]
        center = np.array([0.0, 0.0, 0.37])
        assert rec["c1"] and rec["c3"] and not rec["c2"]
        assert 0.85 <= rec["distance_scale"] <= 1.0
        ratio = np.linalg.norm(ns["cam_pos"] - center) / np.linalg.norm(cam["cam_pos"] - center)
        assert abs(ratio - rec["distance_scale"]) < 1e-6
        assert all(0 <= abs(rec[k]) <= 5 for k in ("yaw_deg", "pitch_deg", "roll_deg"))
        rot = np.stack([ns["cam_forward"], ns["cam_left"], ns["up"]], axis=1)
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        old = np.stack([cam["cam_forward"], cam["cam_left"], cam["up"]], axis=1)
        turn = math.degrees(math.acos(np.clip((np.trace(rot @ old.T) - 1) / 2, -1, 1)))
        assert turn <= 15
        assert np.allclose(rec["after"]["position"], ns["cam_pos"]) and np.allclose(
            rec["before"]["rotation"], old
        )
    # Other cameras and the switch off: untouched.
    for on, name in (((X03,), "front_camera"), ((), "head_camera")):
        plus.begin_episode("stack_blocks_two", 1, switches(X03))
        cam = head_camera()
        ns = run(
            block,
            plus,
            on,
            self=SimpleNamespace(table_z_bias=0.0),
            camera_info={"name": name},
            **{k: v.copy() for k, v in cam.items()},
        )
        assert all(np.array_equal(ns[k], cam[k]) for k in cam) and X03 not in plus.record()


class FakeRobot:
    def __init__(self):
        self.home = [0.0, 0.1, -0.2, 0.3, 0.0, 0.5]
        self.arms = {"left": list(self.home), "right": list(self.home)}
        self.grippers = {"left": 1.0, "right": 1.0}
        self.calls = []

    def get_left_arm_jointState(self):
        return list(self.arms["left"]) + [self.grippers["left"]]

    def get_right_arm_jointState(self):
        return list(self.arms["right"]) + [self.grippers["right"]]

    get_left_arm_real_jointState = get_left_arm_jointState
    get_right_arm_real_jointState = get_right_arm_jointState

    def get_left_gripper_val(self):
        return self.grippers["left"]

    def get_right_gripper_val(self):
        return self.grippers["right"]

    def set_arm_joints(self, target_position, target_velocity, arm_tag):
        assert target_velocity == [0.0] * 6
        self.calls.append(("arm", arm_tag))
        self.arms[arm_tag] = list(target_position)

    def set_gripper(self, value, arm_tag):
        self.calls.append(("gripper", arm_tag, value))
        self.grippers[arm_tag] = value


def test_x04_robot_blocks(plus):
    noise, after = added_blocks(X04, "envs/_base_task.py")
    extremes = 0
    for seed in range(200):
        plus.begin_episode("handover_block", seed, switches(X04))
        np.random.seed(seed)
        before = global_state()
        robot = FakeRobot()
        run(noise, plus, (X04,), self=SimpleNamespace(robot=robot))
        assert same_state(global_state(), before)
        rec = plus.record()[X04]
        for arm in ("left", "right"):
            d = np.array(robot.arms[arm]) - np.array(robot.home)
            assert np.all(np.abs(d) <= 0.225 + 1e-12) and np.any(d != 0)
            assert rec[f"{arm}_noisy"] == robot.arms[arm] and rec[f"{arm}_home"] == robot.home
        if rec["gripper_extreme"]:
            extremes += 1
            assert {robot.grippers["left"], robot.grippers["right"]} <= {0.05, 0.95}
            assert [c[0] for c in robot.calls] == ["arm", "arm", "gripper", "gripper"]
        else:
            assert rec["left_gripper_set"] is None and [c[0] for c in robot.calls] == ["arm", "arm"]
        run(after, plus, (X04,), self=SimpleNamespace(robot=robot))
        assert plus.record()[X04]["after_open_gripper"]["left_arm_real"] == robot.arms["left"]
    assert 25 < extremes < 80
    # Same task and seed: the same robot state, whatever ran before.
    plus.begin_episode("handover_block", 3, switches(X04, X06))
    robot = FakeRobot()
    run(noise, plus, (X04,), self=SimpleNamespace(robot=robot))
    plus.begin_episode("handover_block", 3, switches(X04))
    again = FakeRobot()
    run(noise, plus, (X04,), self=SimpleNamespace(robot=again))
    assert robot.arms == again.arms and robot.grippers == again.grippers


def test_x05_background_block(plus, tmp_path, monkeypatch):
    (block,) = added_blocks(X05, "envs/_base_task.py")
    for kind in ("seen", "unseen"):
        directory = tmp_path / "assets" / "background_texture" / kind
        directory.mkdir(parents=True)
        for k in range(7):
            (directory / f"{k}.png").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    made = []

    def create_box(scene, pose, half_size, color=None, name="", texture_id=None, is_static=False):
        made.append(("box", name, color, texture_id, list(half_size), pose.p.tolist()))
        return SimpleNamespace(name=name)

    def create_table(scene, pose, length, width, height, thickness, is_static, texture_id, surface_params):
        made.append(("table", texture_id, surface_params))
        return SimpleNamespace(name="table")

    textured = 0
    for seed in range(100):
        made.clear()
        plus.begin_episode("place_burger_fries", seed, switches(X05))
        np.random.seed(seed)
        before = global_state()
        task = SimpleNamespace(random_background=False, eval_mode=True, scene=FakeScene())
        run(
            block,
            plus,
            (X05,),
            self=task,
            table_xy_bias=[0, 0],
            table_height=0.74,
            os=os,
            create_box=create_box,
            create_table=create_table,
        )
        assert same_state(global_state(), before)
        rec = plus.record()[X05]
        wall, table, floor = made
        assert wall[:2] == ("box", "wall") and floor[:2] == ("box", "ground") and table[0] == "table"
        assert all(0.4 <= c <= 1.8 for c in wall[2]) and all(0.3 <= c <= 1.0 for c in floor[2])
        assert floor[3] is None and floor[4] == [3, 3, 0.01] and floor[5] == [0, 0, -0.01]
        surface = table[2]
        assert 0 <= surface["metallic"] <= 0.8 and 0.05 <= surface["roughness"] <= 0.95
        assert all(0.4 <= c <= 1.8 for c in surface["color_tint"])
        for texture in (wall[3], table[1]):
            assert texture is None or re.fullmatch(r"unseen/[0-6]", texture)
        textured += wall[3] is not None
        assert rec["wall_texture"] == task.wall_texture == wall[3] and rec["wall_color_visible"] is (
            wall[3] is None
        )
        assert rec["texture_type"] == "unseen" and rec["texture_file_count"] == 7
        assert task.ground.name == "ground" and task.wall.name == "wall" and task.table.name == "table"
    assert textured >= 90
    with pytest.raises(ValueError, match="random_background"):
        run(
            block,
            plus,
            (X05,),
            self=SimpleNamespace(random_background=True, eval_mode=True, scene=FakeScene()),
            table_xy_bias=[0, 0],
            table_height=0.74,
            os=os,
            create_box=create_box,
            create_table=create_table,
        )


class LayoutTask:
    """Stand-in for Base_Task in the X06 block; get_cluttered_table draws like the base method."""

    def __init__(self, actors, placeable=7):
        self.cluttered_table = False
        self.clean_background_rate = 1
        self.scene = FakeScene(actors)
        self.record_cluttered_objects = []
        self.placeable = placeable
        self.rates_seen = []

    def get_cluttered_table(self, cluttered_numbers=10):
        self.record_cluttered_objects = []
        self.rates_seen.append(self.clean_background_rate)
        if np.random.rand() < self.clean_background_rate:
            return
        for k in range(min(cluttered_numbers, self.placeable)):
            self.record_cluttered_objects.append(
                {"object_type": f"obj{np.random.randint(5)}", "object_index": k}
            )
            np.random.uniform(size=3)


def layout_actors():
    turned = (math.cos(0.3), math.sin(0.3), 0.0, 0.0)  # local z is not world z
    return [
        FakeActor("table"),
        FakeActor("wall"),
        FakeActor("ground"),
        FakeActor(""),
        FakeActor("link_1"),
        FakeActor("base_link"),
        FakeActor("020_hammer", (0.0, -0.06, 0.78)),
        FakeActor("box", (0.1, 0.0, 0.76), turned),
    ]


def test_x06_layout_block(plus):
    (block,) = added_blocks(X06, "envs/_base_task.py")
    requested, cleans = set(), 0
    for seed in range(300):
        plus.begin_episode("beat_block_hammer", seed, switches(X06))
        np.random.seed(seed)
        before = global_state()
        task = LayoutTask(layout_actors())
        originals = {a.name: (a.pose.p.copy(), a.pose.q.copy()) for a in task.scene.actors}
        run(block, plus, (X06,), self=task)
        assert same_state(global_state(), before)
        rec = plus.record()[X06]
        assert rec["perturbed_names"] == ["020_hammer", "box"] and rec["perturbed_count"] == 2
        for actor in task.scene.actors:
            p0, q0 = originals[actor.name]
            if actor.name not in rec["perturbed_names"]:
                assert np.array_equal(actor.pose.p, p0) and np.array_equal(actor.pose.q, q0)
                continue
            item = next(a for a in rec["perturbed"] if a["name"] == actor.name)
            assert np.allclose(actor.pose.p, p0 + [item["dx"], item["dy"], 0.0]) and actor.pose.p[2] == p0[2]
            assert abs(item["dtheta_deg"]) <= 15 and abs(item["dx"]) < 0.12 and abs(item["dy"]) < 0.12
            half = math.radians(item["dtheta_deg"]) / 2
            assert np.allclose(actor.pose.q, qmult(q0, [math.cos(half), 0, 0, math.sin(half)]))  # local z
        assert 3 <= rec["distractors_requested"] <= 15
        requested.add(rec["distractors_requested"])
        assert task.rates_seen == [0.02] and task.clean_background_rate == 1
        if rec["clean_table"]:
            cleans += 1
            assert rec["distractors_placed"] == 0
        else:
            assert rec["distractors_placed"] == min(rec["distractors_requested"], 7)
        assert rec["distractors"] == task.record_cluttered_objects
    assert requested == set(range(3, 16)) and cleans < 20
    # The ground box that X05 adds is skipped, so the draws are those of the scene without it.
    plus.begin_episode("beat_block_hammer", 8, switches(X06))
    run(block, plus, (X06,), self=LayoutTask([a for a in layout_actors() if a.name != "ground"]))
    without = plus.record()[X06]
    plus.begin_episode("beat_block_hammer", 8, switches(X05, X06))
    run(block, plus, (X06,), self=LayoutTask(layout_actors()))
    assert plus.record()[X06] == without
    with pytest.raises(ValueError, match="cluttered_table"):
        bad = LayoutTask(layout_actors())
        bad.cluttered_table = True
        run(block, plus, (X06,), self=bad)


def quat_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def tilt_deg(q, body_up=(0.0, 1.0, 0.0)):
    """Angle between the body's up axis (y for objects modelled y-up) and world z."""
    up = quat_matrix(q) @ np.asarray(body_up)
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def quaternion_backends():
    backends = [("fake", qmult, euler2quat)]
    try:
        import transforms3d
    except ImportError:
        pass
    else:
        backends.append(("transforms3d", transforms3d.quaternions.qmult, transforms3d.euler.euler2quat))
    return backends


@pytest.mark.parametrize("backend", quaternion_backends(), ids=lambda b: b[0])
def test_x09_composition_keeps_y_up_objects_upright(backend):
    _, mult, e2q = backend
    q = np.array([0.5, 0.5, 0.5, 0.5])  # the stamp of stamp_seal: modelled y-up, its local z is world x
    assert tilt_deg(q) == pytest.approx(0, abs=1e-9)
    dtheta = math.radians(15)
    dq = e2q(0, 0, dtheta)
    local = mult(q, dq)  # X06 alone, as RoboTwin 2.0-Plus: about the actor's local z axis
    world = mult(dq, q)  # X09: about the world z axis
    assert tilt_deg(local) == pytest.approx(15, abs=1e-9)
    assert tilt_deg(world) == pytest.approx(0, abs=1e-9)
    rz = np.array(
        [[math.cos(dtheta), -math.sin(dtheta), 0], [math.sin(dtheta), math.cos(dtheta), 0], [0, 0, 1]]
    )
    assert np.allclose(quat_matrix(world), rz @ quat_matrix(q))  # a yaw of the whole object by 15 deg
    assert np.allclose(quat_matrix(local), quat_matrix(q) @ rz)
    # For an object modelled z-up the two compositions agree.
    assert np.allclose(mult([1.0, 0, 0, 0], dq), mult(dq, [1.0, 0, 0, 0]))


def test_x09_record_entry(plus):
    plus.begin_episode("stamp_seal", 3, switches(X09))
    assert plus.record()[X09] == {"active": False} and X06 not in plus.record()
    assert plus.record()["switches_on"] == [X09]
    plus.begin_episode("stamp_seal", 3, switches(X06, X09))
    assert plus.record()[X09] == {"active": True}
    plus.begin_episode("stamp_seal", 3, switches(X06))
    assert X09 not in plus.record()


def without_rotation_fields(rec):
    rec = {k: v for k, v in rec.items() if k != "rotation_frame"}
    rec["perturbed"] = [{k: v for k, v in a.items() if k != "q_after"} for a in rec["perturbed"]]
    return rec


def test_x09_layout_block(plus):
    plus_block = added_blocks(X06, "envs/_base_task.py")[0]  # patch 0032, before X09
    block, applied = block_with_later_patches(X06, "envs/_base_task.py", [X09])
    assert applied == 3  # rotation_frame; the composition and q_after; the record
    for seed in range(60):
        runs = {}
        for key, code, on in (
            ("0032", plus_block, (X06,)),
            ("X06", block, (X06,)),
            ("X09", block, (X06, X09)),
        ):
            plus.begin_episode("stamp_seal", seed, switches(*on))
            np.random.seed(seed)
            before = global_state()
            task = LayoutTask(
                layout_actors() + [FakeActor("stamp", (0.05, 0.02, 0.76), (0.5, 0.5, 0.5, 0.5))]
            )
            originals = {a.name: np.asarray(a.pose.q).copy() for a in task.scene.actors}
            run(code, plus, on, self=task)
            assert same_state(global_state(), before)
            poses = {
                a.name: (np.asarray(a.pose.p).copy(), np.asarray(a.pose.q).copy()) for a in task.scene.actors
            }
            runs[key] = (plus.record()[X06], poses, originals)
        old, x06, x09 = runs["0032"], runs["X06"], runs["X09"]
        # With X09 off the 35-patch block is the 0032 block, plus the two record fields.
        assert x06[0]["rotation_frame"] == "local_z" and without_rotation_fields(x06[0]) == old[0]
        assert all(np.array_equal(old[1][n][k], x06[1][n][k]) for n in old[1] for k in (0, 1))
        # With X09 on: the same draws, actors, positions and distractors; only the orientations differ.
        assert x09[0]["rotation_frame"] == "world_z"
        assert without_rotation_fields(x09[0]) == without_rotation_fields(x06[0])
        assert all(np.array_equal(x06[1][n][0], x09[1][n][0]) for n in x06[1])
        for item in x09[0]["perturbed"]:
            name = item["name"]
            half = math.radians(item["dtheta_deg"]) / 2
            dq = [math.cos(half), 0.0, 0.0, math.sin(half)]
            q0 = x09[2][name]
            assert np.allclose(x09[1][name][1], qmult(dq, q0)) and np.allclose(x06[1][name][1], qmult(q0, dq))
            assert np.allclose(item["q_after"], x09[1][name][1])
        for item in x06[0]["perturbed"]:
            assert np.allclose(item["q_after"], x06[1][item["name"]][1])
        stamp = next(a for a in x09[0]["perturbed"] if a["name"] == "stamp")
        assert tilt_deg(x06[1]["stamp"][1]) == pytest.approx(abs(stamp["dtheta_deg"]), abs=1e-6)
        assert tilt_deg(x09[1]["stamp"][1]) == pytest.approx(0, abs=1e-6)


def test_x07_set_instruction_block(plus):
    (block,) = added_blocks(X07, "envs/_base_task.py")
    plus.begin_episode("open_laptop", 100001, switches(X07))
    ns = run(block, plus, (X07,), self=SimpleNamespace(), instruction="Open the laptop.")
    pool = [text for _, _, text in plus.plus_pool("open_laptop")]
    assert ns["instruction"] in pool and plus.record()[X07]["original"] == "Open the laptop."
    ns = run(block, plus, (), self=SimpleNamespace(), instruction="Open the laptop.")
    assert ns["instruction"] == "Open the laptop."


# ---------------------------------------------------------------------------
# X10-X14 (2026-12-20): merged from the self-built Plus (X10, X12, X13, X14's pool) or new (X11)


@pytest.mark.parametrize("fix_id, base", [(X10, X02), (X11, X02), (X12, X04), (X13, X05), (X15, X05)])
def test_modifier_record_entries(plus, fix_id, base):
    plus.begin_episode("lift_pot", 3, switches(fix_id))
    assert plus.record()[fix_id] == {"active": False} and base not in plus.record()
    assert plus.record()["switches_on"] == [fix_id]
    plus.begin_episode("lift_pot", 3, switches(base, fix_id))
    assert plus.record()[fix_id] == {"active": True}
    plus.begin_episode("lift_pot", 3, switches(base))
    assert fix_id not in plus.record()


@pytest.mark.parametrize("base", [(), (X04,), (X12,), (X04, X12)])
def test_x16_requires_both_robot_switches(plus, base):
    plus.begin_episode("lift_pot", 3, switches(*base))
    assert X16 not in plus.record()
    plus.begin_episode("lift_pot", 3, switches(*base, X16))
    assert plus.record()["switches_on"] == [*base, X16]
    assert plus.record()[X16]["active"] is (base == (X04, X12))


def test_x10_light_block(plus):
    plain = added_blocks(X02, "envs/_base_task.py")[0]  # patch 0028
    block, applied = block_with_later_patches(X02, "envs/_base_task.py", [X10], trim=True)
    assert applied == 2  # the z component; the X10 record
    downward = 0
    for seed in range(120):
        runs = {}
        for key, code, on in (("0028", plain, (X02,)), ("X02", block, (X02,)), ("X10", block, (X02, X10))):
            plus.begin_episode("lift_pot", seed, switches(*on))
            np.random.seed(seed)
            before = global_state()
            task = SimpleNamespace(random_light=False, scene=FakeScene())
            run(code, plus, on, self=task, kwargs={})
            assert same_state(global_state(), before)
            runs[key] = (plus.record(), task.scene)
        (old, old_scene), (x02, x02_scene), (x10, x10_scene) = runs["0028"], runs["X02"], runs["X10"]
        assert x02[X02] == old[X02] and x02_scene.directional == old_scene.directional and X10 not in x02
        # Same draws: same colours, flags and point lights; the direction mirrored in z when L2 is applied.
        assert x10_scene.point == x02_scene.point
        assert {k: v for k, v in x10[X02].items() if k != "lights"} == {
            k: v for k, v in x02[X02].items() if k != "lights"
        }
        (d2, c2, s2), (d10, c10, s10) = x02_scene.directional[0], x10_scene.directional[0]
        assert c10 == c2 and s10 == s2
        assert x10[X10] == {
            "active": True,
            "l2_direction": x02[X02]["l2_direction"],
            "direction_z": "-cos(theta)",
        }
        if x02[X02]["l2_direction"]:
            downward += 1
            assert d10[:2] == d2[:2] and d10[2] == -d2[2] and d10[2] < 0 < d2[2]
            theta = math.degrees(math.acos(-d10[2]))
            assert 8 <= theta <= 82
        else:
            assert d10 == d2 == [0, 0.5, -1]
    assert 30 < downward < 90


class FakeMaterial:
    """RenderMaterial of SAPIEN 3.0.0b1: specular and base colour, no shininess unless asked for."""

    def __init__(self, name, shininess=False, specular=0.0):
        self.name, self.specular, self.base_color = name, specular, [1.0, 1.0, 1.0, 1.0]
        if shininess:
            self.set_shininess = lambda value: setattr(self, "shininess", value)

    def __eq__(self, other):
        return self.name == other.name

    __hash__ = None

    def get_specular(self):
        return self.specular

    def set_specular(self, value):
        self.specular = value

    def get_base_color(self):
        return list(self.base_color)

    def set_base_color(self, value):
        self.base_color = list(value)


class FakeWrapper:
    """get_material() returns a new wrapper of the same underlying material each call."""

    def __init__(self, material):
        self.material = material

    def get_material(self):
        return FakeMaterialView(self.material)


class FakeMaterialView:
    """A wrapper object of an underlying material, as RenderMaterial objects returned by get_material()."""

    __hash__ = None

    def __init__(self, material):
        self.__dict__["_m"] = material

    def __getattr__(self, name):
        return getattr(self._m, name)

    def __eq__(self, other):
        return self._m == (other._m if isinstance(other, FakeMaterialView) else other)


class FakeShape:
    def __init__(self, *materials):
        self.parts = [FakeWrapper(m) for m in materials]
        self.material = materials[0]

    def get_parts(self):
        return list(self.parts)

    def get_material(self):
        return FakeMaterialView(self.material)


class FakeEntity(FakeActor):
    def __init__(self, name, shapes=(), other=1):
        super().__init__(name)
        self.components = [SimpleNamespace(render_shapes=list(shapes))] if shapes else []
        self.components += [SimpleNamespace(kind="physx")] * other

    def get_components(self):
        return list(self.components)


def test_x11_specular_after_setup(plus):
    (block,) = added_blocks(X11, "envs/_base_task.py")
    shared = FakeMaterial("glb", specular=0.5)  # one mesh file's material, used by two objects
    table, ground = FakeMaterial("table", specular=0.1), FakeMaterial("ground")
    entities = [
        FakeEntity("table", [FakeShape(table)]),
        FakeEntity("ground", [FakeShape(ground)]),
        FakeEntity("cup_a", [FakeShape(shared, shared)]),
        FakeEntity("cup_b", [FakeShape(shared)]),
        FakeEntity("link_1", [FakeShape(FakeMaterial("link", shininess=True))]),
        FakeEntity("camera"),
    ]
    scene = SimpleNamespace(get_entities=lambda: list(entities))
    for drawn in (False, True):
        plus.begin_episode("lift_pot", 1, switches(X02, X11))
        l3 = {"specular_strength": 2.5, "shininess": 120.0} if drawn else None
        plus.note(X02, l3=l3)
        np.random.seed(4)
        before = global_state()
        run(block, plus, (X02, X11), self=SimpleNamespace(scene=scene))
        assert same_state(global_state(), before)
        rec = plus.record()[X11]
        if not drawn:
            assert (
                rec["l3_specular"] is False and rec["materials_specular_set"] == 0 and shared.specular == 0.5
            )
            continue
        assert rec["entities"] == 6 and rec["entities_with_get_materials"] == 0 and rec["render_bodies"] == 5
        assert rec["shapes"] == 5 and rec["parts"] == 6 and rec["materials"] == 4  # the shared one once
        assert rec["materials_specular_set"] == 4 and rec["materials_shininess_set"] == 1
        assert rec["materials_attribute_error"] == 3  # no set_shininess on a SAPIEN 3 material
        assert shared.specular == table.specular == ground.specular == 2.5
        assert (rec["specular_strength"], rec["shininess"]) == (2.5, 120.0)
        plus.finish("close_env")  # the original values come back at the end of the episode
        assert (shared.specular, table.specular, ground.specular) == (0.5, 0.1, 0.0)
        assert plus.record()[X11]["materials_restored"] == 4
    # Off, or X02 off: nothing runs.
    plus.begin_episode("lift_pot", 1, switches(X11))
    run(block, plus, (X11,), self=SimpleNamespace(scene=scene))
    assert plus.record()[X11] == {"active": False}


class GripperRobot(FakeRobot):
    def get_normal_real_gripper_val(self):
        return [self.grippers["left"], self.grippers["right"]]


class GripperTask(SimpleNamespace):
    def together_open_gripper(self, save_freq=-1, left_pos=1, right_pos=1):
        self.robot.calls.append(("open", left_pos, right_pos))
        self.robot.grippers = {"left": left_pos, "right": right_pos}


def test_x12_gripper_blocks(plus):
    plain = added_blocks(X04, "envs/_base_task.py")[0]  # patch 0030
    noise, applied = block_with_later_patches(X04, "envs/_base_task.py", [X12], index=0)
    assert applied == 1
    (opening,) = added_blocks(X12, "envs/_base_task.py")
    extremes = 0
    for seed in range(120):
        out = {}
        for key, code, on in (("0030", plain, (X04,)), ("X04", noise, (X04,)), ("X12", noise, (X04, X12))):
            plus.begin_episode("handover_block", seed, switches(*on))
            np.random.seed(seed)
            before = global_state()
            task = GripperTask(robot=GripperRobot())
            ns = run(code, plus, on, self=task)
            assert same_state(global_state(), before)
            out[key] = (plus.record()[X04], task, ns)
        assert out["X04"][0] == out["0030"][0] and out["X04"][1].robot.calls == out["0030"][1].robot.calls
        rec, task, ns = out["X12"]
        assert rec == out["X04"][0]  # the same draws: joints, gripper_extreme and the extremes
        assert all(c[0] == "arm" for c in task.robot.calls)  # no set_gripper with X12
        run(opening, plus, (X04, X12), self=task, left_g=ns["left_g"], right_g=ns["right_g"])
        x12 = plus.record()[X12]
        if rec["gripper_extreme"]:
            extremes += 1
            assert (x12["left_target"], x12["right_target"]) == (
                rec["left_gripper_set"],
                rec["right_gripper_set"],
            )
            assert {x12["left_target"], x12["right_target"]} <= {0.05, 0.95}
        else:
            assert (x12["left_target"], x12["right_target"]) == (1, 1)
        assert task.robot.calls[-1] == ("open", x12["left_target"], x12["right_target"])
        assert x12["after"] == {
            "left_gripper": x12["left_target"],
            "right_gripper": x12["right_target"],
            "drive_target_normalized": [x12["left_target"], x12["right_target"]],
        }
    assert 10 < extremes < 60
    # The block is skipped without X04 (the else branch, not part of the block, opens as usual).
    plus.begin_episode("handover_block", 0, switches(X12))
    task = GripperTask(robot=GripperRobot())
    run(opening, plus, (X12,), self=task, left_g=None, right_g=None)
    assert task.robot.calls == [] and plus.record()[X12] == {"active": False}


def test_x16_loads_rolling_bottle_at_home_before_perturbation(plus):
    before, _, _, _ = added_blocks(X16, "envs/_base_task.py")
    on = (X04, X12, X16)
    task = Mock(task_name="adjust_bottle", render_freq=8)
    run(before, plus, on, self=task)
    task.together_open_gripper.assert_called_once_with(save_freq=None)
    task.robot.set_origin_endpose.assert_called_once_with()
    task.load_actors.assert_called_once_with()
    assert task.render_freq == 8
    for switches_on in ((X04, X12), (X04, X16), (X12, X16)):
        task.reset_mock()
        run(before, plus, switches_on, self=task)
        task.load_actors.assert_not_called()
    task.task_name = "pick_dual_bottles"
    run(before, plus, on, self=task)
    task.load_actors.assert_not_called()


def test_x16_opening_and_dual_bottles_keep_the_applied_commands(plus):
    opening, applied = block_with_later_patches(X12, "envs/_base_task.py", [X16])
    assert applied == 1
    _, _, _, settled = added_blocks(X16, "envs/_base_task.py")
    (hold,) = added_blocks(X16, "envs/pick_dual_bottles.py")
    on = (X04, X12, X16)
    plus.begin_episode("pick_dual_bottles", 3, switches(*on))
    task = GripperTask(robot=GripperRobot(), scene=object())
    requested = [0.05, 0.95]
    commands = [(0.01 + travel) / 0.055 for travel in (0.00225, 0.04275)]
    ready = {"target": [0.0] * 6 + commands[:1] + [0.0] * 6 + commands[1:]}
    helper = Mock(SWITCH=X16)
    helper.commands.return_value = commands
    helper.prepare.return_value = {"ready": ready, "applied": commands, "requested": requested}
    helper.snapshot.return_value = ready
    args = {"self": task, "_mp_robot_init": helper}
    ns = run(opening, plus, on, **args, left_g=requested[0], right_g=requested[1])
    helper.commands.assert_called_once_with(task.robot, requested)
    helper.prepare.assert_called_once_with(task, requested, commands)
    assert plus.record()[X12]["after"]["drive_target_normalized"] == commands
    for _ in range(4):
        run(hold, plus, on, self=task)
    assert task.robot.calls == [("open", *commands)] * 5
    args.update(physical=ns["physical"], requested=ns["requested"])
    run(settled, plus, on, **args)
    helper.check.assert_called_once_with(ready, commands, requested)
    assert plus.record()[X16]["settled"] == ready
    helper.snapshot.return_value = {"target": [1.0] * 14}
    with pytest.raises(RuntimeError, match="targets changed"):
        run(settled, plus, on, **args)


def test_x13_ground_block(plus, tmp_path, monkeypatch):
    plain = added_blocks(X05, "envs/_base_task.py")[0]  # patch 0031
    block, applied = block_with_later_patches(X05, "envs/_base_task.py", [X13])
    assert applied == 1
    for kind in ("seen", "unseen"):
        directory = tmp_path / "assets" / "background_texture" / kind
        directory.mkdir(parents=True)
        for k in range(5):
            (directory / f"{k}.png").write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    def run_x05(code, on, seed):
        made = []

        def create_box(scene, pose, half_size, color=None, name="", texture_id=None, is_static=False):
            made.append((name, color))
            return SimpleNamespace(name=name)

        def create_table(
            scene, pose, length, width, height, thickness, is_static, texture_id, surface_params
        ):
            made.append(("table", surface_params))
            return SimpleNamespace(name="table")

        ground_material = FakeMaterial("ground")
        ground = FakeEntity("ground", [FakeShape(ground_material)])
        plus.begin_episode("place_burger_fries", seed, switches(*on))
        np.random.seed(seed)
        before = global_state()
        task = SimpleNamespace(random_background=False, eval_mode=False, scene=FakeScene([ground]))
        run(
            code,
            plus,
            on,
            self=task,
            table_xy_bias=[0, 0],
            table_height=0.74,
            os=os,
            create_box=create_box,
            create_table=create_table,
        )
        assert same_state(global_state(), before)
        return plus.record(), made, task, ground, ground_material

    for seed in range(40):
        old, old_made, _, _, _ = run_x05(plain, (X05,), seed)
        x05, x05_made, _, _, untouched = run_x05(block, (X05,), seed)
        assert x05[X05] == old[X05] and x05_made == old_made and old_made[-1][0] == "ground"
        assert untouched.base_color == [1.0, 1.0, 1.0, 1.0]
        x13, x13_made, task, ground, material = run_x05(block, (X05, X13), seed)
        # Same draws: the same record of X05 (floor_color included); no box named ground; the ground tinted.
        assert (
            x13[X05] == x05[X05]
            and x13_made == x05_made[:-1]
            and [m[0] for m in x13_made] == ["wall", "table"]
        )
        floor = x05[X05]["floor_color"]
        assert material.base_color == floor + [1.0] and task.ground is ground
        assert x13[X13] == {
            "active": True,
            "floor": "ground tinted, no box added",
            "render_shapes": 1,
            "base_color_before": [[1.0, 1.0, 1.0, 1.0]],
            "base_color": floor + [1.0],
        }
    with pytest.raises(RuntimeError, match="one actor named ground"):
        plus.begin_episode("place_burger_fries", 1, switches(X05, X13))
        plus.tint_ground([FakeEntity("wall")], (0.5, 0.5, 0.5))


# X14: templated instructions


def fake_replace(instruction, episode_params, rng=None):
    """RoboTwin's replace_placeholders, with a fixed description list per object (seen descriptions)."""
    for key, value in episode_params.items():
        key = key.strip("{}")
        if "/" in value:
            value = f"the {rng.choice([value.split('/')[0] + ' one', value.split('/')[0] + ' two'])}"
        elif len(key) == 1 and "a" <= key <= "z":
            value = f"the {value} arm"
        instruction = instruction.replace("{" + key + "}", value)
    return instruction


def fake_generator(seen_by_task=None):
    seen_by_task = seen_by_task or {}
    return SimpleNamespace(
        replace_placeholders=fake_replace,
        load_task_instructions=lambda task: {"seen": seen_by_task.get(task, ["Grab {A} with {a}."])},
    )


@pytest.fixture
def x14(plus, monkeypatch):
    monkeypatch.setattr(
        plus, "_episode_instructions", fake_generator({"handover_block": ["Hand the block over."]})
    )
    return plus


HAMMER = {"{A}": "020_hammer/base0", "{a}": "left"}


def test_x14_pool_files(x14, plus_tree):
    info = x14.templated_pool_info()
    assert info["version"] == POOL_VERSION and info["key"] == "plus" and "610d43f" in info["source"]
    names = sorted(p.name for p in (plus_tree / TEMPLATED_DIR).glob("*.json") if p.name != "_pool.json")
    assert names == sorted(info["files"]) and len(names) == 50
    listing = "".join(f"{info['files'][n]}  {n}\n" for n in names)
    assert (
        hashlib.sha256(listing.encode()).hexdigest()
        == patchset.load_bundle()["manifest"]["x14_language_pool"]["listing_sha256"]
    )
    for name in names:
        version, digest, templates = x14.templated_pool(name[:-5])
        assert version == POOL_VERSION and digest == info["files"][name] and len(templates) == 50
    # A replaced task file that the pool description does not list is refused.
    path = plus_tree / TEMPLATED_DIR / "lift_pot.json"
    original = path.read_bytes()
    try:
        path.write_bytes(original.replace(b"{A}", b"{B}", 1))
        with pytest.raises(ValueError, match="does not match pool"):
            x14.templated_pool("lift_pot")
    finally:
        path.write_bytes(original)


def test_x14_filter_rule(x14):
    fits = x14.template_fits
    # RoboTwin's filter_instructions: exactly the keys, or exactly the non-arm keys if no arm is named.
    assert fits("Use {a} to lift {A}.", HAMMER) and fits("Lift {A}.", HAMMER)
    assert (
        not fits("Lift it.", HAMMER)
        and not fits("Lift {A} and {B}.", HAMMER)
        and not fits("Use {a}.", HAMMER)
    )
    two_arms = {"{A}": "x", "{a}": "left", "{b}": "right"}
    assert fits("Lift {A}.", two_arms) and not fits("Lift {A} with {a}.", two_arms)
    assert fits("Hand the block over.", {}) and not fits("Lift {A}.", {})


def test_x14_selection_and_filling(x14):
    random.seed(11)
    np.random.seed(11)
    py_state, np_state = random.getstate(), global_state()
    x14.begin_episode("beat_block_hammer", 100003, switches(X14))
    text = x14.templated_instruction("Pick up the hammer.", HAMMER)
    assert random.getstate() == py_state and same_state(global_state(), np_state)
    rec = x14.record()[X14]
    _, digest, templates = x14.templated_pool("beat_block_hammer")
    fillable = [i for i, t in enumerate(templates) if x14.template_fits(t, HAMMER)]
    assert rec["pool_version"] == POOL_VERSION and rec["file_sha256"] == digest
    assert rec["pool_size"] == 50 and rec["fillable"] == len(fillable) and rec["template_index"] in fillable
    assert rec["template"] == templates[rec["template_index"]] and rec["filled"] is True
    assert rec["original"] == "Pick up the hammer." and rec["instruction"] == text
    assert rec["scene_info_source"] == "set_instruction" and rec["scene_info"] == HAMMER
    assert "{" not in text and "020_hammer" in text
    # A pure function of (task, seed): other switches, other history, the same text; other seeds differ.
    x14.begin_episode("beat_block_hammer", 7, switches(X14))
    x14.templated_instruction("x", HAMMER)
    x14.begin_episode("beat_block_hammer", 100003, switches(X14, X02))
    assert x14.templated_instruction("other", HAMMER) == text
    picks = set()
    for seed in range(200):
        x14.begin_episode("beat_block_hammer", seed, switches(X14))
        x14.templated_instruction(None, HAMMER)
        picks.add(x14.record()[X14]["template_index"])
    assert len(picks) > 30 and picks <= set(fillable)


def test_x14_keeps_the_instruction_when_nothing_passes(x14, plus_tree):
    # Scene info whose keys no template uses: no template passes, the instruction is kept and recorded.
    x14.begin_episode("beat_block_hammer", 5, switches(X14))
    params = {"{A}": "020_hammer/base0", "{Z}": "nothing"}
    assert x14.templated_instruction("Hit the block.", params) == "Hit the block."
    rec = x14.record()[X14]
    assert (
        rec["filled"] is False and rec["fillable"] == 0 and rec["reason"] == "no template passes the filter"
    )
    assert (
        rec["template_index"] is None and rec["template"] is None and rec["instruction"] == "Hit the block."
    )
    assert rec["pool_version"] == POOL_VERSION and rec["pool_size"] == 50 and rec["scene_info"] == params
    # No scene info at all for a task with placeholders: kept as well.
    x14.begin_episode("beat_block_hammer", 5, switches(X14))
    assert x14.templated_instruction("Hit the block.", {}) == "Hit the block."
    rec = x14.record()[X14]
    assert rec["reason"] == "no scene info" and rec["scene_info_source"] is None and rec["fillable"] is None
    # A task whose RoboTwin templates have no placeholders needs none.
    x14.begin_episode("handover_block", 5, switches(X14))
    text = x14.templated_instruction("Hand over the block.", {})
    rec = x14.record()[X14]
    assert rec["scene_info_source"] == "none_needed" and rec["filled"] is True and text == rec["template"]


def test_x14_scene_info_from_the_expert_check(x14):
    # Expert check: setup, play_once fills self.info["info"]; then the evaluated setup of the same seed.
    x14.carry_scene_info("beat_block_hammer", 9, None)
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    x14.setup_done()
    expert = {"info": dict(HAMMER)}
    x14.carry_scene_info("beat_block_hammer", np.int64(9), expert)
    expert["info"]["{a}"] = "right"  # a copy is kept
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    text = x14.templated_instruction("Pick up the hammer.", {})
    rec = x14.record()[X14]
    assert rec["scene_info_source"] == "previous_episode" and rec["scene_info"] == HAMMER and rec["filled"]
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    assert x14.templated_instruction("y", HAMMER) == text  # the same as with the info on the env
    # Not carried: another seed, an incomplete setup, empty info, or no carry call for this episode.
    for seed, complete, info in ((10, True, expert), (9, False, expert), (9, True, {"info": {}})):
        x14.begin_episode("beat_block_hammer", 9, switches(X14))
        if complete:
            x14.setup_done()
        x14.carry_scene_info("beat_block_hammer", seed, info)
        x14.begin_episode("beat_block_hammer", seed, switches(X14))
        assert x14.current().carried_scene_info is None
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    x14.setup_done()
    x14.carry_scene_info("beat_block_hammer", 9, expert)
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    x14.begin_episode("beat_block_hammer", 9, switches(X14))
    assert x14.current().carried_scene_info is None


def test_x14_and_x07_conflict(x14):
    with pytest.raises(ValueError, match="X14-plus-language-templated replaces X07-plus-language"):
        x14.begin_episode("beat_block_hammer", 1, switches(X07, X14))


def test_x14_base_task_blocks(x14, capsys):
    carry, instruction = added_blocks(X14, "envs/_base_task.py")
    task = SimpleNamespace(task_name="beat_block_hammer", info={"info": dict(HAMMER)})
    x14.begin_episode("beat_block_hammer", 4, switches(X14))
    x14.setup_done()
    capsys.readouterr()
    run(carry, x14, (X14,), self=task, kwags={"seed": 4})
    x14.begin_episode("beat_block_hammer", 4, switches(X14))
    task.info = {"info": {}}  # reset by the evaluated setup_demo
    ns = run(instruction, x14, (X14,), self=task, instruction="Pick up the hammer.")
    rec = x14.record()[X14]
    assert ns["instruction"] == rec["instruction"] != "Pick up the hammer."
    assert rec["scene_info_source"] == "previous_episode"
    ns = run(instruction, x14, (), self=task, instruction="Pick up the hammer.")
    assert ns["instruction"] == "Pick up the hammer."
    # Before any setup the env has no info attribute: the carry call keeps nothing.
    run(carry, x14, (X14,), self=SimpleNamespace(task_name="beat_block_hammer"), kwags={"seed": 4})
    x14.begin_episode("beat_block_hammer", 4, switches(X14))
    assert x14.current().carried_scene_info is None


# X15 (2026-12-21): the wall colour of X05 tints the textured wall


def test_x15_wall_block(plus, tmp_path, monkeypatch):
    plain = added_blocks(X05, "envs/_base_task.py")[0]  # patch 0031
    x13_only, _ = block_with_later_patches(X05, "envs/_base_task.py", [X13])
    block, applied = block_with_later_patches(X05, "envs/_base_task.py", [X13, X15])
    assert applied == 2
    for kind in ("seen", "unseen"):
        directory = tmp_path / "assets" / "background_texture" / kind
        directory.mkdir(parents=True)
        for k in range(5):
            (directory / f"{k}.png").write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    def run_x05(code, on, seed, clean=None):
        made = []
        scene = FakeScene([FakeEntity("ground", [FakeShape(FakeMaterial("ground"))])])

        def create_box(scene_, pose, half_size, color=None, name="", texture_id=None, is_static=False):
            made.append((name, color, texture_id))
            # create_entity_box: a textured box gets base colour 1, the colour only without a texture
            material = FakeMaterial(name)
            material.base_color = [1.0, 1.0, 1.0, 1.0] if texture_id is not None else [*color[:3], 1.0]
            entity = FakeEntity(name, [FakeShape(material)])
            entity.material = material
            scene.actors.append(entity)
            return entity

        def create_table(
            scene_, pose, length, width, height, thickness, is_static, texture_id, surface_params
        ):
            made.append(("table", surface_params, texture_id))
            return SimpleNamespace(name="table")

        plus.begin_episode("place_burger_fries", seed, switches(*on))
        if clean is not None:
            monkeypatch.setitem(plus.PARAMS[X05], "clean_background_rate", clean)
        np.random.seed(seed)
        before = global_state()
        task = SimpleNamespace(random_background=False, eval_mode=False, scene=scene)
        run(
            code,
            plus,
            on,
            self=task,
            table_xy_bias=[0, 0],
            table_height=0.74,
            os=os,
            create_box=create_box,
            create_table=create_table,
        )
        assert same_state(global_state(), before)
        return plus.record(), made, task

    clean = 0
    for seed in range(40):
        old, old_made, old_task = run_x05(plain, (X05,), seed)
        x13, x13_made, _ = run_x05(x13_only, (X05, X13), seed)
        rec, made, task = run_x05(block, (X05, X13, X15), seed)
        # Same draws: X05's record (wall texture and colour included) and the boxes are those of X05 alone.
        assert rec[X05] == old[X05] == x13[X05] and made == x13_made and made[0] == old_made[0]
        wall_color = old[X05]["wall_color"]
        if old[X05]["wall_texture"] is None:
            # A clean background (rate 0.02): the colour is already on the wall; X15 leaves it.
            assert rec[X15]["tinted"] is False and task.wall.material.base_color == wall_color + [1.0]
            clean += 1
            continue
        assert old_task.wall.material.base_color == [1.0, 1.0, 1.0, 1.0]  # X05 alone: the tint is lost
        assert rec[X15]["textured"] is True and rec[X15]["wall_texture"] == old[X05]["wall_texture"]
        assert task.wall.material.base_color == wall_color + [1.0]
        assert rec[X15] == {
            "active": True,
            "wall_texture": old[X05]["wall_texture"],
            "textured": True,
            "tinted": True,
            "render_shapes": 1,
            "materials": 1,
            "texture_on_material": [None],
            "base_color_before": [[1.0, 1.0, 1.0, 1.0]],
            "base_color": [wall_color + [1.0]],
            "wall_color": wall_color,
        }
    assert clean < 5
    # Without a wall texture the colour is already on the wall: nothing changes.
    rec, _, task = run_x05(block, (X05, X13, X15), 3, clean=1.0)
    assert rec[X05]["wall_texture"] is None and rec[X15]["textured"] is False and rec[X15]["tinted"] is False
    assert task.wall.material.base_color == rec[X05]["wall_color"] + [1.0]
    assert rec[X15]["base_color_before"] == rec[X15]["base_color"]
    # X15 alone: the block is not run (X05 off); the record only says inactive.
    plus.begin_episode("place_burger_fries", 3, switches(X15))
    assert plus.record()[X15] == {"active": False}


def test_x15_tint_wall_helper(plus):
    plus.begin_episode("place_burger_fries", 1, switches(X05, X15))
    with pytest.raises(RuntimeError, match="one actor named wall, found 0"):
        plus.tint_wall([FakeEntity("table")], "seen/1", (1.5, 0.5, 0.5))
    with pytest.raises(RuntimeError, match="one actor named wall, found 2"):
        plus.tint_wall([FakeEntity("wall", [FakeShape(FakeMaterial("a"))])] * 2, "seen/1", (1.5, 0.5, 0.5))
    with pytest.raises(RuntimeError, match="no render shape"):
        plus.tint_wall([FakeEntity("wall")], "seen/1", (1.5, 0.5, 0.5))
    # Two shapes sharing one material: changed once, counted once; a channel above 1 stays (not clipped).
    material = FakeMaterial("wall")
    material.get_base_color_texture = lambda: "texture"
    plus.tint_wall(
        [FakeEntity("wall", [FakeShape(material), FakeShape(material)])], "seen/1", (1.5, 0.5, 0.25)
    )
    rec = plus.record()[X15]
    assert material.base_color == [1.5, 0.5, 0.25, 1.0]
    assert rec["render_shapes"] == 2 and rec["materials"] == 1 and rec["texture_on_material"] == [True]


def test_x14_frozen_pool_coverage(x14):
    from robotwin_pro.native import pro_language as lang

    pool = json.loads(lang.OVERLAY.read_bytes())
    assert len(pool["tasks"]) == 50
    for task in pool["tasks"]:
        changes, templates = lang._pool(x14, task)
        assert len(templates) == len(set(templates)) == 50
        scenes = [dict.fromkeys(keys) for keys in changes["signatures"]]
        assert all(any(x14.template_fits(t, scene) for t in templates) for scene in scenes)
        assert all(any(x14.template_fits(t, scene) for scene in scenes) for t in templates)
        assert all(not re.search(r"[{}<>]", re.sub(r"\{[a-zA-Z]\}", "", t)) for t in templates)
        if task == "stamp_seal":
            assert all("the {B} mat" in t or "the {B} pad" in t for t in templates)
        if task == "rotate_qrcode":
            assert all(
                "table" in t and re.search("let go|letting go|release|open the gripper", t) for t in templates
            )


def test_x14_frozen_language(x14, monkeypatch):
    from robotwin_pro.native import pro_language as lang

    monkeypatch.setitem(sys.modules, "envs._mp_plus", x14)
    task, seed, original = "beat_block_hammer", 100003, "Pick up the hammer."
    entry = dict(seed=seed, info=HAMMER, instruction=original)
    env = SimpleNamespace(info={"info": {}})
    env.get_instruction = lambda: env.instruction

    def setter(instruction):
        env.instruction = x14.templated_instruction(instruction, env.info["info"])

    env.set_instruction = setter

    def prepare(*args):
        return args[3]

    off = SimpleNamespace(prepare_policy_case=prepare)
    x14.begin_episode(task, seed, switches(X14))
    before = global_state()
    with lang.frozen_language(off, env, task, entry):
        env.set_instruction(instruction=original)
        result = off.prepare_policy_case(None, task, seed, original, "joint")
        with pytest.raises(ValueError, match="policy case"):
            off.prepare_policy_case(None, task, seed + 1, original, "joint")
    rec = x14.record()[X14]
    assert rec["scene_info_source"] == "frozen_list" and rec["scene_info"] == entry["info"]
    assert rec["instruction"] == result == env.get_instruction() != original and "020_hammer" in result
    assert rec["original"] == original and rec["pool_version"] == lang.VERSION and rec["filled"]
    assert rec["overlay_sha256"] == lang.OVERLAY_SHA256 and rec["source_file_sha256"] != rec["file_sha256"]
    assert env.info == {"info": {}} and env.set_instruction is setter and off.prepare_policy_case is prepare
    assert same_state(before, global_state())

    # Missing, partial, malformed or conflicting scene identifiers must fail before inference.
    for bad in (
        None,
        {},
        {"{A}": "020_hammer/base0"},
        {**HAMMER, "{A}": "../secret"},
        {**HAMMER, "{a}": "up"},
    ):
        with (
            pytest.raises(ValueError, match="X14"),
            lang.frozen_language(off, env, task, dict(entry, info=bad)),
        ):
            env.set_instruction(instruction=original)
    env.info["info"] = {**HAMMER, "{a}": "right"}
    with pytest.raises(ValueError, match="conflicting"), lang.frozen_language(off, env, task, entry):
        env.set_instruction(instruction=original)
    env.info["info"] = {}
    x14.begin_episode(task, seed + 1, switches(X14))
    with pytest.raises(ValueError, match="wrong episode"), lang.frozen_language(off, env, task, entry):
        env.set_instruction(instruction=original)

    x14.begin_episode(task, seed, switches(X14))
    monkeypatch.setattr(x14._episode_instructions, "replace_placeholders", lambda *_: original)
    with pytest.raises(ValueError, match="unchanged"), lang.frozen_language(off, env, task, entry):
        env.set_instruction(instruction=original)
    monkeypatch.setattr(lang, "OVERLAY_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="digest"), lang.frozen_language(off, env, task, entry):
        env.set_instruction(instruction=original)
