"""Exercise the actual X01/X08 patch against the Pro on-demand observation wrapper."""

import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robotwin_pro import patchset
from robotwin_pro.native.pro_client import state_observation
from robotwin_pro.native.pro_noise import X01, frozen_noise

X08 = "X08-plus-noise-fix"
CAMERAS = ("left_camera", "right_camera", "head_camera", "front_camera")


@pytest.fixture(scope="module")
def plus_path(tmp_path_factory):
    work = tmp_path_factory.mktemp("pro_noise")
    target = "envs/_mp_plus.py"
    paths = [patchset.BUNDLE / f for f in (patchset.BUNDLE / "series").read_text().splitlines()]
    subprocess.run(
        ["git", "apply", f"--include={target}", *paths],
        cwd=work,
        check=True,
        env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work.parent)},
    )
    return work / target


@pytest.fixture
def plus(plus_path, monkeypatch):
    monkeypatch.delenv("MP_PLUS_RECORD", raising=False)
    spec = importlib.util.spec_from_file_location("test_noise_port", plus_path)
    port = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(port)
    monkeypatch.setitem(sys.modules, "envs", SimpleNamespace(_mp_plus=port))
    return port


def frame():
    # Deliberately different camera resolutions. A hard-coded skip size will shift the glass stream.
    rng = np.random.RandomState(9)
    return {
        name: {"rgb": rng.randint(1, 256, (18 + i, 25 + i, 3), dtype=np.uint8)}
        for i, name in enumerate(CAMERAS)
    }


def observe(plus, skipped):
    cameras = SimpleNamespace(
        collect_wrist_camera=True,
        collect_head_camera=True,
        static_camera_name=["head_camera", "front_camera"],
        update_picture=lambda: None,
        get_rgb=frame,
    )

    def get_obs():
        cameras.update_picture()
        rgb = cameras.get_rgb()
        plus.corrupt_rgb(rgb)
        return [v["rgb"] for v in rgb.values()]

    return state_observation(cameras, get_obs) if skipped else get_obs()


@pytest.mark.parametrize("kind", ["motion", "gaussian", "zoom", "fog", "glass"])
@pytest.mark.parametrize("fixed,severity", [(False, 2), (True, 2), (True, 3)])
def test_requested_pixels_and_rng_match_every_frame(plus, kind, fixed, severity):
    pytest.importorskip("cv2")
    task = "stamp_seal"
    seed = next(
        i
        for i in range(500)
        if plus.noise_episode(task, i, fixed)["type"] == kind
        and plus.noise_episode(task, i, fixed)["severity"] == severity
    )
    flags = {X01: True, X08: fixed}
    reference = plus.begin_episode(task, seed, flags)
    frames = [observe(plus, False) for _ in range(102)]
    actual = plus.begin_episode(task, seed, flags)
    ep = SimpleNamespace(skipped=False)
    original = plus.corrupt_rgb
    with frozen_noise(ep):
        for i, expected in enumerate(frames):
            ep.skipped = i % 50 != 0
            images = observe(plus, ep.skipped)
            if ep.skipped:
                assert all(img.shape == (2, 2, 3) and not img.any() for img in images)
            else:
                for image, ref in zip(images, expected, strict=True):
                    np.testing.assert_array_equal(image, ref)
    assert original is plus.corrupt_rgb
    np.testing.assert_equal(actual.frames_rng.get_state(), reference.frames_rng.get_state())
    rec = actual.record[X01]
    assert rec["frames"] == rec["frames_corrupted"] == 3
    assert rec["frames_skipped"] == 99 and rec["images_corrupted"] == 3 * len(CAMERAS)
    assert rec["cameras"] == list(CAMERAS)


def test_glass_advances_without_render_or_opencv(plus, monkeypatch):
    # Even in a CPU-only install without OpenCV, exercise the pinned map draws and the full RNG state.
    cv = SimpleNamespace(
        remap=lambda img, *a, **k: img,
        GaussianBlur=lambda img, *a, **k: img,
        INTER_LINEAR=0,
        BORDER_REFLECT=0,
    )
    monkeypatch.setattr(plus, "_cv2", lambda: cv)
    reference = plus.begin_episode("stamp_seal", 4, {X01: True})
    for _ in range(3):
        observe(plus, False)
    actual = plus.begin_episode("stamp_seal", 4, {X01: True})
    ep = SimpleNamespace(skipped=False)
    with frozen_noise(ep):
        observe(plus, False)
        ep.skipped = True
        monkeypatch.setattr(plus, "_cv2", lambda: pytest.fail("Skipped frame used OpenCV"))
        observe(plus, True)
        observe(plus, True)
    np.testing.assert_equal(actual.frames_rng.get_state(), reference.frames_rng.get_state())


def test_no_fog_over_black_render_and_no_ambiguous_frames(plus, monkeypatch):
    monkeypatch.setattr(plus, "_cv2", lambda: None)  # Fog uses only numpy.
    episode = plus.begin_episode("stamp_seal", 3, {X01: True})
    ep = SimpleNamespace(skipped=True)
    original = plus.corrupt_rgb
    with frozen_noise(ep):
        with pytest.raises(ValueError, match="real frame"):
            observe(plus, True)
        ep.skipped = False
        for name in CAMERAS:
            rgb = frame()
            rgb[name]["rgb"].fill(0)
            with pytest.raises(ValueError, match=f"{name} invalid or black"):
                plus.corrupt_rgb(rgb)
        with pytest.raises(ValueError, match="both wrists"):
            plus.corrupt_rgb({})
        observe(plus, False)
        with pytest.raises(ValueError, match="resolution changed"):
            plus.corrupt_rgb(dict(reversed(frame().items())))
        ep.skipped = True
        with pytest.raises(ValueError, match="placeholder"):
            observe(plus, False)
    assert original is plus.corrupt_rgb
    assert episode.record[X01]["frames"] == 1
