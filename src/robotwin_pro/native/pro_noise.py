"""Preserve the pinned X01/X08 frame stream when Pro skips intermediate RGB renders."""

from contextlib import contextmanager
from unittest.mock import patch

X01 = "X01-plus-noise"


def _skip_frame(episode, shapes, probability):
    """Match _mp_plus.corrupt_rgb and corrupt_image draws, without computing unused pixels."""
    rng = episode.frames_rng
    if rng.rand() >= probability:
        return
    kind = episode.noise["type"]
    if kind == "motion":
        for _ in shapes:
            rng.uniform(-30, 30)
    elif kind == "glass":
        # X01 draws two H x W uniform displacement maps per iteration per camera.
        # RandomState.uniform consumes one random_sample per element, irrespective of bounds.
        iterations = int(3 - 2 * episode.noise["s"])
        for height, width in shapes:
            for _ in range(2 * iterations):
                rng.random_sample((height, width))
    elif kind not in ("gaussian", "zoom", "fog"):
        raise ValueError(f"Unknown X01 noise type {kind!r}")


@contextmanager
def frozen_noise(ep):
    """Wrap one rollout. Only real, validated frames contribute to X01's corruption counts."""
    import numpy as np
    from envs import _mp_plus

    original = _mp_plus.corrupt_rgb
    sizes = {}

    def corrupt(rgb):
        episode = _mp_plus.current()
        rec = episode.record[X01]
        rec.setdefault("frames_skipped", 0)
        if ep.skipped:
            if not sizes or tuple(rgb) != tuple(sizes):
                raise ValueError("X01 needs a real frame and a stable camera order before skipping")
            for camera in rgb.values():
                img = camera["rgb"]
                if img.shape != (2, 2, 3) or img.dtype != np.uint8 or img.any():
                    raise ValueError("Expected the Pro placeholder on a skipped X01 frame")
            _skip_frame(episode, sizes.values(), _mp_plus.PARAMS[X01]["probability"])
            rec["frames_skipped"] += 1
            return

        if not {"left_camera", "right_camera", "head_camera"}.issubset(rgb):
            raise ValueError("X01 requires raw RGB from both wrists and the head")
        for name, camera in rgb.items():
            img = camera["rgb"]
            # Fog can turn a failed, all-black render into a plausible nonzero image.
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3 or not img.any():
                raise ValueError(f"{name} invalid or black raw RGB before X01")
        current = {name: camera["rgb"].shape[:2] for name, camera in rgb.items()}
        if sizes and tuple(current.items()) != tuple(sizes.items()):
            raise ValueError("X01 camera order or resolution changed within the episode")
        sizes.update(current)
        original(rgb)

    with patch.object(_mp_plus, "corrupt_rgb", corrupt):
        yield
