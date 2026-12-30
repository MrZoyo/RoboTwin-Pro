"""Simulator-side launcher for the frozen Pro v1 RGB rollout (Python 3.10+).

Run by file path in a fresh simulator process. The optional on-demand mode
requires Pi_05's latest-observation-only policy.
"""

import argparse
import importlib.util
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


def verify_renderer(device):
    """Refuse external Python camera overrides, without relying on a particular binding type."""
    if device != "nvidia":
        raise RuntimeError("Expected native NVIDIA rendering")

    from sapien.render import RenderCameraComponent

    for name in ("take_picture", "get_picture", "get_picture_cuda", "get_picture_names"):
        method = getattr(RenderCameraComponent, name, None)
        if inspect.isfunction(method) and (method.__module__ or "").split(".")[0] != "sapien":
            raise RuntimeError(f"External Python override on SAPIEN camera method {name}")


def load_client(directory):
    path = Path(directory) / "evaldet_client.py"
    spec = importlib.util.spec_from_file_location("evaldet_client", path)
    client = importlib.util.module_from_spec(spec)
    with patch.object(sys, "dont_write_bytecode", True):
        spec.loader.exec_module(client)
    return client


def state_observation(cameras, get_obs):
    """Keep the upstream state computation. Placeholder images never reach the policy or logs."""
    import numpy as np

    names = ["left_camera", "right_camera"] if cameras.collect_wrist_camera else []
    names += [n for n in cameras.static_camera_name if n != "head_camera" or cameras.collect_head_camera]

    def placeholders():
        return {name: {"rgb": np.zeros((2, 2, 3), np.uint8)} for name in names}

    with (
        patch.object(cameras, "update_picture", lambda: None),
        patch.object(cameras, "get_rgb", placeholders),
    ):
        return get_obs()


def instrument(harness, device, on_demand, perturbation=None):
    """Wrap the pinned client's two extension points only in this process."""
    import numpy as np

    if perturbation == "noise":
        from pro_noise import frozen_noise
    if perturbation == "language":
        from pro_language import frozen_language

    def finite(values, label):
        with np.errstate(over="ignore"):
            if not np.isfinite(np.asarray(values, np.float32)).all():
                raise harness.DigestError(f"{label} not finite in float32")

    class Episode(harness.Episode):
        remaining = 0

        @property
        def skipped(self):
            return on_demand and self.remaining > 0

        def _obs(self, xpl, cnt):
            if not self.skipped:
                self.sent = {}
                for name in harness.CAMS:
                    rgb = np.asarray(xpl["vision"][name]["color"])
                    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.any():
                        raise harness.DigestError(f"{name} invalid or black RGB")
                    key = "cam_high" if name == "cam_head" else name
                    self.sent[key] = harness.sha_arr(rgb.transpose(2, 0, 1))
            super()._obs(xpl, cnt)

        def write(self, record):
            if record["k"] == "meta":
                record.update(device=device, on_demand=on_demand)
            elif record["k"] == "obs":
                finite(record["state"], "state")
                if self.skipped:
                    record["img"] = None
            elif record["k"] == "call":
                record["sent"] = self.sent
            elif record["k"] == "step":
                finite(record["qpos"], "qpos")
            super().write(record)

        def add(self, stream, digest):
            if stream != "img" or not self.skipped:
                super().add(stream, digest)

        def call(self, cnt, chunk):
            if self.remaining or not self.last_obs or not self.last_obs["img"]:
                raise harness.DigestError("Policy request without a fresh image")
            finite(harness.chunk_matrix(chunk)[0], "action chunk")
            super().call(cnt, chunk)
            self.remaining = len(chunk)

        def step(self, env, flat_action):
            super().step(env, flat_action)
            self.remaining -= 1

        def close(self, end):
            digests = super().close(end)
            # The frozen client normally continues after renderer errors and can exit zero.
            if (
                perturbation in ("layout", "robot")
                and end["status"] == "unstable"
                and end["stage"] == "setup"
                and end["error"]
                and end["success"] is False
                and end["steps"] == end["calls"] == 0
            ):
                return digests
            if end["status"] not in ("success", "failed"):
                harness.say(f"EVALDET_FATAL {self.f.name} {end}")
                raise SystemExit(3)
            return digests

    rollout_entry = harness.rollout_entry

    def checked_entry(off, env, client, args, task, task_config, entry, idx, ep, counters):
        convert = off.xpolicylab_action_to_robotwin
        get_obs = env.get_obs

        def checked_action(*a, **kw):
            converted = convert(*a, **kw)
            finite(converted[0], "converted action")
            return converted

        def observation():
            return state_observation(env.cameras, get_obs) if ep.skipped else get_obs()

        class Policy:
            def __getattr__(self, name):
                return getattr(client, name)

            def call(self, func_name=None, **kw):
                if func_name == "update_obs" and ep.skipped:
                    return None
                return client.call(func_name=func_name, **kw)

        with (
            frozen_noise(ep) if perturbation == "noise" else nullcontext(),
            frozen_language(off, env, task, entry) if perturbation == "language" else nullcontext(),
            patch.object(off, "xpolicylab_action_to_robotwin", checked_action),
            patch.object(env, "get_obs", observation) if on_demand else nullcontext(),
        ):
            policy = Policy() if on_demand else client
            return rollout_entry(off, env, policy, args, task, task_config, entry, idx, ep, counters)

    harness.Episode = Episode
    harness.rollout_entry = checked_entry


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--device", required=True, choices=["nvidia"])
    parser.add_argument("--perturbation")
    parser.add_argument("--on-demand", action="store_true")
    parser.add_argument("client_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.client_args[:1] != ["rollout"]:
        parser.error("Expected rollout and its arguments")
    verify_renderer(args.device)
    harness = load_client(args.harness)
    instrument(harness, args.device, args.on_demand, args.perturbation)
    return harness.main(args.client_args)


if __name__ == "__main__":
    sys.exit(main())
