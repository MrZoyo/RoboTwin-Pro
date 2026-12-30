"""Use the real frozen rollout loop with a synthetic policy and environment. No simulator imports."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robotwin_pro.native import pro_client
from robotwin_pro.protocol import HARNESS_DIR as HARNESS


def test_renderer_requires_native_camera_bindings(monkeypatch):
    camera = SimpleNamespace(
        take_picture=list.append,
        get_picture=list.pop,
        get_picture_cuda=list.pop,
        get_picture_names=list.clear,
    )
    module = SimpleNamespace(RenderCameraComponent=camera)
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(render=module))
    monkeypatch.setitem(sys.modules, "sapien.render", module)
    pro_client.verify_renderer("nvidia")
    with pytest.raises(RuntimeError, match="native NVIDIA"):
        pro_client.verify_renderer("cpu")
    camera.get_picture_cuda = lambda: None
    with pytest.raises(RuntimeError, match="get_picture_cuda"):
        pro_client.verify_renderer("nvidia")


def test_standalone_process_forwards_only_rollout(tmp_path):
    (tmp_path / "sapien").mkdir()
    (tmp_path / "sapien/__init__.py").touch()
    (tmp_path / "sapien/render.py").write_text(
        "class RenderCameraComponent:\n"
        "    take_picture = get_picture = get_picture_cuda = get_picture_names = list.clear\n"
    )
    (tmp_path / "evaldet_client.py").write_text(
        "class Episode: pass\nrollout_entry = None\ndef main(argv): print(*argv)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    cmd = [
        sys.executable,
        pro_client.__file__,
        "--harness",
        str(tmp_path),
        "--device",
        "nvidia",
        "--on-demand",
    ]
    args = ["rollout", "--root", "/tree", "--pass", "r1"]
    result = subprocess.run(cmd + args, env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == " ".join(args)
    assert not list(tmp_path.glob("__pycache__/evaldet_client*"))
    assert subprocess.run(cmd + ["precheck"], env=env, capture_output=True).returncode == 2


def run_rollout(out, on_demand, fault=None):
    harness = pro_client.load_client(HARNESS)
    harness.sim_state = lambda env: ("sim", [env.take_action_cnt], {})
    pro_client.instrument(harness, "nvidia", on_demand)

    class Env:
        collect_wrist_camera = collect_head_camera = True
        static_camera_name = ["head_camera"]
        render_freq = 0

        def setup_demo(self, seed, **kw):
            self.seed, self.take_action_cnt, self.eval_success = seed, 0, False
            self.cameras = self
            self.rendered, self.sent = [], []

        def update_picture(self):
            if fault == "render":
                raise RuntimeError("Illegal address")
            self.rendered.append(self.take_action_cnt)

        def get_rgb(self):
            return {"head_camera": {"rgb": np.full((4, 4, 3), int(fault != "black"), np.uint8)}}

        def get_obs(self):
            self.cameras.update_picture()
            image = self.cameras.get_rgb()["head_camera"]["rgb"]
            return {
                "vision": {name: {"color": image} for name in harness.CAMS},
                "state": {key: [self.take_action_cnt] for key in harness.STATE_KEYS},
            }

        def call(self, func_name, **kw):
            if func_name == "update_obs":
                assert kw["obs"]["vision"]["cam_head"]["color"].shape == (4, 4, 3)
                self.sent.append(self.take_action_cnt)
            else:
                return [[1.0], [1e50 if fault == "overflow" else 2.0]]

        def take_action(self, action, **kw):
            self.take_action_cnt += 1
            self.eval_success = self.seed == 2 and self.take_action_cnt == 3

        def close_env(self, **kw):
            assert self.rendered == self.sent
            assert self.sent == list(range(0, self.take_action_cnt, 2 if on_demand else 1))

        def set_instruction(self, instruction):
            self.instruction = instruction

        def get_instruction(self):
            return self.instruction

    env = Env()
    off = SimpleNamespace(
        close_policy_client=lambda *a: None,
        prepare_policy_case=lambda *a: None,
        reset_policy=lambda *a: None,
        notify_trial_end=lambda *a: None,
        safe_close_env=lambda *a, **k: None,
        is_episode_end=lambda env: env.take_action_cnt == 4,
        robotwin_obs_to_xpolicylab=lambda obs, **kw: obs,
        normalize_action_chunk=lambda chunk: chunk,
        xpolicylab_action_to_robotwin=lambda action, **kw: ([np.nan] if fault == "nan" else action, "joint"),
    )
    selected = [{"seed": s, "instruction": "lift"} for s in (1, 2)]
    return harness.rollout(
        off,
        env,
        lambda: env,
        "task",
        "demo_clean",
        {"clear_cache_freq": 5},
        {"task": "task", "task_config": "demo_clean", "selected": selected},
        out,
        "r1",
        None,
    )


def records(out, seed):
    return [json.loads(line) for line in (out / f"r1/task/seed-{seed}.jsonl").read_text().splitlines()]


def test_on_demand_preserves_non_image_streams_and_only_sends_real_frames(tmp_path):
    full = run_rollout(tmp_path / "full", False)
    sparse = run_rollout(tmp_path / "sparse", True)
    assert [r["status"] for r in sparse] == ["failed", "success"]
    for a, b in zip(full, sparse, strict=True):
        assert a["steps"] == b["steps"]
        assert a["calls"] == b["calls"] == b["records"]["img"] == 2
        assert a["records"]["img"] == a["steps"]
        for key in ("state", "act", "sim"):
            assert a["digests"][key] == b["digests"][key]
        events = records(tmp_path / "sparse", b["seed"])
        assert events[0]["device"] == "nvidia" and events[0]["on_demand"]
        assert [e["cnt"] for e in events if e["k"] == "obs" and e["img"] is not None] == [0, 2]


@pytest.mark.parametrize("on_demand", [False, True])
@pytest.mark.parametrize(
    "fault, message",
    [
        ("render", "Illegal address"),
        ("black", "black RGB"),
        ("overflow", "action chunk"),
        ("nan", "converted"),
    ],
)
def test_bad_episode_is_preserved_and_stops_before_next_seed(tmp_path, on_demand, fault, message):
    with pytest.raises(SystemExit) as exc:
        run_rollout(tmp_path, on_demand, fault)
    assert exc.value.code == 3
    end = records(tmp_path, 1)[-1]
    assert end["status"] == ("env_error" if fault == "render" else "digest_error")
    assert message in end["error"] and end["counts"]["sim"] == 0
    assert not (tmp_path / "r1/task/seed-2.jsonl").exists()
