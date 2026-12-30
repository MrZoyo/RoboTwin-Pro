"""CPU checks for routing, pinned inputs, and failures at both sides of the RPC boundary."""

import argparse
import json
import sys

import pytest

from robotwin_pro import pro_backend as backend
from robotwin_pro import pro_rollout as pro
from robotwin_pro.common import read, sha, write
from robotwin_pro.protocol import PRECHECK, PROFILE


@pytest.mark.parametrize("names", [["NVIDIA L20Y"], ["NVIDIA H100 80GB HBM3"], ["Tesla V100", "NVIDIA A100"]])
def test_auto_and_explicit_device(monkeypatch, names):
    monkeypatch.setattr(backend, "probe", lambda: [{"names": names}])
    for request in ("auto", "nvidia"):
        assert backend.select_device(request, {})[0] == "nvidia"
    with pytest.raises(ValueError, match="Requested"):
        backend.select_device("cpu", {})


@pytest.mark.parametrize(
    "names,env",
    [
        ([], {}),
        (["NVIDIA H100", "unknown"], {}),
        (["unknown"], {}),
        (["NVIDIA L20Y"], {"CUDA_VISIBLE_DEVICES": ""}),
        (["NVIDIA L20Y"], {"CUDA_VISIBLE_DEVICES": "-1"}),
    ],
)
def test_no_fallback(monkeypatch, names, env):
    monkeypatch.setattr(backend, "probe", lambda: [{"names": names}])
    with pytest.raises(ValueError):
        backend.select_device("auto", env)


def test_native_environment_isolated(tmp_path):
    (tmp_path / "MP_OVERLAY.json").write_text("{}")
    parent = {
        "MP_CUROBO_OVERLAY": str(tmp_path),
        "VK_ICD_FILENAMES": "nvidia_icd.json",
        "CUDA_VISIBLE_DEVICES": "2",
        "PYTHONPATH": "old",
    }
    py, env, details = backend.simulator("nvidia", sys.executable, parent)
    assert py == sys.executable and details["renderer"] == "sapien-native"
    assert env["CUDA_VISIBLE_DEVICES"] == "2" and env["VK_ICD_FILENAMES"] == "nvidia_icd.json"
    assert "PYTHONPATH" not in env and parent["PYTHONPATH"] == "old"
    assert details["overlay_marker_sha256"] == sha(tmp_path / "MP_OVERLAY.json")
    with pytest.raises(ValueError, match="NVIDIA"):
        backend.simulator("cpu", sys.executable, parent)
    with pytest.raises(ValueError, match="MP_CUROBO_OVERLAY"):
        backend.simulator("nvidia", sys.executable, {})


@pytest.mark.parametrize(
    "key,value",
    [
        ("VK_ICD_FILENAMES", "nvidia_icd.json:/share/lvp_icd.x86_64.json"),
        ("VK_DRIVER_FILES", "swiftshader_icd.json"),
        ("VK_ADD_DRIVER_FILES", "/tools/Lavapipe.json"),
        ("VK_INSTANCE_LAYERS", "VK_LAYER_fake_semfd"),
    ],
)
def test_no_emulated_vulkan_driver(key, value):
    with pytest.raises(ValueError, match="Vulkan"):
        backend.simulator("nvidia", sys.executable, {key: value})


def test_rollout_pins_corrected_profile():
    assert pro.profile_bytes(PROFILE, "nvidia") == PROFILE.read_bytes()
    assert read(PROFILE)["fixes"][pro.P02] is True
    assert sha(PROFILE) == pro.V6
    with pytest.raises(ValueError, match="NVIDIA"):
        pro.profile_bytes(PROFILE, "cpu")


def test_dry_run_and_identity_checks(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    pro.arguments(parser)
    tree = tmp_path / "patched"
    tree.mkdir()
    out = tmp_path / "run"
    pre = tmp_path / "precheck"
    path = pre / "stamp_seal/list.json"
    write(
        path,
        dict(
            task="stamp_seal",
            task_config="demo_clean",
            complete=True,
            source=dict(robotwin_tree=pro.V1_TREE, fix_profile_sha256=pro.V6),
            selected=[dict(seed=i, instruction="stamp") for i in [3, 7]],
        ),
    )
    write(pre / "manifest.json", dict(tasks={"stamp_seal": dict(list_sha256=sha(path))}))
    args = parser.parse_args(
        [
            "--root",
            str(tree),
            "--precheck",
            str(pre),
            "--out",
            str(out),
            "--xpl",
            str(tree),
            "--task",
            "stamp_seal",
            "--checkpoint-kind",
            "official",
            "--ckpt-name",
            str(tree),
            "--port",
            "18100",
            "--limit",
            "1",
            "--dry-run",
        ]
    )
    monkeypatch.setattr(
        pro,
        "git",
        lambda root, *cmd: {"--show-toplevel": str(tree), "HEAD^{tree}": pro.V1_TREE, "--porcelain": ""}[
            cmd[-1]
        ],
    )
    monkeypatch.setattr(pro, "select_device", lambda *a: ("nvidia", []))
    monkeypatch.setattr(pro, "simulator", lambda *a: (sys.executable, {}, {}))
    assert pro.run(args) == 0 and not out.exists()
    harness, _, manifest, _, _, info = pro.inputs(args, "nvidia")
    assert info["seeds"] == [3] and info["smoke"]
    out.mkdir()
    assert pro.run(args) == 1
    log = tmp_path / "ckpt"
    log.write_text(json.dumps({"fn": "restore_params", "realpath": str(tree / "29999/params")}))
    pro.check_identity(args, out, harness, manifest, path, info, {"EVALDET_CKPT_LOG": str(log)})
    ident = read(out / "run-ident.json")
    assert ident["verdict"] == "ok" and ident["checkpoint"]["loaded_matches_request"]
    assert ident["pro_rollout"]["device"] == "nvidia"
    assert ident["checkpoint"]["kind"] == ident["pro_rollout"]["checkpoint_kind"] == "official"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Manifest"):
        pro.inputs(args, "nvidia")


def test_shared_server_paths_are_fresh_and_distinct(tmp_path):
    a = argparse.Namespace(
        root=tmp_path / "tree",
        precheck=tmp_path / "precheck",
        ckpt_name=tmp_path / "weights",
        xpl=tmp_path / "xpl",
    )
    a.precheck.mkdir()
    out, case = tmp_path / "rollout", tmp_path / "case"
    env = dict(
        EVALDET_CASE_FILE=str(case),
        EVALDET_CKPT_LOG=str(tmp_path / "ckpt"),
        EVALDET_INFER_LOG=str(tmp_path / "infer"),
    )
    assert pro.server_files(a, env, out) == tmp_path / "infer"
    case.write_text("preserve")
    for path in (case, a.precheck / "input", tmp_path / "infer", tmp_path / "ckpt"):
        with pytest.raises(ValueError):
            pro.server_files(a, dict(env, EVALDET_CASE_FILE=str(path)), out)
    assert case.read_text() == "preserve"


@pytest.mark.parametrize(
    "error", ["none", "identity", "result", "missing", "camera", "noise", "action", "extra", "prompt"]
)
def test_verify_rejects_bad_rpc_evidence(tmp_path, error):
    info = dict(
        task="stamp_seal", seeds=[100000], rollout_list_sha256="list", device="nvidia", on_demand=True
    )
    case = {"task": info["task"], "task_config": "demo_clean", "seed": 100000, "pass": "a1", "episode": 0}
    meta = dict(case, k="meta", list_sha256="list", device="nvidia", on_demand=True, instruction="stamp")
    result = dict(success=True, status="success", error=None, steps=1, calls=1)
    episode = {k: v for k, v in case.items() if k != "episode"}
    episode.update(result, idx=0)
    images = {"cam_high": "high", "cam_left_wrist": "left", "cam_right_wrist": "right"}
    obs = dict(k="obs", o=0, cnt=0, state_sha="state", img={"cam_head": "head"})
    call = dict(obs, k="call", c=0, sent=images, act_shape=[50, 14], act_sha="act")
    events = [meta, obs, call, dict(k="step", t=1), dict(result, k="end")]
    inputs = {"images/" + k: v for k, v in images.items()}
    inputs.update(state="state", prompt="s:" + pro.hashlib.sha256(b"stamp").hexdigest())
    server = dict(
        case=case,
        call=0,
        mode="explicit",
        inputs=inputs,
        noise_key="stamp_seal:demo_clean:100000:0:pi05-noise-v1",
        noise_shape=[50, 32],
        noise_sha="a" * 64,
        out_sha="act",
        out_shape=[50, 14],
    )
    if error == "identity":
        meta["seed"] = 5
    elif error == "result":
        episode["success"] = False
    elif error == "missing":
        events.remove(obs)
    elif error == "camera":
        inputs["images/cam_high"] = "other"
    elif error == "noise":
        server["noise_key"] = "unrelated"
    elif error == "action":
        call["act_sha"] = "other"
    elif error == "prompt":
        # A mutually consistent RPC log and simulator trace must still agree with the frozen list.
        meta["instruction"] = "replace"
        inputs["prompt"] = "s:" + pro.hashlib.sha256(b"replace").hexdigest()
    directory = tmp_path / "a1/stamp_seal"
    directory.mkdir(parents=True)
    (directory / "episodes.jsonl").write_text(json.dumps(episode))
    (directory / "seed-100000.jsonl").write_text("\n".join(map(json.dumps, events)))
    log = tmp_path / "server"
    log.write_text((json.dumps(server) + "\n") * (2 if error == "extra" else 1))
    frozen = [dict(seed=100000, instruction="stamp")]
    if error == "none":
        assert pro.verify(tmp_path, info, log, frozen)["inferences"] == 1
    else:
        with pytest.raises(ValueError):
            pro.verify(tmp_path, info, log, frozen)


def test_packaged_protocol_and_identity(tmp_path, monkeypatch):
    """Check the installed manifest, never relying on a sibling data checkout."""
    parser = argparse.ArgumentParser()
    pro.arguments(parser)
    tree = tmp_path / "sim"
    tree.mkdir()
    out = tmp_path / "rollout"
    args = parser.parse_args(
        [
            "--root",
            str(tree),
            "--task",
            "stamp_seal",
            "--xpl",
            str(tree),
            "--out",
            str(out),
            "--ckpt-name",
            str(tree),
            "--port",
            "8000",
            "--perturbation",
            "language",
            "--limit",
            "2",
        ]
    )
    assert args.precheck == PRECHECK
    monkeypatch.setattr(
        pro,
        "git",
        lambda root, *cmd: {
            "--show-toplevel": str(tree),
            "HEAD^{tree}": pro.pro_plus.TREE,
            "--porcelain": "",
        }[cmd[-1]],
    )
    harness, _, manifest, path, frozen, info = pro.inputs(args, "nvidia")
    assert len(frozen["selected"]) == 50
    assert info["manifest_sha256"] == pro.V3_LIST
    assert info["switches"] == ["X14-plus-language-templated"]
    assert info["seeds"] == [r["seed"] for r in frozen["selected"][:2]]
    assert info["smoke"]
    out.mkdir()
    log = tmp_path / "ckpt"
    log.write_text(json.dumps({"fn": "restore_params", "realpath": str(tree / "29999/params")}))
    pro.check_identity(args, out, harness, manifest, path, info, {"EVALDET_CKPT_LOG": str(log)})
    ident = read(out / "run-ident.json")
    assert ident["verdict"] == "override" and ident["list_label"] == "v3list50"
    assert ident["list"]["selected"] == 50
    assert ident["manifest"]["sha256"] == pro.V3_LIST
    assert ident["list"]["sha256"] == info["list_sha256"]
    assert ident["checkpoint"]["loaded_matches_request"]
    monkeypatch.setattr(pro, "V3_LIST", "0" * 64)
    with pytest.raises(ValueError, match="manifest changed"):
        pro.inputs(args, "nvidia")
    args.perturbation = None
    with pytest.raises(ValueError, match="manifest changed"):
        pro.inputs(args, "nvidia")


def test_packaged_language_scene_coverage():
    from robotwin_pro.native import pro_language

    manifest = read(PRECHECK / "manifest.json")
    pool = read(pro_language.OVERLAY)
    assert sha(pro_language.OVERLAY) == pro_language.OVERLAY_SHA256
    assert len(manifest["tasks"]) == 50
    assert manifest["tasks"].keys() == pool["tasks"].keys()
    for task in manifest["tasks"]:
        rows = read(PRECHECK / task / "list.json")["selected"]
        assert len(rows) == 50
        for row in rows:
            assert pro_language._scene(task, row, pool["tasks"][task]) == row["info"]
