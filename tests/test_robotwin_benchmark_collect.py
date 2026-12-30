"""Recheck synthetic cross-process Pro records with the production verifier."""

import csv
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import pytest

from robotwin_pro import pro_plus
from robotwin_pro import pro_rollout as pro
from robotwin_pro.common import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
TASK = "stamp_seal"


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "reports"))
    import collect

    return collect


def lines(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def rollout(collector, tmp_path, monkeypatch, condition, on_demand=True):
    """A two-step control or a layout setup failure, with a real evident.py identity."""
    pre, out, log = tmp_path / "pre", tmp_path / "out", tmp_path / "infer"
    manifest, path = pre / "manifest.json", pre / TASK / "list.json"
    entries = [dict(seed=7, instruction="stamp")]
    write(path, dict(task=TASK, task_config="demo_clean", complete=True, selected=entries, source={}))
    write(manifest, {"tasks": {TASK: {"list_sha256": sha(path)}}})
    monkeypatch.setattr(pro, "V3_LIST", sha(manifest))
    out.mkdir()
    unstable = condition == "layout"
    profile = pro.profile_bytes(collector.PROFILE, "nvidia", "layout" if unstable else None)
    (out / "profile.json").write_bytes(profile)
    info = dict(
        task=TASK,
        tree=pro_plus.TREE,
        profile_sha256=sha(out / "profile.json"),
        manifest_sha256=pro.V3_LIST,
        seeds=[7],
        harness=pro.HARNESS,
        list_sha256=sha(path),
        rollout_list_sha256=sha(path),
        client_sha256=sha(pro.NATIVE / "pro_client.py"),
        smoke=False,
        checkpoint_kind="own",
        on_demand=on_demand,
        device="nvidia",
        sim_python="/sim",
        launcher="/sim",
        drivers=[dict(names=["NVIDIA L20Y"], driver=12090, library="libcuda.so.1")],
        runtime=dict(renderer="sapien-native", overlay_marker_sha256="b" * 64),
    )
    if unstable:
        keys = list(pro_plus.SWITCHES["layout"])
        info.update(perturbation=condition, switches=keys)
        lines(
            out / "plus.jsonl",
            dict(
                task=TASK,
                seed=7,
                ep_num=0,
                event="final",
                reason="close_env",
                eval_mode=True,
                setup_complete=False,
                switches_on=keys,
                profile=dict(profile_sha256=sha(out / "profile.json")),
                **{
                    keys[0]: dict(rotation_frame="world_z", distractors_placed=0, distractors=[]),
                    keys[1]: dict(active=True),
                },
            ),
        )
    write(out / "plan.json", info)
    weights = tmp_path / "weights"
    lines(
        tmp_path / "ckpt",
        dict(fn="restore_params", realpath=str(weights / "3/params"), meta_sha256="c" * 64, dtype="bf16"),
        dict(fn="normalize.load", realpath=str(weights / "3/assets/data"), norm_stats_sha256="d" * 64),
    )
    pro.check_identity(
        Namespace(root=tmp_path, task=TASK, ckpt_name=weights, checkpoint_kind="own", step=3),
        out,
        collector.PACKAGE / "harness",
        manifest,
        path,
        info,
        {"EVALDET_CKPT_LOG": str(tmp_path / "ckpt")},
    )
    ident = dict(
        ident_sha256=sha(out / "run-ident.json"),
        list_sha256=sha(path),
        eval_tree=pro_plus.TREE,
        eval_fix_sha256=info["profile_sha256"],
        ckpt_kind="own",
        ckpt_loaded_dir=str(weights / "3"),
        ckpt_loaded_matches_request=True,
    )
    case = dict(task=TASK, task_config="demo_clean", seed=7, **{"pass": "a1"})
    meta = dict(
        case,
        k="meta",
        episode=0,
        instruction="stamp",
        ident=ident,
        official_sha256="e" * 64,
        device="nvidia",
        on_demand=on_demand,
        list_sha256=sha(path),
    )
    events = []
    if unstable:
        result = dict(success=False, status="unstable", stage="setup", steps=0, calls=0, error="unstable")
    else:
        result = dict(success=True, status="success", steps=2, calls=1, error=None)
        sent = dict(cam_high="high", cam_left_wrist="left", cam_right_wrist="right")
        obs = dict(k="obs", o=0, cnt=0, img={"cam_head": "head"}, state_sha="state")
        call = dict(obs, k="call", c=0, sent=sent, act_shape=[50, 14], act_sha="act")
        second = dict(obs, cnt=1, o=1, img=None if on_demand else obs["img"])
        events = [obs, call, dict(k="step", t=1), second, dict(k="step", t=2)]
        inputs = {"images/" + k: v for k, v in sent.items()}
        inputs.update(state="state", prompt="s:" + hashlib.sha256(b"stamp").hexdigest())
        lines(
            log,
            dict(
                case=dict(case, episode=0),
                call=0,
                mode="explicit",
                inputs=inputs,
                noise_key="stamp_seal:demo_clean:7:0:pi05-noise-v1",
                noise_shape=[50, 32],
                noise_sha="a" * 64,
                out_sha="act",
                out_shape=[50, 14],
            ),
        )
    directory = out / "a1" / TASK
    counts = dict(img=1 if on_demand else 2, state=2, act=1, sim=2)
    if unstable:
        counts = dict.fromkeys(counts, 0)
    digests = {k: hashlib.sha256(k.encode() * n).hexdigest() for k, n in counts.items()}
    lines(directory / "seed-7.jsonl", meta, *events, dict(result, k="end", counts=counts, digests=digests))
    lines(
        directory / "episodes.jsonl",
        dict(case, idx=0, ident=ident, **result, records=counts, digests=digests),
    )
    write(out / "verified.json", pro.verify(out, info, log, entries))
    return TASK, condition, out, log, sha(path), entries, {}


@pytest.mark.parametrize("condition,on_demand", [("baseline", True), ("baseline", False), ("layout", True)])
def test_recheck(collector, tmp_path, monkeypatch, condition, on_demand):
    args = rollout(collector, tmp_path, monkeypatch, condition, on_demand)
    recipe, rows = collector.verify_unit(*args)
    assert recipe["checkpoint"]["step"] == 3
    assert rows[0]["status"] == ("success" if condition == "baseline" else "unstable")
    assert rows[0]["error"] == ("" if condition == "baseline" else "unstable")
    out, log = args[2:4]
    if condition == "baseline":
        args[-1].update(dict.fromkeys(args[-1], "f" * 64))
        with pytest.raises(ValueError, match="noise changed"):
            collector.verify_unit(*args)
        log.write_text("")
        with pytest.raises(ValueError, match="server inference"):
            collector.verify_unit(*args)
    else:
        (out / "verified.json").write_text("{}")
        with pytest.raises(ValueError, match="Receipt"):
            collector.verify_unit(*args)


@pytest.mark.parametrize("condition,on_demand", [("baseline", True), ("baseline", False), ("layout", True)])
def test_trace_consistency(collector, tmp_path, monkeypatch, condition, on_demand):
    args = rollout(collector, tmp_path, monkeypatch, condition, on_demand)
    directory = args[2] / "a1" / TASK
    trace, rows = directory / "seed-7.jsonl", directory / "episodes.jsonl"
    *events, end = pro.rows(trace)
    episode = read(rows)
    for field in ("sim", "img", "act", "state"):
        counts = {**end["counts"], field: 42}
        lines(rows, dict(episode, records=counts))
        with pytest.raises(ValueError, match="records"):
            collector.verify_unit(*args)
        lines(trace, *events, dict(end, counts=counts))
        with pytest.raises(ValueError, match="counts"):
            collector.verify_unit(*args)
        lines(rows, episode)
        digests = {**end["digests"], field: "a" * 64}
        lines(trace, *events, dict(end, digests=digests))
        with pytest.raises(ValueError, match="digests"):
            collector.verify_unit(*args)
        if condition == "layout":
            lines(rows, dict(episode, digests=digests))
            with pytest.raises(ValueError, match="empty stream"):
                collector.verify_unit(*args)
        lines(trace, *events, end)


def test_bad_inputs(collector, tmp_path, monkeypatch):
    task, condition, out, _, listing, entries, _ = rollout(collector, tmp_path, monkeypatch, "layout")
    plan = read(out / "plan.json")
    for bad in (
        dict(tree="0" * 40),
        dict(smoke=True),
        dict(switches=[]),
        dict(seeds=[8]),
        dict(manifest_sha256="x"),
        dict(perturbation="robot"),
        dict(profile_sha256="wrong"),
    ):
        with pytest.raises(ValueError):
            collector.check_plan(out, dict(plan, **bad), task, condition, listing, entries)
    ckpt = read(out / "run-ident.json")["checkpoint"]
    for bad in (
        dict(loaded_step=1),
        dict(norm_stats=[]),
        dict(loaded_matches_request=False),
        dict(restore_params=ckpt["restore_params"] + [dict(ckpt["restore_params"][0], meta_sha256="f" * 64)]),
    ):
        with pytest.raises(ValueError):
            collector.checkpoint(dict(ckpt, **bad))
    with pytest.raises(ValueError, match="Driver"):
        collector.runtime(dict(plan, drivers=[dict(names=["Other GPU"])]))
    with pytest.raises(ValueError, match="device"):
        collector.runtime(dict(plan, device="unknown"))
    with pytest.raises(ValueError, match="renderer"):
        collector.runtime(dict(plan, runtime=dict(renderer="other")))
    (out / "a1" / task / "seed-9.jsonl").touch()
    with pytest.raises(ValueError, match="seed traces"):
        collector.verify_unit(task, condition, out, tmp_path / "infer", listing, entries, {})


def test_campaign(collector, tmp_path, monkeypatch):
    tasks = {}
    for i in range(50):
        task = f"task_{i}"
        listing = tmp_path / task / "list.json"
        write(
            listing,
            dict(
                task=task, task_config="demo_clean", complete=True, selected=[dict(seed=s) for s in range(50)]
            ),
        )
        tasks[task] = dict(list_sha256=sha(listing))
    write(tmp_path / "manifest.json", dict(tasks=tasks))
    monkeypatch.setattr(pro, "V3_LIST", sha(tmp_path / "manifest.json"))
    path, out = tmp_path / "routes.csv", tmp_path / "report"
    header = "task,condition,rollout,server_log\n"
    rows = [f"{t},{c},{t}/{c}/rollout,{t}/{c}/infer.jsonl\n" for t in tasks for c in collector.LABELS]
    for bad in (rows[:-1], rows[:-1] + rows[:1], [rows[0].replace("/baseline/", "/noise/")] + rows[1:]):
        path.write_text(header + "".join(bad))
        with pytest.raises(ValueError):
            collector.routes(path, tasks)
    path.write_text(header + "".join(reversed(rows)))
    mixed = True

    def checked(task, condition, run, log, listing, entries, noise):
        assert run == tmp_path / task / condition / "rollout" and log == run.parent / "infer.jsonl"
        return dict(checkpoint=int(mixed and condition == "camera")), [
            dict(
                task=task,
                condition=condition,
                seed=e["seed"],
                success=0,
                status="failed",
                steps=1,
                calls=1,
                error="",
            )
            for e in entries
        ]

    monkeypatch.setattr(collector, "verify_unit", checked)
    with pytest.raises(ValueError, match="Mixed"):
        collector.collect(tmp_path, path, out)
    assert not out.exists()
    mixed = False
    collector.collect(tmp_path, path, out)
    for key, n in dict(
        by_condition=8, by_task=400, effects=350, valid_effects=7, episodes=20000, pairs=17500
    ).items():
        with (out / f"{key}.csv").open(encoding="utf-8-sig") as f:
            assert len(list(csv.DictReader(f))) == n
    assert sha(out / "RoboTwin-Pro.html") == read(out / "recipe.json")["report_sha256"]
    page = (out / "RoboTwin-Pro.html").read_text()
    assert "NVIDIA" in page and "Native SAPIEN" in page and "@@" not in page
    assert "Synthetic demo" not in page
    with pytest.raises(ValueError, match="fresh"):
        collector.collect(tmp_path, path, out)
    listing.write_text("{}")
    with pytest.raises(ValueError, match="List mismatch"):
        collector.frozen_lists(tmp_path)


def test_reject_checkpoint_origin_change(collector, tmp_path, monkeypatch):
    args = rollout(collector, tmp_path, monkeypatch, "baseline")
    ident = args[2] / "run-ident.json"
    changed = read(ident)
    changed["checkpoint"]["kind"] = "official"
    ident.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="kind"):
        collector.verify_unit(*args)
