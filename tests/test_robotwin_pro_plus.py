"""Contract checks for the optional perturbation tier of pro-rollout."""

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from robotwin_pro import patchset, pro_plus, pro_rollout
from robotwin_pro.common import read
from robotwin_pro.native import pro_client
from robotwin_pro.protocol import HARNESS_DIR as HARNESS
from robotwin_pro.protocol import PROFILE


def test_repeated_category_is_invalid():
    parser = argparse.ArgumentParser()
    pro_rollout.arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--perturbation", "layout", "--perturbation", "language"])


@pytest.mark.parametrize("kind", pro_plus.SWITCHES)
def test_one_category(tmp_path, kind):
    bundle = patchset.load_bundle()
    assert bundle["manifest"]["applied_tree"] == pro_plus.TREE
    base = json.loads(pro_rollout.profile_bytes(PROFILE, "nvidia"))
    data = pro_rollout.profile_bytes(PROFILE, "nvidia", kind)
    if kind == "robot":
        assert json.loads(data)["name"].endswith(".plus-robot.v2")
    p = tmp_path / "profile.json"
    p.write_bytes(data)
    active = patchset.validate_profile(p, bundle["fix_ids"])["enabled"]
    assert {k for k in active if k.startswith("X")} == set(pro_plus.SWITCHES[kind])
    assert not any(k.startswith(("E07", "E08", "X07", "X11", "X15")) for k in active)
    assert pro_rollout.P02 in active
    assert {k: v for k, v in json.loads(data)["fixes"].items() if not k.startswith("X")} == base["fixes"]


def test_preflight_inputs(tmp_path):
    with pytest.raises(ValueError, match="scene info"):
        pro_plus.preflight({"perturbation": "language"}, tmp_path, [{"instruction": "do it"}])
    with pytest.raises(ValueError, match="layout asset"):
        pro_plus.preflight({"perturbation": "layout"}, tmp_path, [])
    images = tmp_path / "assets/background_texture/unseen"
    images.mkdir(parents=True)
    (images / "999.png").touch()
    with pytest.raises(ValueError, match="unseen"):
        pro_plus.preflight({"perturbation": "background"}, tmp_path, [])


def write(path, row):
    path.write_text(json.dumps(row) + "\n")


def unstable_episode(tmp_path, kind, **overrides):
    task = "stamp_seal"
    info = dict(
        task=task,
        seeds=[7],
        rollout_list_sha256="list",
        device="nvidia",
        on_demand=True,
        perturbation=kind,
        profile_sha256="profile",
    )
    case = dict(task=task, task_config="demo_clean", seed=7, **{"pass": "a1"})
    original = "Stamp the mat."
    meta = dict(case, episode=0, list_sha256="list", instruction=original)
    result = dict(success=False, status="unstable", error="unstable object", stage="setup", steps=0, calls=0)
    result.update(overrides)
    directory = tmp_path / "a1" / task
    directory.mkdir(parents=True)
    write(directory / "episodes.jsonl", dict(case, idx=0, **result))
    trace = directory / "seed-7.jsonl"
    harness = pro_client.load_client(HARNESS)
    pro_client.instrument(harness, "nvidia", True, kind)
    episode = harness.Episode(trace, meta)
    return episode, result, info, [dict(seed=7, instruction=original)]


def robot_start():
    draw = dict(
        left_noisy=[0.1, -0.225, -0.09, 0.1, 0.1, 0.1],
        right_noisy=[0.03] * 6,
        left_gripper_set=0.05,
        right_gripper_set=0.95,
        gripper_extreme=True,
    )
    travel = [0.00225, 0.04275]
    commands = [(x + 0.01) / 0.055 for x in travel]
    grip = dict(
        active=True,
        left_target=commands[0],
        right_target=commands[1],
        after=dict(drive_target_normalized=commands),
    )
    raw = dict(
        target=draw["left_noisy"] + commands[:1] + draw["right_noisy"] + commands[1:],
        contacts=[["fl_link2", "fl_link4"]],
        near=[["fl_base_link", "fl_link2"]],
    )
    actual = raw["target"].copy()
    actual[1:3] = [-0.19, 0.09]
    fingers = [x for x in travel for _ in range(2)]
    state = dict(target=actual, real=actual.copy(), fingers=fingers, drives=fingers.copy(), contacts=[])
    return (
        draw,
        grip,
        dict(
            active=True,
            raw=raw,
            corrected=["left"],
            shoulders=["left"],
            ready=state,
            settled=state,
            requested=[0.05, 0.95],
            applied=commands,
        ),
    )


@pytest.mark.parametrize(
    "bad",
    [
        "joint",
        "finger",
        "drive",
        "observation",
        "contact",
        "wrong_side",
        "missed_base",
        "overwrite",
        "nan",
        "near",
    ],
)
def test_robot_rejects_mismatched_physical_start(bad):
    draw, grip, physical = robot_start()
    state = physical["settled"]
    obs = state["target"].copy()
    pro_plus.check_robot(draw, grip, physical, obs)
    if bad == "joint":
        state["real"][2] += 0.02
    elif bad == "finger":
        state["fingers"][1] += 0.002
    elif bad == "drive":
        state["drives"][0] = -0.00725
    elif bad == "observation":
        obs[6] = 1
    elif bad == "contact":
        state["contacts"] = [["fr_link2", "fr_link4"]]
    elif bad == "wrong_side":
        physical["corrected"] = ["right"]
    elif bad == "missed_base":
        physical["shoulders"] = []
    elif bad == "overwrite":
        state["target"][6] = 1
    elif bad == "nan":
        state["real"][13] = float("nan")
    else:
        physical["raw"]["near"] = [["fr_link2", "fr_link4"]]
    with pytest.raises(ValueError):
        pro_plus.check_robot(draw, grip, physical, obs)


@pytest.mark.parametrize("kind", ["layout", "robot"])
def test_keep_unstable_setup_without_policy_calls(tmp_path, kind):
    episode, result, info, entries = unstable_episode(tmp_path, kind)
    episode.close(result)
    keys = pro_plus.SWITCHES[kind]
    record = dict(
        task=info["task"],
        seed=7,
        ep_num=0,
        event="final",
        reason="close_env",
        eval_mode=True,
        setup_complete=False,
        switches_on=list(keys),
        profile={"profile_sha256": "profile"},
    )
    if kind == "layout":
        record[keys[0]] = dict(rotation_frame="world_z", distractors_placed=0, distractors=[])
        record[keys[1]] = {"active": True}
    else:
        record.update(zip(keys, robot_start(), strict=True))
    write(tmp_path / "plus.jsonl", record)
    log = tmp_path / "infer.jsonl"
    summary = pro_rollout.verify(tmp_path, info, log, entries)
    assert summary["unstable"] == summary["episodes"] == 1
    assert summary["evaluated"] == summary["inferences"] == summary["successes"] == 0
    assert summary["quality_accepted"] is False
    if kind == "robot":
        for key, field in [(keys[0], "left_noisy"), (keys[0], "right_noisy"), (keys[1], "after")]:
            invalid = {**record, key: {**record[key], field: None}}
            write(tmp_path / "plus.jsonl", invalid)
            with pytest.raises(ValueError, match="Missing robot state"):
                pro_rollout.verify(tmp_path, info, log, entries)
    write(tmp_path / "plus.jsonl", record)
    write(log, {"call": 0})
    with pytest.raises(ValueError, match="Unexpected extra inference"):
        pro_rollout.verify(tmp_path, info, log, entries)
    log.write_text("")
    write(tmp_path / "plus.jsonl", dict(record, seed=8))
    with pytest.raises(ValueError, match="Plus record"):
        pro_rollout.verify(tmp_path, info, log, entries)


@pytest.mark.parametrize(
    "kind, overrides",
    [
        ("camera", {}),
        ("robot", {"stage": "rollout"}),
        ("robot", {"status": "setup_error"}),
        ("robot", {"steps": 1}),
        ("robot", {"calls": 1}),
        ("robot", {"success": True}),
        ("robot", {"error": ""}),
    ],
)
def test_reject_invalid_unstable_episode(tmp_path, kind, overrides):
    episode, result, info, entries = unstable_episode(tmp_path, kind, **overrides)
    with pytest.raises(SystemExit) as exc:
        episode.close(result)
    assert exc.value.code == 3
    log = tmp_path / "infer.jsonl"
    log.touch()
    (tmp_path / "plus.jsonl").touch()
    with pytest.raises(ValueError, match="Invalid episode result|Invalid unstable setup record"):
        pro_rollout.verify(tmp_path, info, log, entries)


@pytest.mark.parametrize("event", ["step", "call"])
def test_unstable_robot_cannot_hide_events_behind_zero_counts(tmp_path, event):
    episode, result, info, entries = unstable_episode(tmp_path, "robot")
    episode.close(result)
    trace = Path(episode.f.name)
    meta, end = trace.read_text().splitlines()
    trace.write_text("\n".join([meta, json.dumps({"k": event}), end]))
    (tmp_path / "plus.jsonl").touch()
    with pytest.raises(ValueError, match="Invalid unstable setup record"):
        pro_rollout.verify(tmp_path, info, tmp_path / "infer.jsonl", entries)


def test_language_must_reach_observations():
    task = "stamp_seal"
    pool = read(pro_plus.NATIVE / "pro_language_pool.json")
    text = "Press the seal onto the brown mat."
    entry = dict(seed=17, info={"{B}": "brown"}, instruction="Stamp the mat.")
    keys = pro_plus.SWITCHES["language"]
    rec = dict(
        task=task,
        seed=17,
        ep_num=0,
        eval_mode=True,
        setup_complete=True,
        pid=1,
        setup_index=1,
        switches_on=list(keys),
        profile={"profile_sha256": "profile"},
    )
    rec[keys[0]] = dict(
        filled=True,
        scene_info_source="frozen_list",
        pool_version=pool["version"],
        original=entry["instruction"],
        instruction=text,
        scene_info=entry["info"],
        overlay_sha256="overlay",
        file_sha256=pool["tasks"][task]["file_sha256"],
        source_file_sha256=pool["tasks"][task]["source_file_sha256"],
    )
    info = dict(
        task=task,
        seeds=[17],
        perturbation="language",
        profile_sha256="profile",
        language_pool_sha256="overlay",
    )
    records = [dict(k="meta", instruction=entry["instruction"]), dict(k="obs", prompt_sha="wrong")]

    def check():
        stream = iter([dict(rec, event="setup"), dict(rec, event="final", reason="close_env")])
        return pro_plus.check_episode(stream, info, dict(seed=17, idx=0, status="failed"), records, entry)

    with pytest.raises(ValueError, match="Observation prompt"):
        check()
    records[1]["prompt_sha"] = hashlib.sha256(text.encode()).hexdigest()
    assert check() == records[1]["prompt_sha"]
    rec[keys[0]]["filled"] = False
    with pytest.raises(ValueError, match="language perturbation"):
        check()
