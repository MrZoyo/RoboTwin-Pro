"""One fixed perturbation at a time for the Pro rollout."""

import hashlib
import math

from .common import read, require, sha
from .pro_backend import NATIVE

TREE = "e5607fc35615aa9bc5ccc02df0e52445025303e6"
PREVIOUS_TREE = "a82cae149b4f4f8abfb618b4a766d225b9d3fd75"
# X11 and X15 are experimental and excluded from this protocol.
SWITCHES = {
    "noise": ("X01-plus-noise", "X08-plus-noise-fix"),
    "light": ("X02-plus-light", "X10-plus-light-direction-fix"),
    "camera": ("X03-plus-camera",),
    "robot": ("X04-plus-robot-init", "X12-plus-robot-gripper-fix", "X16-plus-robot-physical"),
    "background": ("X05-plus-background", "X13-plus-background-ground-fix"),
    "layout": ("X06-plus-layout", "X09-plus-layout-yaw-fix"),
    "language": ("X14-plus-language-templated",),
}


def preflight(info, tree, entries):
    kind = info["perturbation"]
    info["switches"] = list(SWITCHES[kind])
    if kind == "background":
        images = tree / "assets/background_texture/unseen"
        require(
            {p.name for p in images.iterdir() if p.is_file()} == {f"{i}.png" for i in range(1000)},
            "Expected the 1,000 contiguous unseen textures",
        )
        listing = "".join(f"{sha(images / f'{i}.png')}  {i}.png\n" for i in range(1000))
        info["textures_sha256"] = hashlib.sha256(listing.encode()).hexdigest()
    elif kind == "layout":
        for key in ["same.json", "objaverse/list.json"]:
            require((tree / "assets/objects" / key).is_file(), f"Missing layout asset: {key}")
    elif kind == "language":
        require(all(isinstance(e.get("info"), dict) for e in entries), "Missing frozen scene info")
        info["language_pool_sha256"] = sha(NATIVE / "pro_language_pool.json")
        info["language_adapter_sha256"] = sha(NATIVE / "pro_language.py")
    elif kind == "noise":
        info["noise_adapter_sha256"] = sha(NATIVE / "pro_noise.py")


def check_record(rec, info, index, event, complete):
    require(
        rec is not None
        and rec["event"] == event
        and rec["task"] == info["task"]
        and rec["seed"] == info["seeds"][index]
        and rec["ep_num"] == index
        and rec["eval_mode"] is True
        and rec["setup_complete"] is complete
        and rec["switches_on"] == list(SWITCHES[info["perturbation"]])
        and rec["profile"]["profile_sha256"] == info["profile_sha256"],
        "Missing or inconsistent Plus record",
    )


def check_episode(stream, info, episode, records, entry):
    """Match the simulator's per-seed parameters to the frozen case and the observed prompt."""
    kind = info["perturbation"]
    keys = SWITCHES[kind]
    index = episode["idx"]
    complete = episode["status"] != "unstable"
    if complete:
        setup = next(stream, None)
        check_record(setup, info, index, "setup", True)
    final = next(stream, None)
    check_record(final, info, index, "final", complete)
    require(final["reason"] == "close_env", "Incomplete Plus episode")
    if complete:
        require(
            setup["pid"] == final["pid"] and setup["setup_index"] == final["setup_index"],
            "Unpaired Plus setup and close",
        )
    for modifier in keys[1:]:
        require(final[modifier]["active"] is True, "Missing Plus modifier")
    primary = final[keys[0]]
    prompt = entry["instruction"]
    require(records[0]["instruction"] == prompt and entry["seed"] == episode["seed"], "Wrong source prompt")
    if kind == "language":
        pool = read(NATIVE / "pro_language_pool.json")
        task_pool = pool["tasks"][info["task"]]
        actual = primary["instruction"]
        require(
            primary["filled"] is True
            and primary["scene_info_source"] == "frozen_list"
            and primary["pool_version"] == pool["version"]
            and primary["scene_info"] == entry["info"]
            and primary["original"] == prompt
            and primary["overlay_sha256"] == info["language_pool_sha256"]
            and primary["file_sha256"] == task_pool["file_sha256"]
            and primary["source_file_sha256"] == task_pool["source_file_sha256"]
            and actual.strip()
            and actual.strip().casefold() != prompt.strip().casefold()
            and "{" not in actual
            and "}" not in actual,
            "Unverified language perturbation",
        )
        prompt = actual
    elif kind == "noise":
        total = episode["steps"] + int(episode["success"])
        rendered = episode["calls"] if info["on_demand"] else total
        require(
            primary["frames"] == primary["frames_corrupted"] == rendered
            and primary["frames_skipped"] == total - rendered
            and primary["images_corrupted"] == rendered * len(primary["cameras"])
            and {"head_camera", "left_camera", "right_camera"} <= set(primary["cameras"])
            and primary["severity"] in (2, 3)
            and primary["motion_kernel"] == "directional"
            and primary["type"] == ("motion", "gaussian", "zoom", "fog", "glass")[entry["seed"] % 5],
            "Unexpected noise type or frame coverage",
        )
    elif kind == "background":
        require(
            primary["texture_type"] == "unseen" and primary["texture_file_count"] == 1000, "Wrong texture set"
        )
    elif kind == "layout":
        require(
            primary["rotation_frame"] == "world_z"
            and primary["distractors_placed"] == len(primary["distractors"]),
            "Missing layout evidence",
        )
    elif kind == "light":
        require(
            primary["l1_diffuse_tint"]
            and primary["lights"]["directional"]
            and all(light["direction"][2] < 0 for light in primary["lights"]["directional"]),
            "Invalid light",
        )
    elif kind == "camera":
        require(primary["camera"] == "head_camera" and primary["after"], "Missing camera transform")
    elif kind == "robot":
        require(
            primary["left_noisy"] and primary["right_noisy"] and final[keys[1]]["after"],
            "Missing robot state",
        )
        if complete:
            require(all(setup[key] == final[key] for key in keys), "Robot setup changed in final record")
        check_robot(primary, final[keys[1]], final[keys[2]], records[1]["state"] if complete else None)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    require(
        all(row["prompt_sha"] == digest for row in records if row["k"] == "obs"),
        "Observation prompt mismatch",
    )
    return digest


def close_vector(actual, expected, tolerance=1e-6):
    return len(actual) == len(expected) and all(
        math.isfinite(a) and abs(a - b) <= tolerance for a, b in zip(actual, expected, strict=True)
    )


def check_robot(draw, grip, physical, observed):
    """Check the trace against both the original draw and actual settled ALOHA-AgileX travel."""
    sides = ("left", "right")
    requested = [draw[side + "_gripper_set"] for side in sides]
    if draw["gripper_extreme"]:
        require(all(v in (0.05, 0.95) for v in requested), "Invalid extreme")
    else:
        require(requested == [None, None], "Unexpected gripper draw")
        requested = [1.0, 1.0]
    travel = [v * 0.045 for v in requested]
    applied = [(v + 0.01) / 0.055 for v in travel]
    require(
        physical["requested"] == requested
        and close_vector(physical["applied"], applied)
        and close_vector([grip[s + "_target"] for s in sides], applied)
        and close_vector(grip["after"]["drive_target_normalized"], applied),
        "Inconsistent gripper targets",
    )
    raw = physical["raw"]
    pairs = raw["contacts"] + raw["near"]
    expected, changed, shoulders = [], [], []
    for side, prefix, command in zip(sides, ("fl", "fr"), applied, strict=True):
        arm = list(draw[side + "_noisy"])
        require(len(arm) == 6 and all(abs(v) <= 0.225 for v in arm), "Invalid arm draw")
        expected.extend(arm + [command])
        if any([prefix + "_link2", prefix + "_link" + i] in pairs for i in ("4", "5")):
            changed.append(side)
        if arm[1] < -0.19:
            shoulders.append(side)
    require(
        close_vector(raw["target"], expected)
        and physical["corrected"] == changed
        and physical["shoulders"] == shoulders,
        "Wrong arm repair",
    )
    for side in shoulders:
        i = 1 if side == "left" else 8
        expected[i] = max(expected[i], -0.19)
    for side in changed:
        i = 2 if side == "left" else 9
        expected[i] = max(abs(expected[i]), 0.05)
    fingers = [v for v in travel for _ in range(2)]
    for phase in ("ready", "settled"):
        state = physical[phase]
        require(
            state["contacts"] == []
            and close_vector(state["target"], expected)
            and close_vector(state["drives"], fingers)
            and close_vector(state["fingers"], fingers, 0.001)
            and len(state["real"]) == 14
            and close_vector(
                [state["real"][i] for i in (6, 13)],
                [(sum(state["fingers"][start : start + 2]) / 2 + 0.01) / 0.055 for start in (0, 2)],
            )
            and all(
                abs(q - a) <= 0.01
                for i, (q, a) in enumerate(zip(state["target"], state["real"], strict=True))
                if i not in (6, 13)
            ),
            f"Invalid physical robot state at {phase}",
        )
    if observed is not None:
        require(close_vector(observed, expected), "Robot state did not reach the first observation")
