"""Evaluate one frozen RoboTwin Pro RGB task via native NVIDIA SAPIEN."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import pro_plus
from .common import git, read, require, sha, write
from .pro_backend import NATIVE, select_device, simulator
from .protocol import HARNESS_DIR, PRECHECK, PROFILE, V3_LIST

V1_TREE = "3cc1c6914dfdb7df755c0fda53e7ab6247d90c4f"
PRO_TREE = "676de0bd3a4845ae5e8ad72e5a9aec5663a1914e"
V6 = "c030c9515ba334dd8dbdefc04dd9aba1d7b6597e9cb305812320afedbf21c1b0"
HARNESS = {
    "evaldet_client.py": "73dbf2d5f77c1094e1738c6865ae123e7b73ec48a00311e8c94ed6f2d78b9bc5",
    "evident.py": "0cbfec25ac5802ddc6d4af9cb0d352cd4d6b3dda664928a8b11137e3920cd707",
}
P02 = "P02-curobo-reduction-fix"


class SinglePerturbation(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error("Choose exactly one --perturbation per rollout")
        setattr(namespace, self.dest, values)


def arguments(p, *, devices=("auto", "nvidia")):
    p.add_argument("--root", type=Path, required=True, help="Patched RoboTwin checkout")
    p.add_argument(
        "--precheck", type=Path, default=PRECHECK, help="Frozen list directory (default: packaged v3list50)"
    )
    p.add_argument("--task", required=True)
    p.add_argument("--out", type=Path, required=True, help="A new directory per run")
    p.add_argument("--xpl", type=Path, required=True, help="XPolicyLab root")
    p.add_argument("--ckpt-name", type=Path, required=True, help="Checkpoint parent directory")
    p.add_argument(
        "--checkpoint-kind",
        choices=("own", "official"),
        default="own",
        help="Declared origin of the checkpoint",
    )
    p.add_argument("--step", type=int, default=29999)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--device", choices=devices, default=devices[0])
    p.add_argument("--sim-python", default=os.environ.get("MP_ROBOTWIN_SIM_PYTHON"))
    p.add_argument(
        "--perturbation",
        choices=tuple(pro_plus.SWITCHES),
        action=SinglePerturbation,
        help="Enable one Plus category on the 42-patch tree and v3list50",
    )
    p.add_argument("--on-demand", action="store_true", help="Pi_05 only: render at policy requests")
    p.add_argument("--limit", type=int, help="Smoke only: run the first N entries in fixed order")
    p.add_argument(
        "--dry-run", action="store_true", help="Check devices and files without running simulation"
    )


def profile_bytes(path, device, perturbation=None):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == V6, "Expected the original corrected.v6.json")
    require(device == "nvidia", "Expected an NVIDIA rollout")
    if perturbation is None:
        return data
    profile = json.loads(data)
    profile["fixes"].update(dict.fromkeys(pro_plus.SWITCHES[perturbation], True))
    version = 2 if perturbation == "robot" else 1
    profile["name"] += f".plus-{perturbation}.v{version}"
    return json.dumps(profile, indent=1).encode()


@dataclass(frozen=True)
class Adapter:
    """Bind the simulator entry point and expected profile for both execution and replay."""

    client: Path
    profile: Callable[[Path, str, str | None], bytes]


NATIVE_ADAPTER = Adapter(NATIVE / "pro_client.py", profile_bytes)


def inputs(a, device, adapter=NATIVE_ADAPTER):
    tree = a.root.resolve()
    require(re.fullmatch(r"[a-z0-9_]+", a.task), "Invalid task name")
    require(tree == Path(git(tree, "rev-parse", "--show-toplevel")).resolve(), "Wrong simulator root")
    tree_hash = git(tree, "rev-parse", "HEAD^{tree}")
    require(
        tree_hash in (V1_TREE, PRO_TREE, pro_plus.PREVIOUS_TREE, pro_plus.TREE),
        "Not a supported Pro patched tree",
    )
    if a.perturbation:
        require(
            tree_hash == pro_plus.TREE or (tree_hash == pro_plus.PREVIOUS_TREE and a.perturbation != "robot"),
            "Robot v2 requires the 42-patch tree. Other Plus modes require 41 or 42 patches.",
        )
    require(not git(tree, "status", "--porcelain"), "Simulator checkout has local changes")
    harness = HARNESS_DIR
    for file, digest in HARNESS.items():
        require(sha(harness / file) == digest, f"Frozen harness changed: {file}")
    profile = adapter.profile(PROFILE, device, a.perturbation)
    manifest, path = a.precheck.resolve() / "manifest.json", a.precheck.resolve() / a.task / "list.json"
    frozen = read(path)
    require(frozen["task"] == a.task and frozen["task_config"] == "demo_clean", "Wrong task or config")
    require(frozen["complete"] is True and frozen["selected"], "Empty or incomplete list")
    entry = read(manifest)["tasks"][a.task]
    require(entry["list_sha256"] == sha(path), "Manifest/list mismatch")
    seeds = [row["seed"] for row in frozen["selected"]]
    require(all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds), "Invalid or duplicate seed")
    if a.limit is not None:
        require(0 < a.limit <= len(seeds), "Invalid --limit")
    info = {
        "tree": tree_hash,
        "profile_sha256": hashlib.sha256(profile).hexdigest(),
        "manifest_sha256": sha(manifest),
        "list_sha256": sha(path),
        "task": a.task,
        "seeds": seeds[: a.limit],
        "smoke": a.limit is not None,
        "checkpoint_kind": a.checkpoint_kind,
        "on_demand": a.on_demand,
        "device": device,
        "harness": HARNESS,
        "client_sha256": sha(adapter.client),
    }
    if a.precheck.resolve() == PRECHECK.resolve():
        require(info["manifest_sha256"] == V3_LIST, "Packaged v3list50 manifest changed")
    if a.perturbation:
        require(info["manifest_sha256"] == V3_LIST, "Plus requires frozen v3list50")
        info["perturbation"] = a.perturbation
        pro_plus.preflight(info, tree, frozen["selected"][: a.limit])
    return harness, profile, manifest, path, frozen, info


def check_identity(a, out, harness, manifest, path, info, env):
    """Only override older screening profiles for the known frozen v3list50 manifest."""
    check = [sys.executable, "-I", str(harness / "evident.py")]
    ident = out / "ident.json"
    known = info["manifest_sha256"] == V3_LIST
    subprocess.run(
        check
        + [
            "check",
            "--list",
            str(path),
            "--manifest",
            str(manifest),
            "--task",
            a.task,
            "--task-config",
            "demo_clean",
            "--list-label",
            "v3list50" if known else manifest.parent.parent.name,
            "--tree-name",
            a.root.resolve().name,
            "--tree-hash",
            info["tree"],
            "--fix-file",
            "profile.json",
            "--fix-sha",
            info["profile_sha256"],
            "--allow-mismatch",
            str(int(known)),
            "--out",
            str(ident),
        ],
        check=True,
    )
    subprocess.run(
        check
        + [
            "ckpt",
            "--ident",
            str(ident),
            "--record",
            env["EVALDET_CKPT_LOG"],
            "--requested-dir",
            str(a.ckpt_name.resolve()),
            "--requested-step",
            str(a.step),
            "--kind",
            a.checkpoint_kind,
        ],
        check=True,
    )
    metadata = read(ident)
    require(
        metadata["list"]["sha256"] == info["list_sha256"]
        and metadata["manifest"]["sha256"] == info["manifest_sha256"],
        "Case list or manifest changed after preflight",
    )
    checkpoint = metadata["checkpoint"]
    require(checkpoint["loaded_matches_request"] is True, "Wrong or missing server checkpoint")
    # evident.py is a historical reporting tool. Reject partial logs and mixed loads here.
    log = rows(Path(env["EVALDET_CKPT_LOG"]))
    expected = a.ckpt_name.resolve() / str(a.step)
    loads = [Path(row["realpath"]) for row in log if row["fn"] == "restore_params"]
    require(loads and all(path == expected / "params" for path in loads), "Conflicting parameter loads")
    for row in log:
        if row["fn"] == "create_trained_policy":
            require(Path(row["realpath"]) == expected, "Conflicting policy loads")
    metadata["pro_rollout"] = info
    write(out / "run-ident.json", metadata)


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def checked_calls(records, episode, case, info):
    meta, *body, end = records
    require(meta["k"] == "meta" and end["k"] == "end", "Missing episode boundaries")
    require(all(meta[k] == v for k, v in case.items()), "Wrong seed metadata")
    require(
        episode["idx"] == case["episode"] and all(episode[k] == v for k, v in case.items() if k != "episode"),
        "Wrong episode identity",
    )
    require(
        meta["list_sha256"] == info["rollout_list_sha256"]
        and meta["device"] == info["device"]
        and meta["on_demand"] == info["on_demand"],
        "Wrong rollout identity",
    )
    if episode["status"] == "unstable" and info.get("perturbation") in ("layout", "robot"):
        require(
            not body
            and episode["stage"] == "setup"
            and episode["error"]
            and episode["success"] is False
            and episode["steps"] == episode["calls"] == 0
            and all(end[k] == episode[k] for k in ("status", "stage", "success", "steps", "calls", "error")),
            "Invalid unstable setup record",
        )
        return []
    require(
        episode["status"] in ("success", "failed")
        and not episode["error"]
        and episode["success"] is (episode["status"] == "success")
        and all(end[k] == episode[k] for k in ("status", "success", "steps", "calls", "error")),
        "Invalid episode result",
    )
    require(episode["steps"] > 0 and episode["calls"] > 0, "Missing actions")
    requests = []
    events = iter(body)
    for t in range(episode["steps"]):
        obs = next(events, {})
        require(obs.get("k") == "obs" and obs["o"] == obs["cnt"] == t, "Missing observation")
        # Pro v1 Pi_05 always returns 50 actions. Only the last chunk may be cut short.
        if t % 50 == 0:
            req = next(events, {})
            require(
                req.get("k") == "call"
                and req["cnt"] == req["o"] == t
                and obs["img"]
                and req["img"] == obs["img"]
                and req["state_sha"] == obs["state_sha"],
                "Request has no matching observation",
            )
            requests.append(req)
        else:
            require(bool(obs["img"]) != info["on_demand"], "Unexpected render cadence")
        step = next(events, {})
        require(step.get("k") == "step" and step["t"] == t + 1, "Missing action step")
    require(next(events, None) is None and len(requests) == episode["calls"], "Wrong event count")
    return requests


def server_files(a, env, out):
    names = ("EVALDET_CASE_FILE", "EVALDET_CKPT_LOG", "EVALDET_INFER_LOG")
    for k in names:
        require(env.get(k) and Path(env[k]).is_absolute(), f"Set the server's absolute path for {k}")
    case, ckpt, log = (Path(env[k]) for k in names)
    require(len({p.resolve() for p in (case, ckpt, log)}) == 3, "Server paths overlap")
    require(not os.path.lexists(case) and case.parent.is_dir(), "Use a fresh case file")
    protected = (a.root, a.precheck, a.ckpt_name, a.xpl, out)
    require(
        not any(case.resolve().is_relative_to(d.resolve()) for d in protected),
        "Case file must be outside frozen inputs and rollout output",
    )
    require(
        not log.is_symlink() and (not log.exists() or (log.is_file() and log.stat().st_size == 0)),
        "Use a fresh server inference log",
    )
    return log


def verify(out, info, log, entries=None):
    """A zero exit code alone is insufficient. Pair each request with the policy server."""
    directory = out / "a1" / info["task"]
    episodes = rows(directory / "episodes.jsonl")
    require([e["seed"] for e in episodes] == info["seeds"], "Incomplete or reordered episode coverage")
    plus = info.get("perturbation")
    unstable = sum(e["status"] == "unstable" for e in episodes)
    if plus or entries is not None:
        require(entries and len(entries) == len(episodes), "Incomplete frozen case coverage")
    if plus:
        stream = iter(rows(out / "plus.jsonl"))
    server = iter(
        [] if plus in ("layout", "robot") and unstable == len(episodes) and not log.exists() else rows(log)
    )
    calls = 0
    for i, episode in enumerate(episodes):
        case = dict(
            task=info["task"], task_config="demo_clean", seed=episode["seed"], episode=i, **{"pass": "a1"}
        )
        records = rows(directory / f"seed-{episode['seed']}.jsonl")
        requests = checked_calls(records, episode, case, info)
        if entries is not None:
            require(
                entries[i]["seed"] == episode["seed"]
                and records[0]["instruction"] == entries[i]["instruction"],
                "Wrong frozen seed or source prompt",
            )
        prompt = (
            pro_plus.check_episode(stream, info, episode, records, entries[i])
            if plus
            else hashlib.sha256(records[0]["instruction"].encode()).hexdigest()
        )
        for j, request in enumerate(requests):
            reply = next(server, None)
            require(
                reply and reply["case"] == case and reply["call"] == j == request["c"],
                "Missing or misordered server inference",
            )
            images = {k[7:]: v for k, v in reply["inputs"].items() if k.startswith("images/")}
            require(
                set(images) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
                and images == request["sent"],
                "Camera input mismatch",
            )
            require(
                reply["mode"] == "explicit"
                and reply["noise_key"] == f"{case['task']}:demo_clean:{case['seed']}:{j}:pi05-noise-v1"
                and reply["noise_shape"] == [50, 32]
                and re.fullmatch("[0-9a-f]{64}", reply.get("noise_sha") or "")
                and reply["inputs"]["prompt"] == "s:" + prompt
                and reply["out_shape"] == request["act_shape"] == [50, 14]
                and reply["inputs"]["state"] == request["state_sha"]
                and reply["out_sha"] == request["act_sha"],
                "Policy state, noise or action mismatch",
            )
            calls += 1
    require(next(server, None) is None, "Unexpected extra inference")
    summary = {"ok": True, "episodes": len(episodes), "inferences": calls, "quality_accepted": False}
    if plus:
        require(next(stream, None) is None, "Unexpected extra Plus record")
        summary.update(
            perturbation=plus,
            unstable=unstable,
            evaluated=len(episodes) - unstable,
            successes=sum(e["success"] for e in episodes),
            plus_sha256=sha(out / "plus.jsonl"),
        )
    return summary


def launch(a):
    device, probes = select_device(a.device, os.environ)
    launcher, env, details = simulator(device, a.sim_python, os.environ)
    return execute(a, device, probes, launcher, env, details, launcher, NATIVE_ADAPTER)


def execute(a, device, probes, launcher, env, details, sim_python, adapter):
    """Run one task after the backend checks its device and constructs an isolated environment."""
    harness, profile, manifest, path, frozen, info = inputs(a, device, adapter)
    out = a.out.resolve()
    require(
        not out.exists() and not out.is_relative_to(a.root.resolve()), "Use a fresh output outside the tree"
    )
    require(a.xpl.is_dir() and 0 < a.port < 65536, "Check --xpl and --port")
    info.update(drivers=probes, runtime=details, launcher=launcher, sim_python=sim_python)
    print("PRO_PLAN", json.dumps(info, sort_keys=True), flush=True)
    if a.dry_run:
        return
    log = server_files(a, env, out)
    out.mkdir(parents=True)
    (out / "profile.json").write_bytes(profile)
    if a.limit is not None:
        frozen["selected"] = frozen["selected"][: a.limit]
        path_used = out / "smoke-list.json"
        write(path_used, frozen)
    else:
        path_used = path
    info["rollout_list_sha256"] = sha(path_used)
    write(out / "plan.json", info)
    check_identity(a, out, harness, manifest, path, info, env)
    env.update(MP_ROBOTWIN_FIX_PROFILE=str(out / "profile.json"), XPOLICYLAB_ROOT=str(a.xpl.resolve()))
    argv = [launcher, "-u", str(adapter.client), "--device", device, "--harness", str(harness)]
    env.pop("MP_PLUS_RECORD", None)
    if a.perturbation:
        env["MP_PLUS_RECORD"] = str(out / "plus.jsonl")
        argv += ["--perturbation", a.perturbation]
    if a.on_demand:
        argv.append("--on-demand")
    argv += [
        "rollout",
        "--root",
        str(a.root.resolve()),
        "--task",
        a.task,
        "--task-config",
        "demo_clean",
        "--out",
        str(out),
        "--pass",
        "a1",
        "--list",
        str(path_used),
        "--host",
        a.host,
        "--port",
        str(a.port),
        "--xpl",
        str(a.xpl.resolve()),
        "--ckpt-name",
        str(a.ckpt_name.resolve()),
        "--ident",
        str(out / "run-ident.json"),
    ]
    result = subprocess.run(argv, cwd=a.root.resolve(), env=env)
    require(result.returncode == 0, f"Simulator exited with {result.returncode}")
    summary = verify(out, info, log, frozen["selected"])
    write(out / "verified.json", summary)
    print("PRO_VERIFIED", json.dumps(summary), flush=True)


def run(a):
    try:
        launch(a)
        return 0
    except (ValueError, KeyError, IndexError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Pro rollout failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    sys.exit(run(parser.parse_args()))
