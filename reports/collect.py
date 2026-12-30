"""Recheck one complete 42-patch RoboTwin Pro campaign and produce paired CSVs."""

import argparse
import csv
import hashlib
import json
import re
from collections import deque
from pathlib import Path

from scoring import FIELDS, LABELS, summarize, write_tables

from robotwin_pro import pro_plus
from robotwin_pro import pro_rollout as pro
from robotwin_pro.common import canonical, read, require, sha, write

PACKAGE = Path(pro.__file__).resolve().parent
PROFILE = PACKAGE / "profiles/corrected.v6.json"
TEXTURES = "1956dbe80d588ec4bfc1d8f8b9536c5c7b0f79b6a8941073a8cc97a965f74b49"


def check_fields(record, **expected):
    for key, value in expected.items():
        require(key in record and canonical(record[key]) == canonical(value), f"Wrong or missing {key}")


def routes(path, tasks):
    pending = {(task, condition) for task in tasks for condition in LABELS}
    result, used = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(next(reader, []) == ["task", "condition", "rollout", "server_log"], "Wrong CSV header")
        for task, condition, run, log in reader:
            key = task, condition
            require(key in pending, f"Unexpected or repeated route: {key}")
            pending.remove(key)
            require(run.strip() and log.strip(), f"Empty path: {key}")
            pair = (path.parent / run).resolve(), (path.parent / log).resolve()
            require(pair[0] != pair[1] and used.isdisjoint(pair), f"Reused output or server log: {key}")
            used.update(pair)
            result[key] = pair
    require(not pending, f"Missing {len(pending)} routes: {sorted(pending)[:3]}")
    return result


def frozen_lists(precheck):
    manifest = precheck / "manifest.json"
    require(sha(manifest) == pro.V3_LIST, "Expected the public v3list50 manifest")
    tasks = {}
    for task, item in read(manifest)["tasks"].items():
        path = precheck / task / "list.json"
        require(sha(path) == item["list_sha256"], f"List mismatch: {task}")
        listing = read(path)
        check_fields(listing, task=task, task_config="demo_clean", complete=True)
        seeds = [entry["seed"] for entry in listing["selected"]]
        require(len(set(seeds)) == len(seeds) == 50, f"Invalid seed list: {task}")
        tasks[task] = item["list_sha256"], listing["selected"]
    require(len(tasks) == 50, "Expected 50 tasks")
    return tasks


def digest(value):
    require(re.fullmatch("[0-9a-f]{64}", value), "Expected a SHA-256 digest")
    return value


def checkpoint(ckpt):
    step = ckpt["loaded_step"]
    root = Path(ckpt["requested_dir"]) / str(step)
    require(type(step) is int and step >= 0 and root.is_absolute(), "Invalid checkpoint")
    require(ckpt["kind"] in ("own", "official"), "Unknown checkpoint kind")
    check_fields(
        ckpt,
        loaded_matches_request=True,
        loaded_dir=str(root),
        requested_realpath=str(root),
        requested_step=str(step),
    )
    params, norms = ckpt["restore_params"], ckpt["norm_stats"]
    require(params and norms, "Missing parameter or normalization evidence")
    meta = digest(params[0]["meta_sha256"])
    dtype = params[0]["dtype"]
    norm = digest(norms[0]["norm_stats_sha256"])
    assets = norms[0]["realpath"]
    require(dtype and Path(assets).is_relative_to(root / "assets"), "Unexpected dtype or norm path")
    for p in params:
        check_fields(p, fn="restore_params", realpath=str(root / "params"), meta_sha256=meta, dtype=dtype)
    for n in norms:
        check_fields(n, fn="normalize.load", realpath=assets, norm_stats_sha256=norm)
    for policy in ckpt["create_trained_policy"]:
        check_fields(policy, fn="create_trained_policy", realpath=str(root))
    return dict(
        kind=ckpt["kind"],
        directory=str(root),
        step=step,
        dtype=dtype,
        meta_sha256=meta,
        norm_directory=assets,
        norm_stats_sha256=norm,
    )


def runtime(info):
    device, details = info["device"], info["runtime"]
    require(device == "nvidia" and type(info["on_demand"]) is bool, "Invalid device or cadence")
    check_fields(details, renderer="sapien-native")
    digest(details["overlay_marker_sha256"])
    names = {name for record in info["drivers"] for name in record["names"]}
    require(names and info["sim_python"] and info["launcher"], "Incomplete runtime evidence")
    pattern = r"^(?:NVIDIA|Tesla|L20Y)\b"
    require(all(re.match(pattern, name, re.I) for name in names), "Driver/device mismatch")
    return {k: info[k] for k in ("device", "on_demand", "runtime", "drivers", "launcher", "sim_python")}


def check_plan(out, info, task, condition, listing, entries, adapter=pro.NATIVE_ADAPTER):
    plus = condition != "baseline"
    check_fields(
        info,
        task=task,
        tree=pro_plus.TREE,
        manifest_sha256=pro.V3_LIST,
        list_sha256=listing,
        rollout_list_sha256=listing,
        smoke=False,
        seeds=[e["seed"] for e in entries],
        harness=pro.HARNESS,
        client_sha256=sha(adapter.client),
        profile_sha256=sha(out / "profile.json"),
    )
    require(not (out / "smoke-list.json").exists(), "Unexpected smoke list")
    require((out / "plus.jsonl").is_file() == plus, "Unexpected or missing Plus trace")
    if plus:
        check_fields(info, perturbation=condition, switches=list(pro_plus.SWITCHES[condition]))
    else:
        require("perturbation" not in info and "switches" not in info, "Not a baseline")
    expected = adapter.profile(PROFILE, info["device"], condition if plus else None)
    require((out / "profile.json").read_bytes() == expected, "Wrong profile for device or condition")
    if condition == "language":
        check_fields(
            info,
            language_pool_sha256=sha(pro.NATIVE / "pro_language_pool.json"),
            language_adapter_sha256=sha(pro.NATIVE / "pro_language.py"),
        )
    elif condition == "noise":
        check_fields(info, noise_adapter_sha256=sha(pro.NATIVE / "pro_noise.py"))
    elif condition == "background":
        check_fields(info, textures_sha256=TEXTURES)


def check_trace(path, episode, on_demand):
    """pro.verify checks the event sequence. Bind its terminal stream totals to the episode row."""
    with path.open("rb") as stream:
        meta = json.loads(stream.readline())
        end = json.loads(deque(stream, maxlen=1).pop())
    steps, calls = episode["steps"], episode["calls"]
    counts = dict(img=calls if on_demand else steps, state=steps, act=calls, sim=steps)
    check_fields(end, k="end", counts=counts, digests=episode["digests"])
    check_fields(episode, records=counts)
    require(end["digests"].keys() == counts.keys(), "Unexpected digest streams")
    for key, count in counts.items():
        value = digest(end["digests"][key])
        if not count:
            require(value == hashlib.sha256(b"").hexdigest(), "Wrong empty stream digest")
    return meta


def verify_unit(
    task, condition, out, log, listing, entries, noise, *, adapter=pro.NATIVE_ADAPTER, check_runtime=runtime
):
    info = read(out / "plan.json")
    check_plan(out, info, task, condition, listing, entries, adapter)
    ident = read(out / "run-ident.json")
    check_fields(
        ident,
        pro_rollout=info,
        task=task,
        task_config="demo_clean",
        list_label="v3list50",
        integrity=[],
        verdict="override",
        allow_mismatch=True,
    )
    check_fields(ident["list"], sha256=listing, task=task, task_config="demo_clean", selected=len(entries))
    check_fields(ident["manifest"], sha256=pro.V3_LIST, list_sha256=listing)
    check_fields(ident["eval"], tree_hash=pro_plus.TREE, fix_profile_sha256=info["profile_sha256"])
    check_fields(ident["checkpoint"], kind=info["checkpoint_kind"])
    recipe = dict(**check_runtime(info), checkpoint=checkpoint(ident["checkpoint"]))
    verified = pro.verify(out, info, log, entries)
    require(canonical(verified) == canonical(read(out / "verified.json")), "Receipt mismatch")
    if verified["inferences"]:
        for call in pro.rows(log):
            key, value = call["noise_key"], call["noise_sha"]
            require(noise.setdefault(key, value) == value, f"Policy noise changed: {key}")

    directory = out / "a1" / task
    expected = {f"seed-{e['seed']}.jsonl" for e in entries}
    require({p.name for p in directory.glob("seed-*.jsonl")} == expected, "Unexpected seed traces")
    ident_sha = sha(out / "run-ident.json")
    episodes = []
    for e, entry in zip(pro.rows(directory / "episodes.jsonl"), entries, strict=True):
        require(e["error"] is None or isinstance(e["error"], str), "Invalid episode error")
        meta = check_trace(directory / f"seed-{entry['seed']}.jsonl", e, info["on_demand"])
        check_fields(meta, instruction=entry["instruction"], ident=e["ident"])
        check_fields(
            e["ident"],
            ident_sha256=ident_sha,
            list_sha256=listing,
            eval_tree=pro_plus.TREE,
            eval_fix_sha256=info["profile_sha256"],
            ckpt_kind=recipe["checkpoint"]["kind"],
            ckpt_loaded_dir=recipe["checkpoint"]["directory"],
            ckpt_loaded_matches_request=True,
        )
        official = digest(meta["official_sha256"])
        require(recipe.setdefault("official_sha256", official) == official, "Simulator script changed")
        episodes.append(
            dict(
                condition=condition,
                task=task,
                seed=e["seed"],
                success=int(e["success"]),
                status=e["status"],
                steps=e["steps"],
                calls=e["calls"],
                error=e["error"] or "",
            )
        )
    return recipe, episodes


def collect(precheck, route_file, out, *, verify=None, provenance="NVIDIA"):
    verify = verify or verify_unit
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Use a fresh output directory")
    lists = frozen_lists(precheck)
    paths = routes(route_file, lists)
    recipe, episodes = None, []
    for task, (listing, entries) in lists.items():
        noise = {}
        for condition in LABELS:
            try:
                unit, rows = verify(task, condition, *paths[task, condition], listing, entries, noise)
                require(recipe is None or recipe == unit, "Mixed checkpoint or runtime")
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError(f"{task}/{condition}: {exc}") from exc
            recipe = unit
            episodes.extend(rows)
    data = summarize(episodes)
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Output directory changed during collection")
    from render import render

    data["labels"] = LABELS
    page = render(data, provenance=provenance).encode()
    write_tables(out, data)
    (out / "RoboTwin-Pro.html").write_bytes(page)
    write(
        out / "recipe.json",
        dict(
            **recipe,
            tree=pro_plus.TREE,
            manifest_sha256=pro.V3_LIST,
            routes_sha256=sha(route_file),
            quality_accepted=False,
            report_sha256=sha(out / "RoboTwin-Pro.html"),
            tables_sha256={k: sha(out / f"{k}.csv") for k in FIELDS},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precheck", type=Path, default=PACKAGE / "precheck")
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        collect(args.precheck, args.routes, args.out)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Verified 400 rollouts and 20,000 episodes in {args.out}")


if __name__ == "__main__":
    main()
