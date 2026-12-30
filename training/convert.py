"""Create a checked LeRobot v3 dataset from fresh, fixed-shard Pro collections.

Run as a standalone process. A plan uses only the standard library. The build
stage uses XPolicyLab's original conversion routine in its own environment.
"""

import argparse
import hashlib
import json
import logging
import os
import random
import subprocess
from pathlib import Path
import re
import sys
import time

ENV_DIR = "aloha_agilex"
BENCH = "demo_clean"
TASK_CONFIG = "demo_clean"
CONVERTER = "XPolicyLab/scripts/transform_lerobot_v30_format.py"
ENV_CFG = "env_cfg/aloha_agilex.yml"
STATE_KEYS = (
    "left_arm_joint_states",
    "left_ee_joint_states",
    "right_arm_joint_states",
    "right_ee_joint_states",
)


class Refused(Exception):
    pass


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(line):
    print(line[:4000], flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def episode_name(seed):
    return f"episode_{seed:07d}.hdf5"


TREE = "e5607fc35615aa9bc5ccc02df0e52445025303e6"
PROFILE = "c030c9515ba334dd8dbdefc04dd9aba1d7b6597e9cb305812320afedbf21c1b0"
XPL = "fa431ecd893ee706883e64fe5fe1464ec8cd928d"
REPO = "RoboTwin_lerobot_v30"


def check_xpl(tree):
    root = Path(tree) / "XPolicyLab"
    head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if head != XPL or subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"]
    ):
        raise Refused(f"Expected clean XPolicyLab {XPL} at {root}")


def select_carry(carry, task, target=50):
    """The dataset episodes of one carry, seeds ascending, and the carry identity. Raises Refused on any mismatch."""

    def need(cond, msg):
        if not cond:
            raise Refused(f"{task}: {msg}")

    need(os.path.isdir(carry), f"no carry {carry}")
    m = read_json(os.path.join(carry, "manifest.json"))
    ident = m.get("identity") or read_json(os.path.join(carry, "identity.json"))
    need(ident.get("task") == task, f"identity task {ident.get('task')!r}")
    need(ident.get("embodiment_dir", ENV_DIR) == ENV_DIR, f"embodiment_dir {ident.get('embodiment_dir')!r}")
    need(ident.get("task_config") == TASK_CONFIG, f"task_config {ident.get('task_config')!r}")
    sh = m.get("shards")
    need(isinstance(sh, dict), "manifest has no shards section (fixed-shard carry expected)")
    need(sh.get("decided") is True, "shards not decided")
    need(not sh.get("pending_seeds"), f"pending seeds {sh.get('pending_seeds')}")
    need(not sh.get("inflight_shards"), f"inflight shards {sh.get('inflight_shards')}")
    seeds = sh.get("dataset_seeds")
    need(
        isinstance(seeds, list) and all(type(s) is int and s >= 0 for s in seeds),
        "dataset_seeds not a list of ints",
    )
    need(
        len(seeds) == target and len(set(seeds)) == target,
        f"{len(seeds)} dataset seeds ({len(set(seeds))} distinct), want {target}",
    )
    need(sorted(seeds) == sorted(m.get("kept_seeds") or []), "dataset_seeds != kept_seeds")
    need(m.get("kept") == target, f"manifest kept={m.get('kept')}")
    trees, fixes = m.get("robotwin_trees") or [], m.get("fix_profile_sha256s") or []
    need(len(trees) == 1 and len(fixes) == 1, f"robotwin_trees={trees} fix_profile_sha256s={fixes}")
    need(trees == [TREE] and fixes == [PROFILE], "requires the locked 42-patch tree and corrected.v6")
    need(
        ident.get("shard_size") == 10 and ident.get("shard_base") == 0,
        "expected training shards of 10 from seed 0",
    )
    need(max(seeds) < 100000, "training seeds must be below the evaluation range")
    raw = os.path.join(carry, "raw", task, ENV_DIR)
    data = os.path.join(raw, "data")
    need(os.path.isdir(data), f"no {data}")
    want = {episode_name(s) for s in seeds}
    have = set(os.listdir(data))
    need(
        have == want,
        f"data dir differs from dataset_seeds: extra={sorted(have - want)[:5]} missing={sorted(want - have)[:5]}",
    )
    rows = []
    for s in sorted(seeds):
        rp = os.path.join(carry, "seeds", f"{s}.json")
        need(os.path.isfile(rp), f"no seeds/{s}.json")
        r = read_json(rp)
        need(r.get("status") == "kept", f"seed {s} status {r.get('status')!r}")
        need(r.get("seed", s) == s, f"seeds/{s}.json has seed {r.get('seed')!r}")
        rel = f"raw/{task}/{ENV_DIR}/data/{episode_name(s)}"
        need(r.get("hdf5") == rel, f"seed {s} hdf5 {r.get('hdf5')!r} != {rel}")
        path = os.path.join(carry, rel)
        need(os.path.isfile(path) and not os.path.islink(path), f"seed {s}: {rel} missing or a link")
        size = os.path.getsize(path)
        need(r.get("hdf5_bytes") == size, f"seed {s}: size {size} != recorded {r.get('hdf5_bytes')}")
        need(
            isinstance(r.get("hdf5_sha256"), str) and len(r["hdf5_sha256"]) == 64,
            f"seed {s}: no recorded hdf5_sha256",
        )
        digest = sha256(path)
        need(digest == r["hdf5_sha256"], f"seed {s}: sha256 {digest} != recorded {r['hdf5_sha256']}")
        fs = r.get("frames_saved")
        need(type(fs) is int and fs >= 2, f"seed {s}: frames_saved {fs!r}")
        ins = os.path.join(raw, "instruction", f"episode_{s:07d}.json")
        rows.append(
            dict(
                task=task,
                seed=s,
                hdf5=os.path.realpath(path),
                hdf5_rel=rel,
                hdf5_bytes=size,
                hdf5_sha256=digest,
                rows_expected=fs - 1,
                instruction_json=ins if os.path.isfile(ins) else None,
                instruction_json_sha256=sha256(ins) if os.path.isfile(ins) else None,
            )
        )
    info = dict(
        task=task,
        carry=carry,
        robotwin_tree=trees[0],
        fix_profile_sha256=fixes[0],
        robotwin_commit=ident.get("robotwin_commit"),
        xpolicylab_commit=ident.get("xpolicylab_commit"),
        shard_size=ident.get("shard_size"),
        kept=m.get("kept"),
        tried=m.get("tried"),
        by_status=m.get("by_status"),
        surplus_seeds=sh.get("surplus_seeds", sh.get("moved_aside_now")),
    )
    return rows, info


def make_plan(carries, target=50):
    if target <= 0 or not carries:
        raise Refused("Expected collections and a positive target")
    grouped = {}
    for folder in carries:
        root = Path(folder).resolve()
        name = read_json(root / "identity.json")["task"]
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in grouped:
            raise Refused(f"Invalid or duplicate task: {name}")
        grouped[name] = select_carry(str(root), name, target)
    episodes, info = [], []
    for task in sorted(grouped):
        rows, identity = grouped[task]
        for row in rows:
            row["episode_index"] = len(episodes)
            episodes.append(row)
        info.append(identity)
    return dict(order="tasks by name, seeds ascending", carries=info, target=target, episodes=episodes)


def make_stage(rows, stage):
    """<stage>/data/<BENCH>/<task>/<ENV_DIR>/data/<file> -> the source file. Returns the DATA_ROOT for the converter."""
    root = os.path.join(stage, "data")
    if os.path.exists(stage):
        raise Refused(f"stage {stage} exists")
    for r in rows:
        d = os.path.join(root, BENCH, r["task"], ENV_DIR, "data")
        os.makedirs(d, exist_ok=True)
        os.symlink(r["hdf5"], os.path.join(d, os.path.basename(r["hdf5"])))
    return root


def official_discovery(data_root, pattern):
    """The file order of transform_lerobot_v30_format.py (_discover_conversion_targets + find_input_files), re-stated for
    the selftest; build checks the order the real converter actually used."""
    import fnmatch
    from pathlib import Path

    dp, tp, ep = pattern.split(".")
    match = lambda n, p: p == "*" or fnmatch.fnmatchcase(n, p)  # noqa: E731
    out = []
    root = Path(data_root)
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        if not match(d.name, dp):
            continue
        for t in sorted(x for x in d.iterdir() if x.is_dir()):
            if not match(t.name, tp):
                continue
            for e in sorted(x for x in t.iterdir() if x.is_dir()):
                if match(e.name, ep) and (e / "data").is_dir():
                    files = sorted((e / "data").rglob("*.hdf5")) + sorted((e / "data").rglob("*.h5"))
                    seen = set()
                    for f in files:
                        if str(f.resolve()) not in seen:
                            seen.add(str(f.resolve()))
                            out.append(str(f))
    return out


def choose_prompt(instructions, task, seed, prompt_seed):
    ins = list(instructions)
    if not ins or any(not isinstance(x, str) or not x.strip() for x in ins):
        raise ValueError(f"{task} seed {seed}: no usable instruction strings")
    return random.Random(f"ftconv-prompt:{prompt_seed}:{task}:{seed}").choice(ins)


def verify_build(rows, log, chosen, meta_eps, total_episodes, total_frames):
    """episodes receipt + list of errors. log: [{path, ok, error}] in conversion order; chosen: {path: {prompt, ...}};
    meta_eps: [{episode_index, length, tasks}] of the produced dataset."""
    errors = []
    order = [x["path"] for x in log]
    if order != [r["hdf5"] for r in rows]:
        errors.append(
            f"conversion order differs from the plan (first difference at "
            f"{next((i for i, (a, b) in enumerate(zip(order, [r['hdf5'] for r in rows])) if a != b), min(len(order), len(rows)))}, "
            f"{len(order)} converted vs {len(rows)} planned)"
        )
    bad = [x for x in log if not x.get("ok")]
    if bad:
        errors.append(
            f"{len(bad)} files failed: "
            + "; ".join(f"{os.path.basename(x['path'])}: {x.get('error')}" for x in bad[:5])
        )
    if total_episodes != len(rows):
        errors.append(f"total_episodes {total_episodes} != {len(rows)}")
    want_frames = sum(r["rows_expected"] for r in rows)
    if total_frames != want_frames:
        errors.append(f"total_frames {total_frames} != {want_frames} (sum of frames_saved - 1)")
    meta = sorted(meta_eps, key=lambda e: e["episode_index"])
    if [e["episode_index"] for e in meta] != list(range(len(meta))):
        errors.append("meta episode indices are not 0..N-1")
    episodes = []
    for i, r in enumerate(rows):
        c = chosen.get(r["hdf5"]) or {}
        e = meta[i] if i < len(meta) else {}
        if e.get("length") != r["rows_expected"]:
            errors.append(
                f"episode {i} ({r['task']} seed {r['seed']}): length {e.get('length')} != {r['rows_expected']}"
            )
        if list(e.get("tasks") or []) != [c.get("prompt")]:
            errors.append(
                f"episode {i} ({r['task']} seed {r['seed']}): tasks {e.get('tasks')} != chosen {c.get('prompt')!r}"
            )
        episodes.append(
            dict(
                episode_index=i,
                task=r["task"],
                seed=r["seed"],
                prompt=c.get("prompt"),
                rows=e.get("length"),
                n_instructions=c.get("n_instructions"),
                n_instructions_distinct=c.get("n_distinct"),
                hdf5=r["hdf5"],
                hdf5_sha256=r["hdf5_sha256"],
                hdf5_bytes=r["hdf5_bytes"],
                instruction_json=r.get("instruction_json"),
                instruction_json_sha256=r.get("instruction_json_sha256"),
            )
        )
    return episodes, errors


def dataset_snapshot(root):
    """SHA-256 over relative paths, lengths and contents of the metadata files."""
    meta = os.path.join(root, "meta")
    files = []
    for d, _, fs in os.walk(meta):
        files += [os.path.join(d, f) for f in fs]
    h = hashlib.sha256()
    for p in sorted(files, key=lambda p: os.path.relpath(p, meta).split(os.sep)):
        with open(p, "rb") as f:
            content = f.read()
        h.update(f"{os.path.relpath(p, meta)}\0{len(content)}\0".encode())
        h.update(content)
    return f"sha256:{h.hexdigest()}"


def media_snapshot(root):
    digest = hashlib.sha256()
    for folder in ("data", "videos"):
        files = sorted(p for p in (Path(root) / folder).rglob("*") if p.is_file())
        if not files:
            raise Refused(f"No {folder} in {root}")
        for path in files:
            record = [path.relative_to(root).as_posix(), path.stat().st_size, sha256(path)]
            digest.update(json.dumps(record).encode() + b"\n")
    return digest.hexdigest()


def _version(dist):
    try:
        import importlib.metadata as m

        return m.version(dist)
    except Exception:
        return None


def load_converter(rt, home):
    import importlib.util

    os.environ["HF_LEROBOT_HOME"] = home  # read by lerobot.utils.constants at import
    spec = importlib.util.spec_from_file_location("xpl_transform_lerobot_v30", os.path.join(rt, CONVERTER))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if Path(mod.HF_LEROBOT_HOME).resolve() != Path(home).resolve():
        raise Refused("Converter would use a different LeRobot home")
    return mod


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        try:
            self.lines.append(record.getMessage()[:300])
        except Exception:
            pass


def cmd_build(a):
    t0 = time.time()
    plan = read_json(a.plan)
    check_xpl(a.rt)
    if _version("lerobot") != "0.4.4":
        raise Refused("Use LeRobot 0.4.4 for conversion")
    if make_plan([i["carry"] for i in plan["carries"]], plan["target"]) != plan:
        raise Refused("Collection differs from the verified plan")
    rows = plan["episodes"]
    if os.path.lexists(os.path.join(a.home, a.repo_id)):
        raise Refused(f"{a.home}/{a.repo_id} exists (the converter would delete it)")
    os.makedirs(a.receipt_dir, exist_ok=False)
    data_root = make_stage(rows, a.stage)
    pattern = f"{BENCH}.*.{ENV_DIR}"
    staged = [os.path.realpath(p) for p in official_discovery(data_root, pattern)]
    if staged != [r["hdf5"] for r in rows]:
        raise Refused("staging tree discovery order differs from the plan order")
    cap = _Capture()
    logging.getLogger().addHandler(cap)
    mod = load_converter(a.rt, a.home)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LR
    import av

    if "libsvtav1" not in av.codecs_available:
        raise Refused("PyAV needs libsvtav1")
    for name in (
        "DATA_ROOT",
        "LeRobotDataset",
        "convert_one",
        "_choose_instruction",
        "_find_instructions",
        "main",
    ):
        if not hasattr(mod, name):
            raise Refused(f"converter has no {name}: not the fa431ecd script")
    mod.DATA_ROOT = type(mod.DATA_ROOT)(data_root)

    class _Create:
        @staticmethod
        def create(**kw):
            return _LR.create(**kw, encoder_queue_maxsize=a.queue)

    mod.LeRobotDataset = _Create
    by_path = {r["hdf5"]: r for r in rows}
    log, chosen, cur = [], {}, {}
    orig_convert_one = mod.convert_one

    def convert_one(input_path, *args, **kw):
        rp = os.path.realpath(str(input_path))
        entry = dict(path=rp, ok=False, error=None, t=round(time.time() - t0, 1))
        log.append(entry)
        cur["row"] = by_path.get(rp)
        try:
            if cur["row"] is None:
                raise RuntimeError(f"{rp} is not in the plan")
            out = orig_convert_one(input_path, *args, **kw)
            entry["ok"] = True
            n = len(log)
            if n % 25 == 0 or n == len(rows):
                say(
                    f"FTCONV progress converted={n}/{len(rows)} last={cur['row']['task']}/{cur['row']['seed']} t={entry['t']}s"
                )
            return out
        except BaseException as e:
            entry["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            raise

    def choose_instruction(data):
        row = cur["row"]
        ins = mod._find_instructions(data)
        text = choose_prompt(ins, row["task"], row["seed"], a.prompt_seed)
        chosen[row["hdf5"]] = dict(prompt=text, n_instructions=len(ins), n_distinct=len(set(ins)))
        return text

    mod.convert_one, mod._choose_instruction = convert_one, choose_instruction
    argv = sys.argv
    sys.argv = [
        CONVERTER,
        pattern,
        "--repo_id",
        a.repo_id,
        "--max_episode",
        str(10**6),
        "--resolution",
        "240x320",
        "--data_type",
        "RoboDojo",
        "--data_version",
        "v1.0",
    ]
    say(
        f"FTCONV run {' '.join(sys.argv)} queue={a.queue} prompt_seed={a.prompt_seed} av={av.__version__} "
        f"libsvtav1={'libsvtav1' in av.codecs_available}"
    )
    try:
        if os.path.lexists(os.path.join(a.home, a.repo_id)):
            raise Refused("Refusing to overwrite an existing dataset")
        mod.main()
    finally:
        sys.argv = argv
    root = os.path.join(a.home, a.repo_id)
    info = read_json(os.path.join(root, "meta", "info.json"))
    import glob
    import pandas as pd

    files = sorted(glob.glob(os.path.join(root, "meta/episodes/*/*.parquet")))
    meta = (
        pd.concat([pd.read_parquet(p, columns=["episode_index", "length", "tasks"]) for p in files])
        if files
        else None
    )
    meta_eps = (
        []
        if meta is None
        else [
            dict(episode_index=int(x.episode_index), length=int(x.length), tasks=[str(t) for t in x.tasks])
            for x in meta.itertuples()
        ]
    )
    episodes, errors = verify_build(
        rows, log, chosen, meta_eps, info.get("total_episodes"), info.get("total_frames")
    )
    dropped = [x for x in cap.lines if "dropped" in x.lower() or "queue full" in x.lower()]
    if dropped:
        errors.append(f"{len(dropped)} encoder drop warnings, first: {dropped[0]}")
    write_json(
        os.path.join(a.receipt_dir, "episodes.json"),
        dict(
            repo_id=a.repo_id,
            prompt_seed=a.prompt_seed,
            prompt_rule='random.Random(f"ftconv-prompt:{prompt_seed}:{task}:{seed}").choice(HDF5 instructions)',
            order=plan["order"],
            episodes=episodes,
        ),
    )
    rt_files = {p: sha256(os.path.join(a.rt, p)) for p in (CONVERTER, ENV_CFG)}
    rec = dict(
        repo_id=a.repo_id,
        utc=now(),
        seconds=round(time.time() - t0, 1),
        ok=not errors,
        errors=errors,
        plan=os.path.realpath(a.plan),
        plan_sha256=sha256(a.plan),
        rt=a.rt,
        rt_file_sha256=rt_files,
        converter_argv=[
            CONVERTER,
            pattern,
            "--repo_id",
            a.repo_id,
            "--max_episode",
            str(10**6),
            "--resolution",
            "240x320",
            "--data_type",
            "RoboDojo",
            "--data_version",
            "v1.0",
        ],
        queue=a.queue,
        prompt_seed=a.prompt_seed,
        carries=plan["carries"],
        info={
            k: info.get(k)
            for k in (
                "codebase_version",
                "robot_type",
                "total_episodes",
                "total_frames",
                "total_tasks",
                "fps",
            )
        },
        warnings_captured=cap.lines[:50],
        encoder_drop_warnings=len(dropped),
        versions={
            m: _version(m)
            for m in ("lerobot", "av", "h5py", "opencv-python", "numpy", "torch", "pandas", "pyarrow")
        },
    )
    write_json(os.path.join(a.receipt_dir, "build.json"), rec)
    say(
        f"FTCONV build_info total_episodes={info.get('total_episodes')} total_frames={info.get('total_frames')} "
        f"total_tasks={info.get('total_tasks')} fps={info.get('fps')} drops={len(dropped)} seconds={rec['seconds']}"
    )
    for e in errors[:20]:
        say(f"FTCONV build_error {e}")
    say(f"FTCONV_BUILD repo={a.repo_id} ok={not errors} episodes={len(episodes)} receipt={a.receipt_dir}")
    return 0 if not errors else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Check all collection records and source hashes")
    plan.add_argument("--target", type=int, default=50)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("carries", nargs="+")
    build = sub.add_parser("build", help="Run the pinned XPolicyLab converter")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--rt", type=Path, required=True, help="Patched RoboTwin checkout")
    build.add_argument(
        "--out", type=Path, required=True, help="New directory for staging, dataset and receipts"
    )
    build.add_argument("--queue", type=int, default=100000)
    build.add_argument("--prompt-seed", type=int, default=0)
    a = parser.parse_args(argv)
    try:
        if a.command == "plan":
            data = make_plan(a.carries, a.target)
            with a.out.open("x") as stream:
                json.dump(data, stream, indent=2)
            print(f"{len(data['episodes'])} episodes, {len(data['carries'])} tasks")
            return 0
        if a.queue < 1:
            parser.error("--queue must be positive")
        a.rt = str(a.rt.resolve())
        a.out.mkdir(parents=True, exist_ok=False)
        out = a.out.resolve()
        a.stage, a.home, a.receipt_dir = (str(out / p) for p in ("staging", "datasets", "receipts"))
        a.repo_id = REPO
        os.makedirs(a.home)
        return cmd_build(a)
    except Refused as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
