"""survey.py: RoboTwin scene census and expert verification per seed, by runtime observation only.

Standalone script: standard library at import time; numpy, yaml, sapien and the RoboTwin modules are imported
lazily inside the functions that run in the simulator. It does not import the robotwin_pro package and does
not modify RoboTwin sources. Pinned upstream: RoboTwin-Platform/RoboTwin
ea8b21121ebb3cd201ff5b3fe361944ac94eda3f.

Run census / expert with the sim venv's Python from the RoboTwin tree root (or pass --robotwin-root):

  census  per seed: setup_demo(now_ep_num=seed, seed=seed, **args) only (no planning). Records the objects
          the task created (slot = attribute name on the task object, modelname, model_id, settled pose after
          the official stability check, side), scalar task choices set by load_actors, ArmTag attributes and
          timing.
  expert  per seed: setup_demo, then play_once(). Records plan_success, check_success(),
          planned_joints_legal(), every grasp_actor call, a compact primitive/move trace, the info play_once
          returned, timings, and success = plan_success and check_success.
  report  reads <out>/<task>/{census,expert}.jsonl and writes report.json + report.md (cells (slot,
          modelname, model_id, side): census occurrences, expert successes / attempts with Wilson 95%
          intervals). With --select "modelname=001_bottle,model_id=19" --k 10 it prints only the first k
          census seeds that contain that variant, comma separated.

Args are built by the official code: scripts/collect_data.py is imported as a module, its `run` is replaced
by a function that only captures (TASK_ENV, args), and its `main(task_name, task_config)` is called. That
reuses class_decorator, the task config and embodiment parsing (get_embodiment_config and the inline logic of
main) and the save_path derivation. The phase-1 settings of the official collection are then applied:
need_plan=True, save_data=False, render_freq=0. --embodiment re-derives the embodiment keys with the logic of
main().

Observation hooks (each returns the original result unchanged, passes arguments through and consumes no
np.random / random numbers): the actor factories in the task module's global namespace (create_actor,
rand_create_actor, create_obj, create_glb, create_sapien_urdf_obj, rand_create_sapien_urdf_obj and a few more,
whichever exist) are replaced after the module is imported and before the task object is created. On the task
instance, load_actors (to learn which attributes the task sets), grasp_actor, place_actor,
move_by_displacement, move_to_pose, close_gripper, open_gripper, back_to_origin and move are wrapped.

Rows are appended (one JSON line, flush + fsync). A rerun skips seeds that already have a row whose status is
not 'interrupted', so a preempted job resubmitted with the same arguments continues. A file whose rows were
written under another identity (task, config, embodiment, RoboTwin HEAD^{tree}, fix profile SHA-256) is
refused unless --allow-mixed. Log lines, one per seed:
  SURVEY kind=.. task=.. seed=.. status=.. ok=.. success=.. secs=.. detail=<rest of line>
and at the end:
  SURVEY_DONE kind=.. task=.. tried=.. skipped_existing=.. reason=<r>
with r one of finished, budget, sigterm, sigint, n_success, fatal, unhealthy.

Worker health rule: an exception other than UnStableError raised by setup_demo is a setup error (status
'error', stage 'setup'). Its row is held back until the next seed shows the process is healthy (then both rows
are written). If the next seed fails setup as well, the process is taken as broken (for example a failed GPU
kernel build leaves the robot without its planner): SURVEY_FATAL worker unhealthy, neither row is written (a
rerun redoes both seeds), reason=unhealthy, exit code 3. A held row is written when the run ends otherwise.
Exit codes: 0, 2 (identity conflict or the environment could not be built), 3 (unhealthy), 130, 143.

Statuses: census ok | unstable | error | timeout | interrupted; expert success | fail | unstable | error |
timeout | interrupted. 'timeout' is --seed-timeout (signal.alarm; the handler runs only when control returns
to Python, so a hang inside C/CUDA code is not interrupted: keep an outer `timeout`). 'interrupted' rows
(budget, SIGTERM, SIGINT) are written for the record and redone by the next run.

Fixed shards (--shard-size K [--shard-base B]; use this mode for anything that must be reproducible). The
scripted expert's result for a seed depends on the seeds run before it in the same process, so the process
partition is fixed: shard i = the requested seeds in [B + i*K, B + (i+1)*K), run in ascending order by one
fresh process that runs exactly that shard and exits (--shard next picks the lowest unclaimed shard).
`prepare` (once per job, before the shard processes) writes or checks <out>/<task>/shards/<kind>/shard.json
(IDENTITY_KEYS, K and B included: different values are refused, exit 2) and moves every shard claimed but
not committed (an earlier process was killed) to stale/. A shard is atomic: its rows go to parts/<i>.jsonl
and count only once the whole shard finished and the file was renamed to done/<i>.jsonl. A shard process that
stops early (SIGTERM, SIGINT, budget, unhealthy, fatal) moves its part file and claim to stale/<tag>/ itself;
`release` does the same for a process that died without doing it. Nothing is deleted. Every row carries
shard_index, shard_pos (position in the shard), shard_size, shard_base and shard_attempt. In this mode
<kind>.jsonl is written by `report` only, as the concatenation of the committed shards. A shard whose
committed or claimed seed list differs from the request is refused. Exit codes of a shard process: 0
committed, 4 no shard left to run, 6 budget (shard rolled back), others as above.
Instructions (expert; on in shard mode, else --instructions): for a seed whose expert succeeded, the
instruction of the pinned generator by the convention of native/sim.py's precheck:
generate_episode_descriptions(task, [info["info"]], 1, seed=seed), then random.Random(f"{seed}:select")
.choice() of the 'seen' list (and, the same way, of 'unseen'). A missing instruction stays null with the
reason in instruction_meta.missing; the task name is never substituted.
"""

import argparse
import functools
import hashlib
import importlib
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
import traceback

VERSION = "survey-2 2026-12-09"
KINDS = ("census", "expert")
# Actor factories looked up in the task module's globals (tasks do `from .utils import *`).
CREATORS = (
    "create_actor",
    "rand_create_actor",
    "create_obj",
    "create_glb",
    "rand_create_obj",
    "rand_create_glb",
    "create_sapien_urdf_obj",
    "rand_create_sapien_urdf_obj",
    "create_urdf_obj",
    "rand_create_urdf_obj",
    "create_box",
    "create_sphere",
    "create_cylinder",
)
# Base_Task primitives wrapped on the instance (the action producers and the executor `move`).
PRIMITIVES = (
    "grasp_actor",
    "place_actor",
    "move_by_displacement",
    "move_to_pose",
    "close_gripper",
    "open_gripper",
    "back_to_origin",
)
HOOKED = set(PRIMITIVES) | {"move", "load_actors"}
IDENTITY_KEYS = (
    "task",
    "config",
    "embodiment",
    "robotwin_tree",
    "fix_profile_sha256",
    "shard_size",
    "shard_base",
)
SHARD_KEYS = ("shard_size", "shard_base")  # never mixed, not even with --allow-mixed
# rollback reasons that count against a shard (process trouble); sigterm, sigint, timeout, budget and
# prepare (an earlier job stopped) do not
COUNTED_ROLLBACKS = ("unhealthy", "fatal", "crash")
MAX_SHARD_FAILURES = 3  # --shard next skips a shard rolled back this often for a counted reason
EXIT_NO_SHARD, EXIT_BUDGET = 4, 6
MAX_EVENTS = 400
Z95 = 1.959963984540054


# ======================================================================================= pure helpers
def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(line):
    # leading newline: upstream progress prints may end with '\r'
    print("\n" + line, flush=True)


def parse_seeds(spec):
    """'0:200' (half-open), '3,7,19', or a mix such as '0:5,10,20:22' -> ordered unique list of ints."""
    out = []
    for tok in str(spec).replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            a, b = tok.split(":", 1)
            a, b = int(a), int(b)
            if a < 0 or b <= a:
                raise ValueError(f"bad seed range {tok!r} (want a:b with 0 <= a < b)")
            out.extend(range(a, b))
        else:
            v = int(tok)
            if v < 0:
                raise ValueError(f"negative seed {tok!r}")
            out.append(v)
    seen, res = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            res.append(s)
    if not res:
        raise ValueError(f"no seeds in {spec!r}")
    return res


def read_seeds_file(path):
    """Seeds separated by whitespace or commas; '#' starts a comment; a:b ranges allowed."""
    toks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                toks.append(line.replace("\t", " ").replace(" ", ","))
    return parse_seeds(",".join(toks))


def resolve_seeds(seeds=None, seeds_file=None):
    if bool(seeds) == bool(seeds_file):
        raise ValueError("give exactly one of --seeds or --seeds-file")
    return parse_seeds(seeds) if seeds else read_seeds_file(seeds_file)


def side_of(x, eps=1e-6):
    """Robot frame: x > 0 is the right arm's half of the table."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    if abs(x) < eps:
        return "center"
    return "right" if x > 0 else "left"


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes out of n; (None, None) when n == 0."""
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def jsonable(x, depth=0):
    """JSON-safe copy: numpy scalars/arrays (duck-typed), sapien Pose-like (p, q), ArmTag, containers."""
    if depth > 8:
        return str(x)[:200]
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if hasattr(x, "dtype") and hasattr(x, "tolist"):  # numpy scalar or array
        return jsonable(x.tolist(), depth + 1)
    if isinstance(x, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v, depth + 1) for v in x]
    if type(x).__name__ == "ArmTag":
        return str(x)
    if hasattr(x, "p") and hasattr(x, "q"):
        try:
            return {"p": jsonable(list(x.p), depth + 1), "q": jsonable(list(x.q), depth + 1)}
        except Exception:
            pass
    return str(x)[:200]


def read_jsonl(path):
    """(rows, n_bad): malformed lines (e.g. a line cut by a hard kill) are counted and ignored."""
    rows, bad = [], 0
    if not os.path.exists(path):
        return rows, bad
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(r, dict) and isinstance(r.get("seed"), int):
                rows.append(r)
            else:
                bad += 1
    return rows, bad


def append_jsonl(path, row):
    """Append one line; flush + fsync. A previous partial last line is terminated first."""
    line = json.dumps(jsonable(row), sort_keys=True, separators=(",", ":"))
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(line.encode("utf-8") + b"\n")
        f.flush()
        os.fsync(f.fileno())


def latest_by_seed(rows):
    """Last row per seed that is not 'interrupted' (a resumed run redoes interrupted seeds)."""
    out = {}
    for r in rows:
        if r.get("status") != "interrupted":
            out[r["seed"]] = r
    return out


def done_seeds(rows):
    return set(latest_by_seed(rows))


def identity_conflicts(rows, ident):
    """{key: [values seen in rows that differ from ident[key]]} over IDENTITY_KEYS."""
    out = {}
    for r in rows:
        meta = r.get("meta") or {}
        for k in IDENTITY_KEYS:
            v = meta.get(k)
            if v != ident.get(k):
                vals = out.setdefault(k, [])
                if v not in vals:
                    vals.append(v)
    return out


def cell_key(actor):
    return (actor.get("slot"), actor.get("modelname"), actor.get("model_id"), actor.get("side"))


def _rate(k, n):
    lo, hi = wilson(k, n)
    return {
        "successes": k,
        "attempts": n,
        "rate": (k / n) if n else None,
        "wilson95": [lo, hi] if n else None,
    }


def first_grasp_arm(row):
    for g in row.get("grasps") or []:
        if g.get("arm_tag"):
            return g["arm_tag"]
    return "none"


def build_report(census_rows, expert_rows, task=None):
    """Aggregate census and expert rows (latest per seed) into cells and summaries."""
    cen = latest_by_seed(census_rows)
    exp = latest_by_seed(expert_rows)
    cells = {}

    def cell(k):
        if k not in cells:
            cells[k] = {
                "census_seen": 0,
                "census_unstable": 0,
                "census_ok_seeds": [],
                "exp_n": 0,
                "exp_k": 0,
                "exp_timeout": 0,
                "exp_error": 0,
                "exp_fail_seeds": [],
            }
        return cells[k]

    for s in sorted(cen):
        r = cen[s]
        for k in {cell_key(a) for a in r.get("actors") or []}:
            c = cell(k)
            c["census_seen"] += 1
            if r.get("status") == "unstable":
                c["census_unstable"] += 1
            if r.get("status") == "ok":
                c["census_ok_seeds"].append(s)
    by_slot_side, by_arm = {}, {}
    for s in sorted(exp):
        r = exp[s]
        succ = bool(r.get("success"))
        for k in {cell_key(a) for a in r.get("actors") or []}:
            c = cell(k)
            c["exp_n"] += 1
            c["exp_k"] += int(succ)
            c["exp_timeout"] += int(r.get("status") == "timeout")
            c["exp_error"] += int(r.get("status") in ("error", "unstable"))
            if not succ and len(c["exp_fail_seeds"]) < 20:
                c["exp_fail_seeds"].append(s)
        for k in {(a.get("slot"), a.get("side")) for a in r.get("actors") or []}:
            v = by_slot_side.setdefault(k, [0, 0])
            v[0] += int(succ)
            v[1] += 1
        v = by_arm.setdefault(first_grasp_arm(r), [0, 0])
        v[0] += int(succ)
        v[1] += 1
    n_exp = len(exp)
    k_exp = sum(1 for r in exp.values() if r.get("success"))
    task_rate = (k_exp / n_exp) if n_exp else None
    out_cells = []
    for k in sorted(cells, key=lambda t: tuple("" if v is None else str(v) for v in t)):
        c = cells[k]
        flags = []
        if c["exp_n"] and not c["exp_k"]:
            flags.append("zero_success")
        if c["census_seen"] and not c["exp_n"]:
            flags.append("untested")
        if c["exp_n"] >= 5 and task_rate and (c["exp_k"] / c["exp_n"]) < task_rate / 5:
            flags.append("below_fifth_of_task")
        out_cells.append(
            {
                "slot": k[0],
                "modelname": k[1],
                "model_id": k[2],
                "side": k[3],
                "census_seen": c["census_seen"],
                "census_unstable": c["census_unstable"],
                "expert": _rate(c["exp_k"], c["exp_n"]),
                "expert_timeouts": c["exp_timeout"],
                "expert_errors": c["exp_error"],
                "expert_fail_seeds_first20": c["exp_fail_seeds"],
                "flags": flags,
            }
        )
    status_c, status_e = {}, {}
    for r in cen.values():
        status_c[r.get("status")] = status_c.get(r.get("status"), 0) + 1
    for r in exp.values():
        status_e[r.get("status")] = status_e.get(r.get("status"), 0) + 1
    idents = {}
    for r in list(census_rows) + list(expert_rows):
        m = r.get("meta") or {}
        key = json.dumps({k: m.get(k) for k in IDENTITY_KEYS}, sort_keys=True)
        idents[key] = idents.get(key, 0) + 1
    return {
        "task": task,
        "version": VERSION,
        "utc": utc_now(),
        "identities": [{"identity": json.loads(k), "rows": v} for k, v in sorted(idents.items())],
        "mixed_identities": len(idents) > 1,
        "census": {"seeds": len(cen), "by_status": status_c},
        "expert": dict(_rate(k_exp, n_exp), by_status=status_e),
        "by_slot_side": [
            dict(slot=k[0], side=k[1], **_rate(*v))
            for k, v in sorted(by_slot_side.items(), key=lambda t: str(t[0]))
        ],
        "by_first_grasp_arm": [dict(arm=k, **_rate(*v)) for k, v in sorted(by_arm.items())],
        "cells": out_cells,
        "flagged": [
            c for c in out_cells if "zero_success" in c["flags"] or "below_fifth_of_task" in c["flags"]
        ],
        "notes": "cells use the latest non-interrupted row per seed; side from the settled x after "
        "setup_demo "
        "(x>0 right); an expert attempt counts once per cell the seed's actors fall into.",
    }


def _fmt_rate(d):
    if not d.get("attempts"):
        return "-"
    lo, hi = d["wilson95"]
    return f"{d['successes']}/{d['attempts']} ({d['rate']:.0%}, {lo:.2f}-{hi:.2f})"


def render_markdown(rep):
    L = [f"# RoboTwin survey: {rep.get('task')}", "", f"Generated {rep['utc']} by {rep['version']}.", ""]
    if rep["mixed_identities"]:
        L += ["**Warning: rows come from more than one identity (see below); numbers mix them.**", ""]
    for i in rep["identities"]:
        L.append(f"- identity `{json.dumps(i['identity'], sort_keys=True)}`: {i['rows']} rows")
    L += [
        "",
        "## Task",
        "",
        f"- census seeds: {rep['census']['seeds']} {json.dumps(rep['census']['by_status'], sort_keys=True)}",
        f"- expert: {_fmt_rate(rep['expert'])} {json.dumps(rep['expert']['by_status'], sort_keys=True)}",
    ]
    if rep.get("shards_committed"):
        L.append(f"- committed fixed shards: {json.dumps(rep['shards_committed'], sort_keys=True)}")
    if rep.get("instructions"):
        L.append(f"- instructions of expert successes: {json.dumps(rep['instructions'], sort_keys=True)}")
    L += [
        "",
        "## Expert by slot and side",
        "",
        "| slot | side | expert k/n (rate, Wilson 95%) |",
        "|---|---|---|",
    ]
    for r in rep["by_slot_side"]:
        L.append(f"| {r['slot']} | {r['side']} | {_fmt_rate(r)} |")
    L += ["", "## Expert by first grasp arm", "", "| arm | expert |", "|---|---|"]
    for r in rep["by_first_grasp_arm"]:
        L.append(f"| {r['arm']} | {_fmt_rate(r)} |")
    L += [
        "",
        "## Cells",
        "",
        "| slot | modelname | model_id | side | census seen | expert | timeouts | errors | flags |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in rep["cells"]:
        L.append(
            f"| {c['slot']} | {c['modelname']} | {c['model_id']} | {c['side']} | {c['census_seen']} | "
            f"{_fmt_rate(c['expert'])} | {c['expert_timeouts']} | {c['expert_errors']} | "
            f"{' '.join(c['flags'])} |"
        )
    L += ["", "## Flagged (expert 0 successes, or below a fifth of the task rate with n >= 5)", ""]
    if not rep["flagged"]:
        L.append("None.")
    for c in rep["flagged"]:
        L.append(
            f"- {c['slot']} {c['modelname']}/{c['model_id']} {c['side']}: {_fmt_rate(c['expert'])}, "
            f"failed seeds {c['expert_fail_seeds_first20']}"
        )
    L += ["", rep["notes"], ""]
    return "\n".join(L)


def parse_select(spec):
    """'modelname=001_bottle,model_id=19' -> {'modelname': '001_bottle', 'model_id': '19'}."""
    out = {}
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"bad --select item {tok!r} (want key=value)")
        k, v = tok.split("=", 1)
        k = k.strip()
        if k not in ("slot", "modelname", "model_id", "side"):
            raise ValueError(f"--select key {k!r} not in slot, modelname, model_id, side")
        out[k] = v.strip()
    if not out:
        raise ValueError("empty --select")
    return out


def select_seeds(census_rows, sel, k):
    """First k seeds (ascending) with census status ok and an actor matching every key of sel (as strings)."""
    rows = latest_by_seed(census_rows)
    out = []
    for s in sorted(rows):
        r = rows[s]
        if r.get("status") != "ok":
            continue
        if any(all(str(a.get(key)) == val for key, val in sel.items()) for a in r.get("actors") or []):
            out.append(s)
            if len(out) >= k:
                break
    return out


def actors_brief(actors, limit=8):
    parts = []
    for a in (actors or [])[:limit]:
        side = {"left": "L", "right": "R", "center": "C"}.get(a.get("side"), "?")
        parts.append(f"{a.get('slot')}={a.get('modelname')}/{a.get('model_id')}@{side}")
    if actors and len(actors) > limit:
        parts.append(f"+{len(actors) - limit}")
    return ";".join(parts) or "-"


def progress_line(kind, task, row):
    ok = row.get("ok")
    succ = row.get("success")
    detail = row.get("error_type") or ""
    if row.get("error"):
        detail += ": " + str(row["error"])
    if kind == "expert" and row.get("failure"):
        detail = (
            (detail + " " if detail else "") + "failure=" + json.dumps(row["failure"], separators=(",", ":"))
        )
    detail = (detail + " " if detail else "") + "actors=" + actors_brief(row.get("actors"))
    detail = " ".join(detail.split())[:400]
    return (
        f"SURVEY kind={kind} task={task} seed={row['seed']} status={row.get('status')} "
        f"ok={'-' if ok is None else int(bool(ok))} success={'-' if succ is None else int(bool(succ))} "
        f"secs={row.get('secs', '-')} detail={detail}"
    )


def is_setup_error(row):
    """An exception other than UnStableError raised by setup_demo (worker health rule)."""
    return row.get("status") == "error" and row.get("stage") == "setup"


def setup_error_text(row):
    return " ".join(f"{row.get('error_type')}: {row.get('error')}".split())[:200]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_info(root):
    def run(*cmd):
        try:
            p = subprocess.run(["git", "-C", root, *cmd], capture_output=True, text=True, timeout=60)
        except Exception:
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    head = run("rev-parse", "HEAD")
    tree = run("rev-parse", "HEAD^{tree}")
    st = run("status", "--porcelain", "--untracked-files=no")
    return {"robotwin_head": head, "robotwin_tree": tree, "robotwin_dirty": None if st is None else bool(st)}


def fix_profile_info():
    path = os.environ.get("MP_ROBOTWIN_FIX_PROFILE")
    sha = None
    if path and os.path.isfile(path):
        try:
            sha = sha256_file(path)
        except OSError:
            sha = None
    return {"fix_profile": path, "fix_profile_sha256": sha}


def write_json_atomic(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(obj), indent=1, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ======================================================================================= fixed shards
def shard_index(seed, size, base):
    if seed < base:
        raise ValueError(f"seed {seed} is below the shard base {base}")
    return (seed - base) // size


def plan_shards(seeds, size, base):
    """{shard index: ascending requested seeds inside [base + i*size, base + (i+1)*size)}, by index."""
    if not isinstance(size, int) or size < 1 or not isinstance(base, int) or base < 0:
        raise ValueError(f"bad shard size {size!r} or base {base!r}")
    out = {}
    for s in sorted(set(seeds)):
        out.setdefault(shard_index(s, size, base), []).append(s)
    return dict(sorted(out.items()))


def shard_mismatches(plan, done, claims):
    """{index: ...} for planned shards whose committed or claimed seed list differs from this request."""
    out = {}
    for i, seeds in plan.items():
        if i in done:
            have = sorted({r["seed"] for r in done[i]})
            if have != seeds:
                out[i] = {"committed": have, "requested": seeds}
        elif i in claims and claims[i].get("seeds") is not None and claims[i]["seeds"] != seeds:
            out[i] = {"claimed": claims[i]["seeds"], "requested": seeds}
    return out


def pick_shard(plan, done, claims, failures, want=None, max_failures=MAX_SHARD_FAILURES):
    """(index, None) of the shard to run, or (None, why): 'done', 'claimed', 'blocked' or 'not_planned'.

    want=None takes the lowest planned shard that is neither committed, claimed nor rolled back
    max_failures times for a counted reason; an explicit index ignores that cap."""
    if want is not None:
        if want not in plan:
            return None, "not_planned"
        if want in done:
            return None, "done"
        if want in claims:
            return None, "claimed"
        return want, None
    blocked = False
    for i in plan:
        if i in done or i in claims:
            continue
        if failures.get(i, 0) >= max_failures:
            blocked = True
            continue
        return i, None
    if blocked:
        return None, "blocked"
    return None, ("claimed" if any(i in claims and i not in done for i in plan) else "done")


def rollback_reason(rc):
    """Rollback reason for a shard process that exited with this code without committing."""
    return {
        143: "sigterm",
        130: "sigint",
        124: "timeout",
        EXIT_BUDGET: "budget",
        3: "unhealthy",
        2: "fatal",
    }.get(rc, "crash")


class Shards:
    """Fixed-shard bookkeeping of one (task, kind): <out>/<task>/shards/<kind>/.

    shard.json identity; claims/<i> (O_EXCL); parts/<i>.jsonl (rows of the running shard); done/<i>.jsonl
    (committed: renamed from parts/); rollbacks/<i>.jsonl (one line per rollback); stale/<tag>/ (moved, never
    deleted)."""

    SUBDIRS = ("claims", "parts", "done", "rollbacks", "stale")

    def __init__(self, task_dir, kind):
        self.root = os.path.join(task_dir, "shards", kind)

    def p(self, *a):
        return os.path.join(self.root, *a)

    def ensure(self):
        for d in self.SUBDIRS:
            os.makedirs(self.p(d), exist_ok=True)

    def identity(self):
        try:
            with open(self.p("shard.json"), encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def _indices(self, sub, suffix=""):
        d = self.p(sub)
        if not os.path.isdir(d):
            return []
        out = []
        for x in os.listdir(d):
            stem = x[: -len(suffix)] if suffix and x.endswith(suffix) else (None if suffix else x)
            if stem is not None and stem.isdigit():
                out.append(int(stem))
        return sorted(out)

    def done(self):
        return {i: read_jsonl(self.p("done", f"{i}.jsonl"))[0] for i in self._indices("done", ".jsonl")}

    def claims(self):
        out = {}
        for i in self._indices("claims"):
            try:
                with open(self.p("claims", str(i)), encoding="utf-8") as f:
                    out[i] = json.load(f)
            except (OSError, ValueError):
                out[i] = {}
        return out

    def claim(self, i, info):
        self.ensure()
        try:
            fd = os.open(self.p("claims", str(i)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(jsonable(info), sort_keys=True))
            f.flush()
            os.fsync(f.fileno())
        return True

    def part(self, i):
        return self.p("parts", f"{i}.jsonl")

    def commit(self, i):
        os.replace(self.part(i), self.p("done", f"{i}.jsonl"))

    def rollbacks(self, i):
        return read_jsonl_any(self.p("rollbacks", f"{i}.jsonl"))

    def failures(self, i):
        return sum(1 for r in self.rollbacks(i) if r.get("reason") in COUNTED_ROLLBACKS)

    def rollback(self, i, reason, job, info=None):
        """Move shard i's part file and claim to stale/<job>-shard<i>-a<attempt>-<reason>/; log the rollback.
        Never touches a committed shard."""
        if os.path.exists(self.p("done", f"{i}.jsonl")):
            return None
        claim = self.claims().get(i)
        attempt = (claim or {}).get("attempt") or len(self.rollbacks(i)) + 1
        tag = f"{job}-shard{i}-a{attempt}-{reason}"
        dst = self.p("stale", tag)
        moved = []
        for src, name in ((self.part(i), f"{i}.jsonl"), (self.p("claims", str(i)), f"claim-{i}")):
            if os.path.lexists(src):
                os.makedirs(dst, exist_ok=True)
                os.replace(src, os.path.join(dst, name))
                moved.append(name)
        entry = dict(
            info or {},
            shard=i,
            reason=reason,
            job=job,
            attempt=attempt,
            claim=claim,
            moved=moved,
            stale=os.path.relpath(dst, self.root),
            utc=utc_now(),
            host=socket.gethostname(),
            pid=os.getpid(),
        )
        self.ensure()
        append_jsonl(self.p("rollbacks", f"{i}.jsonl"), entry)
        return entry


def read_jsonl_any(path):
    """Every JSON object line of a file (no 'seed' requirement); malformed lines are skipped."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(r)
    return out


def load_rows(task_dir, kind):
    """(rows, n_bad, n_committed_shards or None): the committed shards in index order when the kind runs in
    fixed shards, else <kind>.jsonl."""
    sh = Shards(task_dir, kind)
    if sh.identity() is None:
        rows, bad = read_jsonl(os.path.join(task_dir, f"{kind}.jsonl"))
        return rows, bad, None
    done = sh.done()
    return [r for i in sorted(done) for r in done[i]], 0, len(done)


# ======================================================================================= instructions
def instruction_generator(cd, root):
    """(generate_episode_descriptions of the pinned tree, meta) or (None, meta with 'error').

    Taken from scripts/collect_data.py's namespace if it has it, else imported from description/utils as
    the official evaluation script does (the directory is appended to sys.path)."""
    fn = getattr(cd, "generate_episode_descriptions", None)
    if not callable(fn):
        d = os.path.join(root, "description", "utils")
        if d not in sys.path:
            sys.path.append(d)
        try:
            fn = getattr(
                importlib.import_module("generate_episode_instructions"), "generate_episode_descriptions"
            )
        except Exception as e:
            return None, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    mod = sys.modules.get(getattr(fn, "__module__", None) or "")
    path = getattr(mod, "__file__", None)
    sha = None
    if path and os.path.isfile(path):
        try:
            sha = sha256_file(path)
        except OSError:
            sha = None
    return fn, {"module": getattr(fn, "__module__", None), "file": path, "sha256": sha}


def _choice(seed, candidates):
    """random.Random(f"{seed}:select").choice(candidates) if it is a non-empty string, else None."""
    if not candidates:
        return None
    s = random.Random(f"{seed}:select").choice(list(candidates))
    return s if isinstance(s, str) and s.strip() else None


def episode_instruction(gen, task, info, seed):
    """Row fields instruction, instruction_unseen, instruction_meta for a seed whose expert succeeded.

    native/sim.py precheck convention: generate_episode_descriptions(task, [info["info"]], 1, seed=seed),
    then random.Random(f"{seed}:select").choice() of 'seen' (and of 'unseen' the same way). Nothing is
    substituted when the generator gives no candidate: the field stays None and 'missing' says why."""
    meta = {"n_seen": None, "n_unseen": None, "missing": None, "error": None}
    out = {"instruction": None, "instruction_unseen": None, "instruction_meta": meta}
    if not isinstance(info, dict) or "info" not in info:
        meta["missing"] = "play_once returned no info"
        return out
    try:
        d = gen(task, [info["info"]], 1, seed=seed)[0]
        seen, unseen = list(d.get("seen") or []), list(d.get("unseen") or [])
    except Exception as e:
        meta.update(missing="generator raised", error=f"{type(e).__name__}: {str(e)[:200]}")
        return out
    meta["n_seen"], meta["n_unseen"] = len(seen), len(unseen)
    out["instruction"], out["instruction_unseen"] = _choice(seed, seen), _choice(seed, unseen)
    if out["instruction"] is None:
        meta["missing"] = (
            "no seen candidate" if not seen else "chosen seen candidate is not a non-empty string"
        )
    return out


class rng_preserved:
    """Context manager: restore the global random and (if imported) numpy RNG states on exit."""

    def __enter__(self):
        self.py = random.getstate()
        np = sys.modules.get("numpy")
        self.np = (np, np.random.get_state()) if np is not None and hasattr(np, "random") else None
        return self

    def __exit__(self, *exc):
        random.setstate(self.py)
        if self.np is not None:
            self.np[0].random.set_state(self.np[1])
        return False


def instr_line(task, row):
    m = row.get("instruction_meta") or {}
    return (
        f"SURVEY_INSTR task={task} seed={row['seed']} n_seen={m.get('n_seen')} n_unseen={m.get('n_unseen')} "
        f"missing={json.dumps(m.get('missing'))} seen={json.dumps(row.get('instruction'))} "
        f"unseen={json.dumps(row.get('instruction_unseen'))}"
    )[:600]


# ======================================================================================= signals / budget
class Abort(BaseException):
    """Raised from a signal handler; BaseException so that upstream `except Exception` does not swallow it."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


STATE = {"pending": None, "alarm_kind": "timeout", "in_seed": False}


def _on_alarm(signum, frame):
    kind = STATE["alarm_kind"]
    if STATE["pending"] in ("sigterm", "sigint"):
        kind = STATE["pending"]
    if not STATE["in_seed"]:
        if kind == "budget":
            STATE["pending"] = "budget"
        return  # outside a seed body (cleanup, writing, between seeds): the loop checks STATE
    STATE["pending"] = kind
    # re-arm: upstream has bare `except:` blocks that may swallow one raise
    signal.alarm(2)
    raise Abort(kind)


def _on_term(signum, frame):
    STATE["pending"] = "sigterm" if signum == signal.SIGTERM else "sigint"
    if not STATE["in_seed"]:
        return  # the current line is finished first; the loop stops after it
    signal.alarm(2)
    raise Abort(STATE["pending"])


def install_handlers():
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)


def arm_alarm(seed_timeout, remaining):
    """Arm SIGALRM for min(seed timeout, remaining budget); returns the kind that fires first or None."""
    cands = []
    if seed_timeout:
        cands.append((float(seed_timeout), "timeout"))
    if remaining is not None:
        cands.append((max(1.0, remaining), "budget"))
    if not cands:
        return None
    secs, kind = min(cands)
    STATE["alarm_kind"] = kind
    signal.alarm(max(1, int(math.ceil(secs))))
    return kind


def disarm():
    signal.alarm(0)


# ======================================================================================= simulator side
def _pose7(obj):
    """[x, y, z, qw, qx, qy, qz] from the object's get_pose() (Actor, ArticulationActor, sapien Entity)."""
    pose = obj.get_pose()
    return [round(float(v), 6) for v in list(pose.p)[:3] + list(pose.q)[:4]]


def _is_scalar(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if type(v).__name__ == "ArmTag":
        return True
    return hasattr(v, "dtype") and getattr(v, "ndim", None) == 0


def _small(v):
    if _is_scalar(v):
        return jsonable(v if not isinstance(v, str) else v[:200])
    if isinstance(v, (list, tuple)) and len(v) <= 16 and all(_is_scalar(x) for x in v):
        return jsonable(list(v))
    if hasattr(v, "dtype") and hasattr(v, "tolist") and getattr(v, "size", 99) <= 16:
        return jsonable(v)
    return None


class Recorder:
    """Per-seed observation state. Holds object references only until end_seed()."""

    def __init__(self):
        self.task_attrs = set()  # attributes load_actors set on the task object (union over seeds)
        self.wrapped = []
        self.begin_seed()

    def begin_seed(self):
        self.created = []  # dicts with 'obj' (dropped at end_seed)
        self.events = []
        self.phase = "setup"
        self.slots = {}

    def end_seed(self):
        self.created = []
        self.events = []
        self.slots = {}

    # ---- module-level factories
    def install_creators(self, module):
        import inspect

        for name in CREATORS:
            fn = module.__dict__.get(name)
            if not callable(fn) or getattr(fn, "_survey_wrapped", False):
                continue
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                sig = None
            module.__dict__[name] = self._creator(name, fn, sig)
            self.wrapped.append(name)

    def _creator(self, name, fn, sig):
        rec = self

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            out = fn(*args, **kwargs)
            try:
                params = {}
                if sig is not None:
                    b = sig.bind(*args, **kwargs)
                    b.apply_defaults()
                    params = b.arguments
                mid = params.get("model_id", params.get("modelid"))
                rec.created.append(
                    {
                        "obj": out,
                        "fn": name,
                        "phase": rec.phase,
                        "modelname": jsonable(params.get("modelname")),
                        "model_id": jsonable(mid),
                        "name": jsonable(params.get("name")) if "name" in params else None,
                    }
                )
            except Exception:
                rec.created.append(
                    {
                        "obj": out,
                        "fn": name,
                        "phase": rec.phase,
                        "modelname": None,
                        "model_id": None,
                        "name": None,
                        "record_error": True,
                    }
                )
            return out

        wrapper._survey_wrapped = True
        return wrapper

    # ---- instance hooks
    def install_instance(self, env):
        rec = self
        orig_load = env.load_actors

        def load_actors(*a, **k):
            before = {key: id(v) for key, v in vars(env).items()}
            rec.phase = "load_actors"
            try:
                return orig_load(*a, **k)
            finally:
                rec.phase = "setup"
                for key, v in vars(env).items():
                    if key not in HOOKED and (key not in before or before[key] != id(v)):
                        rec.task_attrs.add(key)

        env.load_actors = load_actors
        for name in PRIMITIVES:
            orig = getattr(env, name, None)
            if callable(orig):
                setattr(env, name, self._primitive(env, name, orig))
        orig_move = getattr(env, "move", None)
        if callable(orig_move):

            def move(*a, **k):
                arms = [str(t[0]) for t in list(a) + list(k.values()) if isinstance(t, tuple) and t]
                try:
                    out = orig_move(*a, **k)
                except BaseException as e:
                    rec._event({"ev": "move", "arms": arms, "raised": type(e).__name__})
                    raise
                rec._event({"ev": "move", "arms": arms, "ok": bool(getattr(env, "plan_success", True))})
                return out

            env.move = move

    def _event(self, ev):
        if len(self.events) < MAX_EVENTS:
            ev["i"] = len(self.events)
            self.events.append(ev)

    def _primitive(self, env, name, orig):
        rec = self

        def hook(*a, **k):
            actor = a[0] if a else k.get("actor")
            arm = k.get("arm_tag")
            if arm is None:
                arm = (
                    a[1] if (name in ("grasp_actor", "place_actor") and len(a) > 1) else (a[0] if a else None)
                )
            ev = {
                "ev": name,
                "arm": str(arm) if arm is not None else None,
                "plan_ok_before": bool(getattr(env, "plan_success", True)),
            }
            if name in ("grasp_actor", "place_actor"):
                ev["actor_idx"] = rec.index_of(actor)
                try:
                    ev["actor_name"] = actor.get_name()
                except Exception:
                    ev["actor_name"] = None
                if name == "grasp_actor" and "contact_point_id" in k:
                    ev["contact_point_id"] = jsonable(k["contact_point_id"])
            try:
                out = orig(*a, **k)
            except BaseException as e:
                ev["raised"] = f"{type(e).__name__}: {str(e)[:160]}"
                rec._event(ev)
                raise
            ev.update(_describe_actions(out))
            rec._event(ev)
            return out

        return hook

    def index_of(self, obj):
        for i, c in enumerate(self.created):
            if c["obj"] is obj:
                return i
        return None

    # ---- read-outs (getters only)
    def bind_slots(self, env):
        ids = {id(c["obj"]): i for i, c in enumerate(self.created) if c["obj"] is not None}
        direct, contained = {}, {}
        for key in sorted(vars(env)):
            if key in HOOKED:
                continue
            v = vars(env)[key]
            if id(v) in ids:
                direct.setdefault(ids[id(v)], []).append(key)
            elif isinstance(v, (list, tuple)) and len(v) <= 1000:
                for j, x in enumerate(v):
                    if id(x) in ids:
                        contained.setdefault(ids[id(x)], []).append(f"{key}[{j}]")
            elif isinstance(v, dict) and len(v) <= 1000:
                for kk, x in v.items():
                    if id(x) in ids:
                        contained.setdefault(ids[id(x)], []).append(f"{key}[{kk}]")
        self.slots = {}
        for i in range(len(self.created)):
            names = direct.get(i, []) + contained.get(i, [])
            self.slots[i] = names

    def actors(self, env):
        self.bind_slots(env)
        out = []
        for i, c in enumerate(self.created):
            names = self.slots.get(i, [])
            a = {
                "idx": i,
                "slot": names[0] if names else None,
                "aliases": names[1:],
                "fn": c["fn"],
                "modelname": c["modelname"],
                "model_id": c["model_id"],
                "phase": c["phase"],
            }
            if c.get("name"):
                a["name"] = c["name"]
            if c["obj"] is None:
                a.update(returned_none=True, pose=None, side=None)
            else:
                try:
                    a["pose"] = _pose7(c["obj"])
                    a["side"] = side_of(a["pose"][0])
                except Exception as e:
                    a.update(pose=None, side=None, pose_error=f"{type(e).__name__}: {str(e)[:120]}")
            out.append(a)
        return out

    def end_poses(self):
        out = {}
        for i, c in enumerate(self.created):
            if c["obj"] is not None:
                try:
                    out[i] = _pose7(c["obj"])[:3]
                except Exception:
                    out[i] = None
        return out

    def markers(self, env):
        m = {}
        for key in sorted(self.task_attrs):
            if key in vars(env):
                v = _small(vars(env)[key])
                if v is not None or vars(env)[key] is None:
                    m[key] = v
        return m

    def grasps(self, actors):
        by_idx = {a["idx"]: a for a in actors or []}
        out = []
        for ev in self.events:
            if ev["ev"] != "grasp_actor":
                continue
            a = by_idx.get(ev.get("actor_idx"), {})
            out.append(
                {
                    "i": ev["i"],
                    "slot": a.get("slot"),
                    "modelname": a.get("modelname", ev.get("actor_name")),
                    "model_id": a.get("model_id"),
                    "arm_tag": ev.get("arm"),
                    "plan_ok_before": ev.get("plan_ok_before"),
                    "returned_none": ev.get("returned_none"),
                    "empty": ev.get("empty"),
                    "target_pose_none": ev.get("target_pose_none"),
                    "raised": ev.get("raised"),
                    "contact_point_id": ev.get("contact_point_id"),
                }
            )
        return out


def arm_tags(env):
    return {k: str(v) for k, v in sorted(vars(env).items()) if type(v).__name__ == "ArmTag"}


def _describe_actions(out):
    """Shape of a primitive's (arm_tag, [Action, ...]) return value, without touching anything else."""
    if out is None:
        return {"returned_none": True, "empty": True}
    if isinstance(out, tuple) and len(out) == 2:
        tag, acts = out
        d = {
            "returned_none": tag is None,
            "empty": not acts,
            "n_actions": len(acts) if acts is not None else 0,
        }
        if acts:
            d["target_pose_none"] = any(
                getattr(x, "action", None) == "move" and getattr(x, "target_pose", 0) is None for x in acts
            )
        return d
    return {"returned_none": False, "empty": None}


def failure_point(events, stage, error_type, plan_success, check_success):
    """Where the expert run went wrong, from the primitive/move trace."""
    if error_type:
        raised = [e for e in events if e.get("raised")]
        last = raised[0] if raised else (events[-1] if events else None)
        return {
            "stage": stage,
            "error_type": error_type,
            "at": None if last is None else {"i": last["i"], "ev": last["ev"], "arm": last.get("arm")},
        }
    if plan_success is False:
        prev = None
        for e in events:
            if e["ev"] == "move" and e.get("ok") is False:
                return {
                    "stage": "plan",
                    "move_i": e["i"],
                    "arms": e.get("arms"),
                    "after": None
                    if prev is None
                    else {
                        "i": prev["i"],
                        "ev": prev["ev"],
                        "arm": prev.get("arm"),
                        "actor_idx": prev.get("actor_idx"),
                    },
                }
            if e["ev"] != "move":
                prev = e
        return {"stage": "plan", "move_i": None}
    if check_success is False:
        return {"stage": "check"}
    return None


def apply_embodiment(cd, args, spec):
    """--embodiment NAME or 'LEFT,RIGHT,DIS': the same derivation as collect_data.main() (:88-118, :139)."""
    import yaml

    parts = [p.strip() for p in spec.split(",") if p.strip()]
    with open(os.path.join(cd.CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def file_of(name):
        robot_file = types[name]["file_path"]
        if robot_file is None:
            raise ValueError("missing embodiment files")
        return robot_file

    if len(parts) == 1:
        args["left_robot_file"] = args["right_robot_file"] = file_of(parts[0])
        args["dual_arm_embodied"] = True
        args.pop("embodiment_dis", None)
        args["embodiment"] = [parts[0]]
        name = parts[0]
    elif len(parts) == 3:
        args["left_robot_file"] = file_of(parts[0])
        args["right_robot_file"] = file_of(parts[1])
        args["embodiment_dis"] = float(parts[2])
        args["dual_arm_embodied"] = False
        args["embodiment"] = [parts[0], parts[1], float(parts[2])]
        name = parts[0] + "+" + parts[1]
    else:
        raise ValueError("--embodiment takes 1 or 3 comma-separated values")
    args["left_embodiment_config"] = cd.get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = cd.get_embodiment_config(args["right_robot_file"])
    args["embodiment_name"] = name


def build_env(task, config, embodiment, render_test):
    """Import the official collect_data (cwd = RoboTwin root), hook the task module, let main() build args."""
    root = os.getcwd()
    # this script's directory holds sim.py, train.py, wire.py ...: keep them from shadowing top-level imports
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != here or here == root]
    for p in (os.path.join(root, "scripts"), root):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib

    import collect_data as cd  # scripts/collect_data.py; its __main__ block does not run on import

    if render_test:
        from test_render import Sapien_TEST  # as the official __main__ (collect_data.py:296-297)

        Sapien_TEST()
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)  # as the official __main__ (collect_data.py:299-300)
    rec = Recorder()
    task_mod = importlib.import_module(f"envs.{task}")  # the module class_decorator (:61-68) will import
    rec.install_creators(task_mod)
    captured = {}

    def capture(TASK_ENV, args):
        captured["env"], captured["args"] = TASK_ENV, args

    cd.run = capture  # main() ends with run(task, args) (:150); nothing else is replaced
    cd.main(task_name=task, task_config=config)
    env, args = captured["env"], dict(captured["args"])
    if embodiment:
        apply_embodiment(cd, args, embodiment)
    # phase-1 settings of the official collection (collect_data.py:163; save_data unset -> False; render off)
    args["need_plan"] = True
    args["save_data"] = False
    args["render_freq"] = 0
    for k in ("left_joint_path", "right_joint_path"):
        args.pop(k, None)
    rec.install_instance(env)
    mp_fixes = None
    if os.path.exists(os.path.join(root, "envs", "_mp_fixes.py")):
        try:
            mp_fixes = importlib.import_module("envs._mp_fixes")
        except Exception as e:
            mp_fixes = {"import_error": f"{type(e).__name__}: {str(e)[:200]}"}
    return cd, env, args, rec, mp_fixes


def mp_fixes_record(mp_fixes):
    if mp_fixes is None:
        return None
    if isinstance(mp_fixes, dict):
        return mp_fixes
    fn = getattr(mp_fixes, "record", None)
    if not callable(fn):
        return {"error": "envs._mp_fixes has no record()"}
    try:
        return jsonable(fn())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def curobo_state(mp_fixes):
    """envs._mp_fixes.curobo_state() (which cuRobo this process uses), or None if the tree has none."""
    fn = getattr(mp_fixes, "curobo_state", None)
    if not callable(fn):
        return None
    try:
        return jsonable(fn())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def run_seed(kind, env, args, seed, rec, cd, clear_cache, seed_timeout=None, remaining=None, instr=None):
    """One seed. Every exception (and Abort from the signal handlers) becomes a row; returned without meta.
    instr = (generate_episode_descriptions, task): an expert success also gets its instruction."""
    unstable_cls = getattr(cd, "UnStableError", None)
    row = {
        "seed": seed,
        "kind": kind,
        "status": None,
        "ok": None,
        "success": None,
        "error_type": None,
        "error": None,
        "actors": [],
        "markers": {},
        "arm_tags": {},
        "timing": {},
    }
    rec.begin_seed()
    t0 = time.monotonic()
    stage = "setup"
    if STATE["pending"] == "timeout":
        STATE["pending"] = None
    STATE["in_seed"] = True  # signal handlers raise Abort only inside this try body
    try:
        arm_alarm(seed_timeout, remaining)
        env.setup_demo(now_ep_num=seed, seed=seed, **args)
        row["timing"]["setup_s"] = round(time.monotonic() - t0, 3)
        row["actors"] = rec.actors(env)
        row["markers"] = rec.markers(env)
        row["arm_tags"] = arm_tags(env)
        if kind == "census":
            row.update(status="ok", ok=True)
        else:
            stage = "play_once"
            rec.phase = "play_once"
            t1 = time.monotonic()
            info = env.play_once()
            row["timing"]["play_s"] = round(time.monotonic() - t1, 3)
            row["info"] = jsonable(info)
            stage = "check"
            t2 = time.monotonic()
            ps = bool(env.plan_success)
            try:
                cs = bool(env.check_success())
            except Exception as e:
                cs = None
                row["check_success_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            row["plan_success"], row["check_success"] = ps, cs
            if hasattr(env, "planned_joints_legal"):
                try:
                    jok, excess = env.planned_joints_legal()
                    row["planned_joints_legal"], row["joint_excess_rad"] = bool(jok), float(excess)
                except Exception as e:
                    row["planned_joints_legal"] = None
                    row["planned_joints_legal_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            else:
                row["planned_joints_legal"] = None
            row["timing"]["check_s"] = round(time.monotonic() - t2, 3)
            row["success"] = bool(ps and cs)
            # what the official phase 1 keeps (collect_data.py:179-191)
            row["collect_ok"] = bool(row["success"] and row.get("planned_joints_legal") is not False)
            if instr is not None and row["success"]:
                stage = "instruction"  # no physics or render: the generator reads JSON files, seeded
                with rng_preserved():  # whatever it draws, later seeds see the same global RNG state
                    row.update(episode_instruction(instr[0], instr[1], info, seed))
                stage = "check"
            row["arm_tags_after_play"] = arm_tags(env)
            ends = rec.end_poses()
            for a in row["actors"]:
                a["pos_end"] = ends.get(a["idx"])
            row.update(status="success" if row["success"] else "fail", ok=True)
    except Abort as e:
        STATE["in_seed"] = False
        disarm()
        if e.kind == "timeout":
            STATE["pending"] = None
            row.update(status="timeout", ok=False, error_type="Timeout", error=f"seed timeout in {stage}")
        else:
            row.update(status="interrupted", ok=False, error_type="Interrupted", error=f"{e.kind} in {stage}")
    except KeyboardInterrupt:
        STATE["in_seed"] = False
        disarm()
        STATE["pending"] = "sigint"
        row.update(status="interrupted", ok=False, error_type="Interrupted", error=f"sigint in {stage}")
    except Exception as e:
        STATE["in_seed"] = False
        disarm()
        is_unstable = (unstable_cls is not None and isinstance(e, unstable_cls)) or type(
            e
        ).__name__ == "UnStableError"
        row.update(
            status="unstable" if is_unstable else "error",
            ok=False,
            error_type=type(e).__name__,
            error=str(e)[:500],
        )
        row["unstable"] = is_unstable
        if not is_unstable:
            row["trace"] = traceback.format_exc()[-2000:]
    else:
        STATE["in_seed"] = False
        disarm()
    row["stage"] = stage
    if row["ok"] is False and not row["actors"]:
        try:  # UnStableError is raised after load_actors: the objects exist (getters only)
            row["actors"] = rec.actors(env)
            row["markers"] = rec.markers(env)
            row["arm_tags"] = arm_tags(env)
        except BaseException:
            pass
    if kind == "expert":
        events_out = list(rec.events)
        row["grasps"] = rec.grasps(row["actors"])
        row["events"] = events_out
        if row.get("plan_success") is None:
            row["plan_success_at_stop"] = jsonable(getattr(env, "plan_success", None))
        row["failure"] = failure_point(
            events_out,
            stage,
            row["error_type"] if row["ok"] is False else None,
            row.get("plan_success"),
            row.get("check_success"),
        )
    t3 = time.monotonic()
    try:
        env.close_env(clear_cache=clear_cache)  # _base_task.py:651-656
    except BaseException as e:
        row["close_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    row["timing"]["close_s"] = round(time.monotonic() - t3, 3)
    row["clear_cache"] = bool(clear_cache)
    rec.end_seed()
    row["secs"] = round(time.monotonic() - t0, 2)
    return row


def _fatal_done(a, line, skipped=0):
    say(line)
    say(f"SURVEY_DONE kind={a.cmd} task={a.task} tried=0 skipped_existing={skipped} reason=fatal")
    return 2


def claim_shard(a, sh, seeds, meta0):
    """(shard dict, 0) for the shard this process runs, or (None, exit code)."""
    ident = sh.identity()
    if ident is None:
        return None, _fatal_done(a, f"SURVEY_FATAL no {sh.p('shard.json')}: run `survey.py prepare` first")
    diff = {k: [ident.get(k), meta0.get(k)] for k in IDENTITY_KEYS if ident.get(k) != meta0.get(k)}
    if diff:
        return None, _fatal_done(
            a, f"SURVEY_FATAL identity differs from {sh.p('shard.json')}: {json.dumps(diff)[:600]}"
        )
    try:
        plan = plan_shards(seeds, a.shard_size, a.shard_base)
    except ValueError as e:
        return None, _fatal_done(a, f"SURVEY_FATAL {e}")
    for _ in range(10000):
        done, claims = sh.done(), sh.claims()
        mism = shard_mismatches(plan, done, claims)
        if mism:
            return None, _fatal_done(
                a, f"SURVEY_FATAL shards with another seed list than this request: {json.dumps(mism)[:600]}"
            )
        i, why = pick_shard(plan, done, claims, {j: sh.failures(j) for j in plan}, a.shard)
        if i is None:
            inflight = sorted(j for j in plan if j in claims and j not in done)
            say(
                f"SURVEY_SHARD_NONE kind={a.cmd} task={a.task} why={why} planned={len(plan)} "
                f"committed={sum(1 for j in plan if j in done)} inflight={inflight} want={a.shard}"
            )
            say(f"SURVEY_DONE kind={a.cmd} task={a.task} tried=0 skipped_existing=0 reason=no_shard")
            return None, EXIT_NO_SHARD
        attempt = len(sh.rollbacks(i)) + 1
        info = dict(
            job=a.job,
            worker=a.worker,
            pid=os.getpid(),
            host=socket.gethostname(),
            utc=utc_now(),
            seeds=plan[i],
            attempt=attempt,
            version=VERSION,
        )
        if sh.claim(i, info):
            break
    else:
        return None, _fatal_done(a, "SURVEY_FATAL could not claim a shard")
    if os.path.lexists(sh.part(i)):  # a part file without a claim: never counted, kept aside
        dst = sh.p("stale", f"{a.job}-w{a.worker}-shard{i}-leftover")
        os.makedirs(dst, exist_ok=True)
        os.replace(sh.part(i), os.path.join(dst, f"{i}.jsonl"))
    return dict(index=i, size=a.shard_size, base=a.shard_base, seeds=plan[i], attempt=attempt), 0


def run_loop(a, todo, path, meta0, env_parts, t_start, shard=None, instr=None, n_success=0):
    """The seed loop (shared by both modes); returns (tried, reason, held row or None)."""
    import gc

    cd, env, args, rec, mp_fixes = env_parts
    clear_every = int(args.get("clear_cache_freq") or 5)
    stop_n = getattr(a, "stop_after_n_success", None)
    tried, reason = 0, "finished"
    held = None  # a setup-error row waiting for the next seed's verdict (worker health rule)
    for seed in todo:
        if STATE["pending"] in ("sigterm", "sigint", "budget"):
            reason = STATE["pending"]
            break
        remaining = None
        if a.max_seconds:
            remaining = a.max_seconds - (time.monotonic() - t_start)
            if remaining <= 0:
                reason = "budget"
                break
        tried += 1
        reset = getattr(mp_fixes, "reset_asset_record", None)
        if callable(reset):  # record() then lists this seed's asset overrides only (its log is cumulative)
            reset()
        row = run_seed(
            a.cmd,
            env,
            args,
            seed,
            rec,
            cd,
            clear_cache=(tried % clear_every == 0),
            seed_timeout=a.seed_timeout,
            remaining=remaining,
            instr=instr,
        )
        disarm()
        row["meta"] = dict(meta0, utc=utc_now(), mp_fixes=mp_fixes_record(mp_fixes))
        if shard is not None:
            row.update(
                shard_index=shard["index"],
                shard_pos=shard["seeds"].index(seed),
                shard_size=shard["size"],
                shard_base=shard["base"],
                shard_attempt=shard["attempt"],
            )
        say(progress_line(a.cmd, a.task, row))
        if "instruction_meta" in row:
            say(instr_line(a.task, row))
        if is_setup_error(row):
            if held is not None:  # two in a row: this process is broken, not the seeds
                say(
                    f"SURVEY_FATAL worker unhealthy: 2 consecutive setup errors ({setup_error_text(held)}; "
                    f"{setup_error_text(row)}) seeds={held['seed']},{row['seed']} "
                    + (
                        "(rows not written; redone by the next run)"
                        if shard is None
                        else f"(shard {shard['index']} rolled back; redone from its first seed)"
                    )
                )
                held = None
                reason = "unhealthy"
                break
            held = row  # written once the next seed shows the process is healthy
        else:
            if held is not None:
                append_jsonl(path, held)
                held = None
            append_jsonl(path, row)  # handlers do not raise outside run_seed's try body
        if row.get("success"):
            n_success += 1
        gc.collect()
        if row["status"] == "interrupted":
            reason = STATE["pending"] or "budget"
            break
        if STATE["pending"] in ("sigterm", "sigint", "budget"):
            reason = STATE["pending"]
            break
        if stop_n and n_success >= stop_n:
            reason = "n_success"
            break
    disarm()
    return tried, reason, held


def sim_main(a):
    t_start = time.monotonic()
    install_handlers()
    out_dir = os.path.join(os.path.abspath(a.out), a.task)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{a.cmd}.jsonl")
    seeds_file = os.path.abspath(a.seeds_file) if a.seeds_file else None
    seeds = resolve_seeds(a.seeds, seeds_file)
    root = os.path.abspath(a.robotwin_root)
    os.chdir(root)  # official paths are relative to the RoboTwin root (./assets, ./env_cfg, sys.path "./")
    meta0 = {
        "version": VERSION,
        "task": a.task,
        "config": a.config,
        "embodiment": a.embodiment,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "robotwin_root": root,
    }
    meta0.update(git_info(root))
    meta0.update(fix_profile_info())
    shard_mode = bool(getattr(a, "shard_size", None))
    if shard_mode:
        meta0.update(shard_size=a.shard_size, shard_base=a.shard_base)
    rows, bad = read_jsonl(path)
    conflicts = identity_conflicts(rows, meta0)
    if conflicts and (not a.allow_mixed or set(conflicts) & set(SHARD_KEYS)):
        return _fatal_done(
            a,
            f"SURVEY_FATAL {path} has rows of another identity: {json.dumps(conflicts)[:600]} "
            f"(use another --out or --allow-mixed; shard size/base are never mixed)",
        )
    sh = Shards(out_dir, a.cmd)
    shard = None
    if shard_mode:
        shard, rc = claim_shard(a, sh, seeds, meta0)
        if shard is None:
            return rc
        todo, skipped, n_success, run_path = list(shard["seeds"]), 0, 0, sh.part(shard["index"])
        say(
            f"SURVEY_SHARD_START kind={a.cmd} task={a.task} shard={shard['index']} "
            f"seeds={todo[0]}..{todo[-1]} n={len(todo)} size={shard['size']} base={shard['base']} "
            f"attempt={shard['attempt']} job={a.job} worker={a.worker} pid={os.getpid()}"
        )
    else:
        ident = sh.identity()
        if ident is not None:
            return _fatal_done(
                a,
                f"SURVEY_FATAL {sh.root} holds fixed shards (size {ident.get('shard_size')}, base "
                f"{ident.get('shard_base')}): run with --shard-size/--shard-base or use another --out",
            )
        latest = latest_by_seed(rows)
        todo = [s for s in seeds if s not in latest]
        skipped = len(seeds) - len(todo)
        n_success = sum(1 for s in seeds if s in latest and latest[s].get("success"))
        run_path = path

    def finish(tried, reason, extra=""):
        say(
            f"SURVEY_DONE kind={a.cmd} task={a.task} tried={tried} skipped_existing={skipped} reason={reason}"
            + extra
        )

    def give_back(reason, tried=0):
        """Shard mode: move this shard's part file and claim aside (it is redone from its first seed)."""
        entry = sh.rollback(shard["index"], reason, a.job, dict(worker=a.worker, tried=tried))
        say(
            f"SURVEY_SHARD_ROLLBACK kind={a.cmd} task={a.task} shard={shard['index']} reason={reason} "
            f"tried={tried} moved={(entry or {}).get('moved')} stale={(entry or {}).get('stale')}"
        )

    shard_txt = (
        f" shard={shard['index']} shard_size={shard['size']} shard_base={shard['base']}" if shard else ""
    )
    say(
        f"SURVEY_START kind={a.cmd} task={a.task} config={a.config} seeds={len(seeds)} todo={len(todo)} "
        f"skipped_existing={skipped} bad_lines={bad} out={run_path} head={meta0['robotwin_head']} "
        f"tree={meta0['robotwin_tree']} dirty={meta0['robotwin_dirty']} fix_profile={meta0['fix_profile']} "
        f"fix_sha={meta0['fix_profile_sha256']}" + shard_txt
    )
    stop_n = getattr(a, "stop_after_n_success", None)
    if not todo:
        finish(0, "finished")
        return 0
    if stop_n and n_success >= stop_n:
        finish(0, "n_success")
        return 0
    try:
        env_parts = build_env(a.task, a.config, a.embodiment, a.render_test)
    except BaseException as e:  # includes SystemExit("No such task") from class_decorator
        say(f"SURVEY_FATAL building the environment failed: {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
        if shard:
            give_back("fatal")
        finish(0, "fatal")
        return 2
    cd, env, args, rec, mp_fixes = env_parts
    meta0["embodiment_name"] = args.get("embodiment_name")
    meta0["creators_wrapped"] = list(rec.wrapped)
    meta0["curobo"] = curobo_state(mp_fixes)  # run metadata only, not in IDENTITY_KEYS
    say(f"SURVEY_CUROBO task={a.task} state={json.dumps(meta0['curobo'], sort_keys=True)}")
    clear_every = int(args.get("clear_cache_freq") or 5)
    say(
        f"SURVEY_ENV task={a.task} embodiment={args.get('embodiment_name')} wrapped={','.join(rec.wrapped)} "
        f"mp_fixes={'absent' if mp_fixes is None else 'present'} clear_cache_freq={clear_every}"
    )
    instr = None
    if a.cmd == "expert" and (shard_mode or getattr(a, "instructions", False)):
        gen, gmeta = instruction_generator(cd, root)
        meta0["instruction_generator"] = gmeta  # run metadata, not identity
        say(f"SURVEY_INSTR_GEN task={a.task} generator={json.dumps(gmeta, sort_keys=True)}")
        if gen is None:
            say("SURVEY_FATAL the pinned instruction generator could not be loaded")
            if shard:
                give_back("fatal")
            finish(0, "fatal")
            return 2
        instr = (gen, a.task)
    try:
        tried, reason, held = run_loop(a, todo, run_path, meta0, env_parts, t_start, shard, instr, n_success)
    except Abort as e:  # a second signal while the first was being handled: not a crash
        if not shard:
            raise
        disarm()
        give_back(e.kind if e.kind in ("sigterm", "sigint", "budget") else "crash")
        finish(0, e.kind, shard_txt + " committed=0")
        return {"sigterm": 143, "sigint": 130, "budget": EXIT_BUDGET}.get(e.kind, 2)
    except BaseException:
        if shard:
            give_back("crash")
        raise
    if shard is None:
        if held is not None:  # a single setup error with no later seed: recorded like any other row
            append_jsonl(path, held)
        finish(tried, reason)
        return {"sigterm": 143, "sigint": 130, "unhealthy": 3}.get(reason, 0)
    if reason == "finished":
        if held is not None:
            append_jsonl(run_path, held)
        sh.commit(shard["index"])
        done_rows = sh.done().get(shard["index"], [])
        statuses = {}
        for r in done_rows:
            statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
        say(
            f"SURVEY_SHARD_COMMIT kind={a.cmd} task={a.task} shard={shard['index']} rows={len(done_rows)} "
            f"success={sum(1 for r in done_rows if r.get('success'))} "
            f"instr_missing={sum(1 for r in done_rows if r.get('success') and r.get('instruction') is None)} "
            f"by_status={json.dumps(statuses, sort_keys=True)} secs={round(time.monotonic() - t_start, 1)}"
        )
        finish(tried, reason, shard_txt + " committed=1")
        return 0
    give_back(reason, tried)
    finish(tried, reason, shard_txt + " committed=0")
    return {"sigterm": 143, "sigint": 130, "unhealthy": 3, "budget": EXIT_BUDGET}.get(reason, 2)


def prepare_main(a):
    """Shard mode, once per job before the shard processes: write or check shard.json, roll back every
    shard that is claimed but not committed (its process is gone), and part files nobody claims."""
    out_dir = os.path.join(os.path.abspath(a.out), a.task)
    root = os.path.abspath(a.robotwin_root)
    ident = {"task": a.task, "config": a.config, "embodiment": a.embodiment}
    ident.update(git_info(root))
    ident.update(fix_profile_info())
    ident.update(shard_size=a.shard_size, shard_base=a.shard_base)
    rows, _ = read_jsonl(os.path.join(out_dir, f"{a.kind}.jsonl"))
    conflicts = identity_conflicts(rows, ident)
    if conflicts:
        say(f"SURVEY_FATAL {a.kind}.jsonl has rows of another identity: {json.dumps(conflicts)[:600]}")
        return 2
    sh = Shards(out_dir, a.kind)
    have = sh.identity()
    if have is not None:
        diff = {k: [have.get(k), ident.get(k)] for k in IDENTITY_KEYS if have.get(k) != ident.get(k)}
        if diff:
            say(f"SURVEY_FATAL identity differs from {sh.p('shard.json')}: {json.dumps(diff)[:600]}")
            return 2
    else:
        sh.ensure()
        write_json_atomic(
            sh.p("shard.json"),
            dict(
                {k: ident.get(k) for k in IDENTITY_KEYS},
                kind=a.kind,
                created_utc=utc_now(),
                created_job=a.job,
                created_version=VERSION,
            ),
        )
    done, claims = sh.done(), sh.claims()
    rolled = []
    for i in sorted(set(claims) - set(done)):
        sh.rollback(
            i, "prepare", a.job, dict(worker=None, note="claimed by an earlier process, not committed")
        )
        rolled.append(i)
    for i in sh._indices("parts", ".jsonl"):
        if i not in claims and i not in done:
            sh.rollback(i, "prepare", a.job, dict(worker=None, note="part file without claim"))
            rolled.append(i)
    blocked = sorted(
        i for i in set(sh._indices("rollbacks", ".jsonl")) - set(done) if sh.failures(i) >= MAX_SHARD_FAILURES
    )
    say(
        f"SURVEY_PREPARE kind={a.kind} task={a.task} shard_size={a.shard_size} shard_base={a.shard_base} "
        f"committed={len(done)} rolled_back={sorted(set(rolled))} blocked={blocked} "
        f"tree={ident['robotwin_tree']} fix_sha={ident['fix_profile_sha256']} shards={sh.root}"
    )
    return 0


def release_main(a):
    """Roll back the shards claimed by (job, worker) that are not committed: the slot's process exited with
    code --rc without doing it itself (crash, kill, timeout)."""
    sh = Shards(os.path.join(os.path.abspath(a.out), a.task), a.kind)
    done = sh.done()
    reason = rollback_reason(a.rc)
    got = []
    for i, c in sorted(sh.claims().items()):
        if i not in done and c.get("job") == a.job and c.get("worker") == a.worker:
            sh.rollback(i, reason, a.job, dict(worker=a.worker, rc=a.rc))
            got.append(i)
    say(
        f"SURVEY_SHARD_RELEASE kind={a.kind} task={a.task} job={a.job} worker={a.worker} rc={a.rc} "
        f"reason={reason} shards={got}"
    )
    return 0


def instruction_summary(expert_rows):
    """Over the latest expert row per seed: successes with an instruction, without one, never asked."""
    out = {"successes": 0, "with_seen": 0, "missing": 0, "not_recorded": 0, "missing_seeds_first20": []}
    for s, r in sorted(latest_by_seed(expert_rows).items()):
        if not r.get("success"):
            continue
        out["successes"] += 1
        if "instruction_meta" not in r:
            out["not_recorded"] += 1
        elif r.get("instruction") is None:
            out["missing"] += 1
            if len(out["missing_seeds_first20"]) < 20:
                out["missing_seeds_first20"].append(s)
        else:
            out["with_seen"] += 1
    return out


def report_main(a):
    d = os.path.join(a.out, a.task)
    census, bad_c, sh_c = load_rows(d, "census")
    expert, bad_e, sh_e = load_rows(d, "expert")
    if a.select:
        seeds = select_seeds(census, parse_select(a.select), a.k)
        print(",".join(str(s) for s in seeds))
        return 0 if seeds else 1
    for kind, rows, n in (("census", census, sh_c), ("expert", expert, sh_e)):
        if n is not None:  # fixed shards: <kind>.jsonl is the concatenation of the committed shards
            p = os.path.join(d, f"{kind}.jsonl")
            tmp = f"{p}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(jsonable(r), sort_keys=True, separators=(",", ":")) + "\n")
            os.replace(tmp, p)
    rep = build_report(census, expert, task=a.task)
    rep["bad_lines"] = {"census": bad_c, "expert": bad_e}
    rep["shards_committed"] = {"census": sh_c, "expert": sh_e}
    rep["instructions"] = instruction_summary(expert)
    jp, mp = os.path.join(d, "report.json"), os.path.join(d, "report.md")
    for p, text in ((jp, json.dumps(rep, indent=1, sort_keys=True)), (mp, render_markdown(rep))):
        tmp = f"{p}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, p)
    ins = rep["instructions"]
    say(
        f"SURVEY_REPORT task={a.task} census_seeds={rep['census']['seeds']} "
        f"expert={_fmt_rate(rep['expert'])} "
        f"cells={len(rep['cells'])} flagged={len(rep['flagged'])} json={jp} md={mp} "
        f"census_shards={'-' if sh_c is None else sh_c} expert_shards={'-' if sh_e is None else sh_e} "
        f"instr={ins['with_seen']}/{ins['successes']} instr_missing={ins['missing']}"
    )
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", required=True)
    common.add_argument("--out", required=True, help="results go to <out>/<task>/")
    shard = argparse.ArgumentParser(add_help=False)
    shard.add_argument("--shard-size", type=int, default=None, help="fixed shards of K consecutive seeds")
    shard.add_argument("--shard-base", type=int, default=0, help="shard i = [B + i*K, B + (i+1)*K)")
    for kind in KINDS:
        p = sub.add_parser(kind, parents=[common, shard])
        p.add_argument("--config", default="demo_clean", help="env_cfg/task_config/<config>.yml")
        p.add_argument("--seeds", help="'0:200' (half-open), '3,7,19' or a mix")
        p.add_argument("--seeds-file", help="seeds separated by whitespace/commas, '#' comments")
        p.add_argument("--max-seconds", type=float, default=None, help="wall budget of the whole run")
        p.add_argument("--seed-timeout", type=float, default=None, help="per-seed limit (signal.alarm)")
        p.add_argument(
            "--embodiment", default=None, help="NAME or LEFT,RIGHT,DIS (default: the task config's)"
        )
        p.add_argument("--robotwin-root", default=".", help="RoboTwin tree root (default: cwd)")
        p.add_argument("--render-test", action="store_true", help="run scripts/test_render.Sapien_TEST first")
        p.add_argument(
            "--allow-mixed", action="store_true", help="append although existing rows differ in identity"
        )
        p.add_argument("--shard", default="next", help="shard mode: 'next' (default) or an index")
        p.add_argument("--job", default=None, help="shard mode: job name for claims and stale/ tags")
        p.add_argument("--worker", type=int, default=0, help="shard mode: worker slot for claims")
        if kind == "expert":
            p.add_argument("--stop-after-n-success", type=int, default=None)
            p.add_argument(
                "--instructions",
                action="store_true",
                help="record the evaluation instruction of each success (always on in shard mode)",
            )
    for name in ("prepare", "release"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--kind", required=True, choices=KINDS)
        p.add_argument("--job", required=True)
        if name == "prepare":
            p.add_argument("--shard-size", type=int, required=True)
            p.add_argument("--shard-base", type=int, default=0)
            p.add_argument("--config", default="demo_clean")
            p.add_argument("--embodiment", default=None)
            p.add_argument("--robotwin-root", default=".")
        else:
            p.add_argument("--worker", type=int, required=True)
            p.add_argument("--rc", type=int, required=True, help="exit code of the slot's process")
    r = sub.add_parser("report", parents=[common])
    r.add_argument("--select", default=None, help="e.g. 'modelname=001_bottle,model_id=19' (slot, side also)")
    r.add_argument("--k", type=int, default=10)
    return ap


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    if a.cmd == "report":
        if a.select:
            try:
                parse_select(a.select)
            except ValueError as e:
                ap.error(str(e))
        return report_main(a)
    if a.cmd in ("prepare", "release"):
        if a.cmd == "prepare" and (a.shard_size < 1 or a.shard_base < 0):
            ap.error("--shard-size must be >= 1 and --shard-base >= 0")
        return prepare_main(a) if a.cmd == "prepare" else release_main(a)
    try:
        resolve_seeds(a.seeds, a.seeds_file)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    if a.shard_size is not None:
        if a.shard_size < 1 or a.shard_base < 0:
            ap.error("--shard-size must be >= 1 and --shard-base >= 0")
        if getattr(a, "stop_after_n_success", None):
            ap.error("--stop-after-n-success is not available with fixed shards")
        if a.shard != "next":
            try:
                a.shard = int(a.shard)
            except ValueError:
                ap.error("--shard takes 'next' or a shard index")
        else:
            a.shard = None
        a.job = a.job or "manual-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return sim_main(a)


if __name__ == "__main__":
    sys.exit(main())
