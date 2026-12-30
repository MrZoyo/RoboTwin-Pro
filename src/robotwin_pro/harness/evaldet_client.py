"""evaldet_client.py: fixed-seed-list RoboTwin evaluation with per-step digests (sim venv, cwd = the RoboTwin tree).

  precheck --root <tree> --task T --out <dir> [--task-config demo_clean] [--seed-start 100000] [--want 10] [--max-tries 60]
  rollout  --root <tree> --task T --list <list.json> --out <dir> --pass <name> --port P --xpl <XPolicyLab> --ckpt-name <ckpt>
           [--resume [--stamp <utc stamp>]]

The pinned official scripts/eval_policy_xpolicylab.py is imported as a module and its helpers are reused; its seed
loop (eval_remote_policy) is never called, because it replaces seeds. precheck: one process, seeds ascending from
--seed-start; per seed setup_demo + the scripted expert; eligible iff plan_success and check_success(); the prompt is
made by the pinned generator as native/sim.py does (max_descriptions=--instr-max, default 1, type seen,
random.Random(f"{seed}:select")); no fallback to the task name. Writes <out>/<task>/list.json.
rollout: per listed entry, in order, the official per-episode semantics (see rollout_entry) with digests:
<out>/<pass>/<task>/seed-<seed>.jsonl (records obs / call / step / end) and episodes.jsonl. No expert run, no seed
replacement: an exception gives an error status with its stage and the next entry runs.
Before each episode the case key is written atomically to $EVALDET_CASE_FILE for evaldet_server.py. A finished
episode's seed file (last record `end`) and its episodes.jsonl row are flushed and fsynced before the next one starts.
rollout --resume (an evicted pass continued in a new process; see resume_prepare): seeds whose seed file ends with the
`end` record AND that have one episodes.jsonl row are skipped and counted from that row; leftovers of an interrupted
episode are moved to <task dir>/stale/<stamp>/ (never deleted) and the seed runs again with its list index;
<task dir>/resume-<stamp>.json records what was skipped, re-run and moved.
Log lines (each preceded by a newline: the official step counter ends with "\\r"): EVALDET_CLIENT, EVALDET_FIX,
EVALDET_PRE, EVALDET_PRE_SUMMARY, EVALDET_RESUME, EVALDET_EP, EVALDET_ROLLOUT_SUMMARY, EVALDET_FATAL.
2026-12-11 (round 2 prep): rollout --ident <ident.json> (written by evident.py check / ckpt in evaldet_job.sh): the
screening tree / fix profile of the list against those of this evaluation, the override flag, and the checkpoint
requested and actually loaded by the server. Its task / task_config must be this run's and its verdict ok or override,
else EVALDET_FATAL (exit 2) before any episode. A compact copy goes into the meta record of every seed file and into
every episodes.jsonl row (key "ident"), and one EVALDET_IDENT line is printed. Records only: no simulator, policy or
digest input changes (evaldet_cmp.py compares meta records by seed and instruction only).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATE_KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
FREQUENCY = 30          # official: int(usr_args.get("frequency", usr_args.get("ctrl_freq", 30)))
SEP = (",", ":")
ACTION_TYPE = "joint"   # official parse_args default, evalbatch.sh --additional_info action_type=joint


def say(line):
    print("\n" + line, flush=True)


class DigestError(RuntimeError):
    """A digest could not be taken (simulator API differs from what this script expects): fatal for the run."""


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_arr(a):
    a = np.ascontiguousarray(np.asarray(a))
    return sha_bytes(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes())


def floats(a):
    return [float(x) for x in np.asarray(a, dtype=np.float64).reshape(-1)]


def file_sha(path):
    try:
        return sha_bytes(Path(path).read_bytes())
    except OSError:
        return None


def load_official(root):
    """The pinned evaluation script as a module (as native/sim.py load_official); its top level puts the RoboTwin
    root, scripts/ and description/utils on sys.path."""
    path = Path(root).resolve() / "scripts" / "eval_policy_xpolicylab.py"
    spec = importlib.util.spec_from_file_location("robotwin_pinned_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._evaldet_path, mod._evaldet_sha256 = str(path), file_sha(path)
    return mod


def task_args(off, task, task_config, ckpt_name):
    """args as the official main(): load_task_args, the instruction type, eval_mode (set by eval_remote_policy). Video
    off: eval_video_save_dir is not set, so the env's eval_video_path stays None."""
    usr = {"task_name": task, "task_config": task_config, "policy_name": "Pi_05", "ckpt_name": ckpt_name,
           "ckpt_setting": ckpt_name, "action_type": ACTION_TYPE}
    args, _ = off.load_task_args(usr)
    itype = off.resolve_eval_instruction(usr, args)
    args["eval_instruction"] = itype
    args["eval_video_log"] = False
    args["eval_mode"] = True
    return args, itype


def fix_line(tag):
    try:
        from envs import _mp_fixes as f
    except Exception as e:  # noqa: BLE001
        if os.environ.get("MP_ROBOTWIN_FIX_PROFILE"):
            say(f"EVALDET_FATAL {tag} MP_ROBOTWIN_FIX_PROFILE is set but envs._mp_fixes does not import: {e!r}"[:600])
            raise SystemExit(2)
        say(f"EVALDET_FIX {tag} mp_fixes=absent")
        return
    p = f._load_profile()
    cs = f.curobo_state() if hasattr(f, "curobo_state") else None
    say(f"EVALDET_FIX {tag} profile={p.get('name')} sha256={p.get('sha256')} on={','.join(k for k, v in sorted(p.get('fixes', {}).items()) if v) or 'none'} curobo={json.dumps(cs, sort_keys=True, separators=SEP)}"[:1500])


def atomic_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, sort_keys=True, default=str)
    os.replace(tmp, path)


def sync(fh):
    """flush + fsync: what is written is on disk before the next episode starts (eviction: SIGTERM, then KILL)."""
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except OSError:
        pass


def atomic_bytes(path, data):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        sync(fh)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------------ precheck
def precheck(off, env, task, task_config, args, itype, seed_start, want, max_tries, instr_max, out):
    tdir = Path(out) / task
    tdir.mkdir(parents=True, exist_ok=True)
    lpath = tdir / "list.json"
    if lpath.exists():
        say(f"EVALDET_FATAL list exists, not overwritten: {lpath}")
        raise SystemExit(2)
    tried, selected, t_all = [], [], time.time()
    for seed in range(seed_start, seed_start + max_tries):
        if len(selected) >= want:
            break
        t0, row = time.time(), {"seed": seed}
        render_freq = args["render_freq"]
        args["render_freq"] = 0     # as the official expert check
        info = None
        try:
            env.setup_demo(now_ep_num=len(selected), seed=seed, is_test=True, **args)
            info = env.play_once()
            env.close_env()
            ok = bool(env.plan_success and env.check_success())   # official order: checked after close_env()
            row.update(status="eligible" if ok else "expert_failed", plan_success=bool(env.plan_success))
        except off.UnStableError as e:
            off.safe_close_env(env)
            row.update(status="unstable", reason=str(e)[:300])
        except Exception as e:  # noqa: BLE001
            off.safe_close_env(env)
            row.update(status="expert_error", reason=f"{type(e).__name__}: {e}"[:300])
        args["render_freq"] = render_freq
        if row["status"] == "eligible":
            try:
                if not isinstance(info, dict) or not isinstance(info.get("info"), dict):
                    raise ValueError(f"play_once returned no info dict: {type(info).__name__}")
                d = off.generate_episode_descriptions(task, [info["info"]], instr_max, seed=seed)
                choices = d[0].get("seen") if d else None
                if not choices:
                    raise ValueError("no seen instruction for this scene (fallback to the task name is forbidden)")
                instr = random.Random(f"{seed}:select").choice(choices)
                if not isinstance(instr, str) or not instr.strip():
                    raise ValueError(f"invalid instruction {instr!r}")
                selected.append({"seed": seed, "instruction": instr, "info": info["info"]})
                row["instruction"] = instr
            except Exception as e:  # noqa: BLE001
                row.update(status="instr_error", reason=f"{type(e).__name__}: {e}"[:300])
        row["wall_s"] = round(time.time() - t0, 2)
        tried.append(row)
        say(f"EVALDET_PRE task={task} seed={seed} status={row['status']} wall_s={row['wall_s']} selected={len(selected)}/{want}"
            + (f" reason={row['reason'][:160]!r}" if row.get("reason") else ""))
    lst = {"schema": 1, "task": task, "task_config": task_config, "seed_start": seed_start, "want": want,
           "max_tries": max_tries, "partition": "one process, seeds ascending from seed_start",
           "instruction": {"generator": "generate_episode_descriptions", "max_descriptions": instr_max, "type": "seen",
                           "select": "random.Random(f'{seed}:select').choice", "config_eval_instruction": itype},
           "official_script_sha256": off._evaldet_sha256, "fix_profile": os.environ.get("MP_ROBOTWIN_FIX_PROFILE"),
           "complete": len(selected) >= want, "tried": tried, "selected": selected,
           "wall_s": round(time.time() - t_all, 1)}
    atomic_json(lpath, lst)
    st = {}
    for r in tried:
        st[r["status"]] = st.get(r["status"], 0) + 1
    say(f"EVALDET_PRE_SUMMARY task={task} selected={len(selected)}/{want} tried={len(tried)} complete={int(lst['complete'])} "
        f"statuses={json.dumps(st, sort_keys=True, separators=SEP)} seeds={','.join(str(e['seed']) for e in selected)} list={lpath} "
        f"list_sha256={file_sha(lpath)}")
    return lst


# ------------------------------------------------------------------------------------------------------------- digests
def _psid(ent):
    for name in ("get_per_scene_id", "per_scene_id"):
        v = getattr(ent, name, None)
        if v is not None:
            try:
                return int(v() if callable(v) else v)
            except Exception:  # noqa: BLE001
                pass
    return -1


def _pose(p):
    return np.concatenate([np.asarray(p.p, dtype=np.float64).reshape(-1), np.asarray(p.q, dtype=np.float64).reshape(-1)])


def sim_state(env):
    """sha256 over the robot qpos/qvel and the pose (articulations: root pose, qpos, qvel) of every actor and
    articulation of the scene, sorted by (kind, name, per-scene id); returns (sha, robot qpos list, counts)."""
    try:
        scene = env.scene
        items = []
        for e in scene.get_all_actors():
            items.append(("A", str(e.get_name()), _psid(e), _pose(e.get_pose())))
        for a in scene.get_all_articulations():
            links = a.get_links()
            ent = getattr(links[0], "entity", None) if links else None
            items.append(("R", str(a.get_name()), _psid(ent) if ent is not None else -1,
                          np.concatenate([_pose(a.get_root_pose()), np.asarray(a.get_qpos(), np.float64).reshape(-1),
                                          np.asarray(a.get_qvel(), np.float64).reshape(-1)])))
        robots = [env.robot.left_entity]
        if env.robot.right_entity is not env.robot.left_entity:
            robots.append(env.robot.right_entity)
        qpos = []
        for i, r in enumerate(robots):
            q = np.asarray(r.get_qpos(), np.float64).reshape(-1)
            qpos.extend(float(x) for x in q)
            items.append(("Z", f"robot{i}", i, np.concatenate([q, np.asarray(r.get_qvel(), np.float64).reshape(-1)])))
    except Exception as e:  # noqa: BLE001
        raise DigestError(f"sim-state API: {type(e).__name__}: {e}") from e
    items.sort(key=lambda t: (t[0], t[1], t[2]))   # stable: ties keep the scene's iteration order
    h = hashlib.sha256()
    for k, n, i, arr in items:
        h.update(f"{k}|{n}|{i}|{arr.size}|".encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest(), qpos, {"actors": sum(t[0] == "A" for t in items), "arts": sum(t[0] == "R" for t in items),
                                 "psid_missing": sum(t[2] == -1 for t in items if t[0] != "Z")}


def chunk_matrix(chunk):
    """Action chunk (rows: mappings or arrays) as a float64 matrix plus the key layout."""
    rows, keys = [], None
    for row in chunk:
        if isinstance(row, dict) or hasattr(row, "keys"):
            ks = sorted(row.keys())
            keys = keys or ks
            rows.append(np.concatenate([np.asarray(row[k], np.float64).reshape(-1) for k in ks]))
        else:
            rows.append(np.asarray(row, np.float64).reshape(-1))
    if not rows:
        return np.zeros((0, 0)), keys
    if len({r.size for r in rows}) != 1:
        raise DigestError(f"ragged action chunk {[r.size for r in rows]}")
    return np.stack(rows), keys


class Episode:
    """Writes the per-seed JSONL and keeps the four ordered streams of record hashes."""

    STREAMS = ("img", "state", "act", "sim")

    def __init__(self, path, meta):
        self.f = open(path, "x")
        self.h = {s: hashlib.sha256() for s in self.STREAMS}
        self.n = {s: 0 for s in self.STREAMS}
        self.nobs = self.calls = 0
        self.last_obs = None
        self.simkeys = None
        self.write(dict(k="meta", **meta))

    def write(self, rec):
        self.f.write(json.dumps(rec, sort_keys=True) + "\n")

    def add(self, stream, digest):
        self.h[stream].update(digest.encode())
        self.n[stream] += 1

    def obs(self, xpl, cnt):
        try:
            self._obs(xpl, cnt)
        except DigestError:
            raise
        except Exception as e:  # noqa: BLE001
            raise DigestError(f"observation digest: {type(e).__name__}: {e}") from e

    def _obs(self, xpl, cnt):
        img = {c: sha_arr(xpl["vision"][c]["color"]) for c in CAMS}
        st = xpl["state"]
        vec = np.concatenate([np.asarray(st[k], np.float32).reshape(-1) for k in STATE_KEYS])
        rec = {"k": "obs", "o": self.nobs, "cnt": int(cnt), "img": img, "state_sha": sha_arr(vec),
               "state": floats(vec), "state_all_sha": sha_bytes("".join(f"{k}:{sha_arr(st[k])};" for k in sorted(st)).encode()),
               "prompt_sha": sha_bytes(str(xpl.get("instruction")).encode())}
        self.write(rec)
        self.add("img", "".join(img[c] for c in CAMS))
        self.add("state", rec["state_sha"] + rec["state_all_sha"])
        self.nobs += 1
        self.last_obs = rec

    def call(self, cnt, chunk):
        try:
            m, keys = chunk_matrix(chunk)
        except DigestError:
            raise
        except Exception as e:  # noqa: BLE001
            raise DigestError(f"action chunk digest: {type(e).__name__}: {e}") from e
        o = self.last_obs or {}
        rec = {"k": "call", "c": self.calls, "cnt": int(cnt), "o": o.get("o"), "img": o.get("img"),
               "state_sha": o.get("state_sha"), "state": o.get("state"), "act_sha": sha_arr(m),
               "act_shape": list(m.shape), "act_keys": keys, "act_first": floats(m[0]) if len(m) else None,
               "act_last": floats(m[-1]) if len(m) else None}
        self.write(rec)
        self.add("act", rec["act_sha"])
        self.calls += 1

    def step(self, env, flat_action):
        s, qpos, keys = sim_state(env)
        if self.simkeys is None:
            self.simkeys = keys
        rec = {"k": "step", "t": int(env.take_action_cnt), "sim": s, "a_sha": sha_arr(np.asarray(flat_action)),
               "qpos": qpos}
        self.write(rec)
        self.add("sim", s)

    def close(self, end):
        d = {s: self.h[s].hexdigest() for s in self.STREAMS}
        end = dict(end, k="end", digests=d, counts=dict(self.n), simkeys=self.simkeys)
        self.write(end)
        sync(self.f)
        self.f.close()
        return d


# ------------------------------------------------------------------------------------------------------------- rollout
def rollout_entry(off, env, client, args, task, task_config, entry, idx, ep, counters):
    """One listed seed with the per-episode semantics of the pinned eval_remote_policy (serial path, expert_check
    skipped); returns the episode row. counters["succ_seed"] mirrors the official succ_seed (clear-cache cadence)."""
    seed, instruction = int(entry["seed"]), entry["instruction"]
    row = {"seed": seed, "idx": idx, "success": False, "steps": 0, "calls": 0, "status": None, "stage": None, "error": None}
    stage = "setup"
    try:
        env.setup_demo(now_ep_num=idx, seed=seed, is_test=True, **args)
    except off.UnStableError as e:
        off.safe_close_env(env)
        return dict(row, status="unstable", stage=stage, error=str(e)[:300])
    except Exception as e:  # noqa: BLE001
        off.safe_close_env(env)
        return dict(row, status="setup_error", stage=stage, error=f"{type(e).__name__}: {e}"[:300])
    counters["succ_seed"] += 1
    env.set_instruction(instruction=instruction)
    succ, rollout_steps, failed = False, 0, False
    off.prepare_policy_case(client, task, seed, instruction, ACTION_TYPE)   # official helper, swallows its errors
    try:
        stage = "reset"
        off.reset_policy(client)
        while not off.is_episode_end(env):
            stage = "get_obs"
            observation = env.get_obs()
            xpl_obs = off.robotwin_obs_to_xpolicylab(observation, instruction=env.get_instruction(), env_idx=0,
                                                     frequency=FREQUENCY, task_env=env)
            stage = "digest"
            ep.obs(xpl_obs, env.take_action_cnt)
            stage = "update_obs"
            client.call(func_name="update_obs", obs=xpl_obs)
            stage = "get_action"
            cnt = env.take_action_cnt
            action_chunk = off.normalize_action_chunk(client.call(func_name="get_action"))
            stage = "digest"
            ep.call(cnt, action_chunk)
            if len(action_chunk) == 0:
                stage = "get_action"
                raise RuntimeError("Policy returned an empty action chunk.")
            for action_idx, action in enumerate(action_chunk):
                stage = "take_action"
                flat_action, robotwin_action_type = off.xpolicylab_action_to_robotwin(
                    action, action_type=ACTION_TYPE, current_observation=observation)
                env.take_action(flat_action, action_type=robotwin_action_type)
                rollout_steps += 1
                stage = "digest"
                ep.step(env, flat_action)
                if env.eval_success:
                    succ = True
                    break
                if off.is_episode_end(env) or action_idx + 1 == len(action_chunk):
                    break
                stage = "get_obs"
                observation = env.get_obs()
                xpl_obs = off.robotwin_obs_to_xpolicylab(observation, instruction=env.get_instruction(), env_idx=0,
                                                         frequency=FREQUENCY, task_env=env)
                stage = "digest"
                ep.obs(xpl_obs, env.take_action_cnt)
                stage = "update_obs"
                client.call(func_name="update_obs", obs=xpl_obs)
            if succ:
                break
    except DigestError:
        raise
    except Exception as e:  # noqa: BLE001
        failed = True
        row.update(stage=stage, error=f"{type(e).__name__}: {e}"[:300], traceback=traceback.format_exc()[-2000:])
    off.notify_trial_end(client, task, seed, succ)
    row.update(success=bool(succ), steps=int(env.take_action_cnt), calls=ep.calls)
    if failed and rollout_steps == 0 and not succ:
        # official: env error before the first action, episode not counted, caches cleared (no seed replacement here)
        counters["succ_seed"] -= 1
        off.safe_close_env(env, clear_cache=True)
        row["status"] = "reset_error" if row["stage"] == "reset" else "env_error"
        return row
    row["status"] = "rollout_error" if failed else ("success" if succ else "failed")
    env.close_env(clear_cache=((counters["succ_seed"] + 1) % args["clear_cache_freq"] == 0))
    if env.render_freq:
        env.viewer.close()
    return row


def jsonl_lines(path):
    """[(raw line bytes incl. its newline, parsed dict or None)] or None if the file is missing. A last line without
    a newline (write cut by a kill) counts as unparsable."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    parts = data.split(b"\n")
    out = []
    for i, p in enumerate(parts):
        if i == len(parts) - 1:
            if p:
                out.append((p, None))
            break
        obj = None
        try:
            obj = json.loads(p)
        except ValueError:
            pass
        out.append((p + b"\n", obj if isinstance(obj, dict) else None))
    return out


def seed_file_state(path):
    """(exists, meta record or None, complete): complete iff the last line is the `end` record of Episode.close."""
    lines = jsonl_lines(path)
    if lines is None:
        return False, None, False
    meta = lines[0][1] if lines and lines[0][1] is not None and lines[0][1].get("k") == "meta" else None
    end = lines[-1][1] if len(lines) >= 2 else None
    return True, meta, bool(end is not None and end.get("k") == "end" and isinstance(end.get("digests"), dict))


def new_dir(parent, name):
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1000):
        d = parent / (name if i == 0 else f"{name}-{i}")
        try:
            d.mkdir()
            return d
        except FileExistsError:
            continue
    raise RuntimeError(f"no free directory name {parent}/{name}-*")


def resume_prepare(tdir, entries, task, task_config, pass_name, extra_meta, case_file, stamp):
    """--resume. Per listed seed: complete iff seed-<seed>.jsonl ends with the `end` record AND episodes.jsonl has
    exactly one row for it (skipped; that row is its result); nothing left = fresh; anything else is a leftover of an
    interrupted episode: the seed file is moved to <tdir>/stale/<stamp>/, its episodes.jsonl rows are dropped, and the
    seed runs again. Rows of every seed that runs now (and lines cut by a kill) are moved out of server-infer.jsonl so
    that evaldet_cmp (key seed, episode, call; a later row wins) sees one attempt per seed; episodes.jsonl and
    server-infer.jsonl are rewritten atomically, every other line byte-identical, the previous files copied to the stale
    dir. Any seed file or row whose meta/index does not match this list and pass: EVALDET_FATAL, exit 2, nothing moved.
    Returns {seed: episodes row} of the complete seeds."""
    seeds = [int(e["seed"]) for e in entries]
    pos = {s: i for i, s in enumerate(seeds)}
    if len(pos) != len(seeds):
        say(f"EVALDET_FATAL resume: the list has repeated seeds task={task}")
        raise SystemExit(2)
    ep_path, srv_path = tdir / "episodes.jsonl", tdir / "server-infer.jsonl"
    ep_lines = jsonl_lines(ep_path) or []
    rows = {}
    for _, obj in ep_lines:
        if obj is not None and obj.get("seed") in pos:
            rows.setdefault(obj["seed"], []).append(obj)
    lsha = (extra_meta or {}).get("list_sha256")
    bad, complete, rerun, fresh = [], {}, [], []
    for idx, entry in enumerate(entries):
        seed = seeds[idx]
        exists, meta, done = seed_file_state(tdir / f"seed-{seed}.jsonl")
        rws = rows.get(seed, [])
        if meta is not None:
            want = {"task": task, "task_config": task_config, "pass": pass_name, "seed": seed, "episode": idx,
                    "instruction": entry["instruction"]}
            diff = sorted(k for k, v in want.items() if meta.get(k) != v)
            if lsha is not None and meta.get("list_sha256") not in (None, lsha):
                diff.append("list_sha256")
            if diff:
                bad.append(f"seed-{seed}.jsonl:{','.join(diff)}")
        for r in rws:
            if r.get("idx") != idx or r.get("task") != task or r.get("pass") != pass_name:
                bad.append(f"episodes_row:seed={seed}:idx={r.get('idx')}")
        if done and len(rws) == 1:
            complete[seed] = rws[0]
        elif not exists and not rws:
            fresh.append(seed)
        else:
            why = ("seed_file_without_end" if exists and not done else "end_without_episodes_row" if done and not rws
                   else "episodes_row_without_seed_file" if not exists else "duplicate_episodes_rows")
            if exists and not done and rws:
                why += "+episodes_row"
            rerun.append({"seed": seed, "idx": idx, "reason": why})
    if bad:
        say(f"EVALDET_FATAL resume: files of another list or pass in {tdir}, nothing moved: {' '.join(bad)}"[:1500])
        raise SystemExit(2)
    now = {r["seed"] for r in rerun} | set(fresh)
    ep_keep, ep_drop, ep_cut = [], 0, 0
    for raw, obj in ep_lines:
        if obj is None and raw.strip():
            ep_cut += 1
        elif obj is not None and obj.get("seed") in now:
            ep_drop += 1
        else:
            ep_keep.append(raw)
    srv_lines = jsonl_lines(srv_path) or []
    srv_keep, srv_drop, srv_cut = [], 0, 0
    for raw, obj in srv_lines:
        if obj is None and raw.strip():
            srv_cut += 1
        elif obj is not None and isinstance(obj.get("case"), dict) and obj["case"].get("seed") in now:
            srv_drop += 1
        else:
            srv_keep.append(raw)
    moves = [f"seed-{r['seed']}.jsonl" for r in rerun if (tdir / f"seed-{r['seed']}.jsonl").exists()]
    stale = None
    if moves or ep_drop or ep_cut or srv_drop or srv_cut:
        stale = new_dir(tdir / "stale", stamp)
        if ep_drop or ep_cut:
            shutil.copy2(ep_path, stale / "episodes.jsonl")
        if srv_drop or srv_cut:
            shutil.copy2(srv_path, stale / "server-infer.jsonl")
        for n in moves:
            os.replace(tdir / n, stale / n)
        if ep_drop or ep_cut:
            atomic_bytes(ep_path, b"".join(ep_keep))
        if srv_drop or srv_cut:
            atomic_bytes(srv_path, b"".join(srv_keep))
    plan = {"schema": 1, "stamp": stamp, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task,
            "task_config": task_config, "pass": pass_name, "list_sha256": lsha, "entries": len(entries),
            "complete": [s for s in seeds if s in complete], "rerun": rerun, "fresh": fresh,
            "stale_dir": None if stale is None else str(stale), "case_file": case_file,
            "moved": {"seed_files": moves, "episodes_rows_dropped": ep_drop, "episodes_lines_cut": ep_cut,
                      "server_rows_moved": srv_drop, "server_lines_cut": srv_cut},
            "note": "server-infer.jsonl: rows of the seeds run now and cut lines were moved out (the previous file is "
                    "copied to stale_dir); every other line is unchanged"}
    ppath = tdir / f"resume-{stamp}.json"
    if ppath.exists():
        ppath = new_dir(tdir / "stale", f"plan-{stamp}") / ppath.name
    atomic_json(ppath, plan)
    rs = ",".join("%s:%s" % (r["seed"], r["reason"]) for r in rerun) or "-"
    say(f"EVALDET_RESUME pass={pass_name} task={task} entries={len(entries)} complete={len(complete)} rerun={len(rerun)} "
        f"fresh={len(fresh)} stale={stale} plan={ppath} episodes_rows_dropped={ep_drop} server_rows_moved={srv_drop} "
        f"cut_lines={ep_cut + srv_cut} rerun_seeds={rs}"[:1500])
    return complete


def rollout(off, env, client_factory, task, task_config, args, lst, out, pass_name, case_file, extra_meta=None,
            resume=False, stamp=None):
    tdir = Path(out) / pass_name / task
    tdir.mkdir(parents=True, exist_ok=True)
    if lst.get("task") != task or lst.get("task_config") != task_config:
        say(f"EVALDET_FATAL list is for {lst.get('task')}/{lst.get('task_config')}, not {task}/{task_config}")
        raise SystemExit(2)
    entries = lst["selected"]
    done = {}
    if resume:
        done = resume_prepare(tdir, entries, task, task_config, pass_name, extra_meta, case_file,
                              stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    try:
        client = client_factory()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        say(f"EVALDET_FATAL policy client: {type(e).__name__}: {e}"[:600])
        raise SystemExit(2)
    # idx stays the seed's index in the list (case "episode", now_ep_num, rows), also for a resumed pass. counters is
    # per process, as the official loop: after a resume the clear-cache cadence restarts with the first seed run now.
    counters, rows, t_all, ran = {"succ_seed": 0}, [], time.time(), 0
    try:
        for idx, entry in enumerate(entries):
            seed = int(entry["seed"])
            if seed in done:
                rows.append(done[seed])
                continue
            ran += 1
            case ={"task": task, "task_config": task_config, "seed": seed, "pass": pass_name, "episode": idx}
            if case_file:
                atomic_json(case_file, case)
            meta = dict(case, instruction=entry["instruction"], **(extra_meta or {}))
            ep = Episode(tdir / f"seed-{seed}.jsonl", meta)
            t0 = time.time()
            try:
                row = rollout_entry(off, env, client, args, task, task_config, entry, idx, ep, counters)
            except DigestError as e:
                ep.close({"status": "digest_error", "error": str(e)[:300]})
                say(f"EVALDET_FATAL task={task} seed={seed} digest: {e}"[:600])
                raise SystemExit(3)
            row.update(task=task, task_config=task_config, wall_s=round(time.time() - t0, 2), **{"pass": pass_name})
            if (extra_meta or {}).get("ident") is not None:
                row["ident"] = extra_meta["ident"]
            row["digests"] = ep.close({k: row[k] for k in ("status", "stage", "error", "success", "steps", "calls", "wall_s")})
            row["records"] = dict(ep.n)
            with open(tdir / "episodes.jsonl", "a") as fh:
                fh.write(json.dumps({k: v for k, v in row.items() if k != "traceback"}, sort_keys=True) + "\n")
                sync(fh)
            rows.append(row)
            d = row["digests"]
            say(f"EVALDET_EP pass={pass_name} task={task} i={idx} seed={seed} status={row['status']} success={int(row['success'])} "
                f"steps={row['steps']} calls={row['calls']} wall_s={row['wall_s']} img={d['img'][:16]} state={d['state'][:16]} "
                f"act={d['act'][:16]} sim={d['sim'][:16]}" + (f" stage={row['stage']} err={row['error'][:160]!r}" if row["error"] else ""))
            if row.get("traceback"):
                print(row["traceback"], flush=True)
    finally:
        try:
            off.close_policy_client(client)
        except Exception:  # noqa: BLE001
            pass
    st = {}
    for r in rows:
        st[r["status"]] = st.get(r["status"], 0) + 1
    say(f"EVALDET_ROLLOUT_SUMMARY pass={pass_name} task={task} episodes={len(rows)}/{len(entries)} "
        f"success={sum(r['success'] for r in rows)} statuses={json.dumps(st, sort_keys=True, separators=SEP)} wall_s={round(time.time() - t_all, 1)} "
        f"bits={''.join('1' if r['success'] else '0' for r in rows)}" + (f" resumed_complete={len(done)} ran_now={ran}" if resume else ""))
    return rows


def load_ident(path, task, task_config):
    """Compact identity record of evident.py's ident.json; fatal when it is not for this task or was refused."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        say(f"EVALDET_FATAL ident {path} unreadable: {e!r}"[:600])
        raise SystemExit(2)
    if d.get("task") != task or d.get("task_config") != task_config or d.get("verdict") not in ("ok", "override"):
        say(f"EVALDET_FATAL ident {path} is for {d.get('task')}/{d.get('task_config')} verdict={d.get('verdict')}, "
            f"not usable for {task}/{task_config}"[:600])
        raise SystemExit(2)
    L, E, C = d.get("list") or {}, d.get("eval") or {}, d.get("checkpoint") or {}
    c = {"list_label": d.get("list_label"), "list_sha256": L.get("sha256"), "list_tree": L.get("robotwin_tree"),
         "list_fix_sha256": L.get("fix_profile_sha256"), "eval_tree_name": E.get("tree_name"), "eval_tree": E.get("tree_hash"),
         "eval_fix_file": E.get("fix_profile_file"), "eval_fix_sha256": E.get("fix_profile_sha256"),
         "list_match": d.get("list_match"), "allow_mismatch": d.get("allow_mismatch"), "verdict": d.get("verdict"),
         "ckpt_kind": C.get("kind"), "ckpt_requested_dir": C.get("requested_dir"), "ckpt_requested_step": C.get("requested_step"),
         "ckpt_loaded_dir": C.get("loaded_dir"), "ckpt_loaded_step": C.get("loaded_step"),
         "ckpt_loaded_matches_request": C.get("loaded_matches_request"), "ident_file": os.path.abspath(path),
         "ident_sha256": file_sha(path)}
    say("EVALDET_IDENT " + " ".join(f"{k}={v}" for k, v in c.items()))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("precheck", "rollout"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-name", default="evaldet")
    ap.add_argument("--seed-start", type=int, default=100000)
    ap.add_argument("--want", type=int, default=10)
    ap.add_argument("--max-tries", type=int, default=60)
    ap.add_argument("--instr-max", type=int, default=1)
    ap.add_argument("--list")
    ap.add_argument("--pass", dest="pass_name")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int)
    ap.add_argument("--xpl")
    ap.add_argument("--resume", action="store_true", help="rollout: continue an interrupted pass (see resume_prepare)")
    ap.add_argument("--stamp", help="--resume: name of the stale dir and of resume-<stamp>.json (default: UTC now)")
    ap.add_argument("--ident", help="rollout: ident.json of evident.py (list/eval tree and profile, checkpoint)")
    a = ap.parse_args(argv)
    off = load_official(a.root)
    say(f"EVALDET_CLIENT mode={a.mode} task={a.task} task_config={a.task_config} root={a.root} cwd={os.getcwd()} "
        f"official={off._evaldet_path} official_sha256={off._evaldet_sha256} python={sys.version.split()[0]}")
    fix_line("start")
    args, itype = task_args(off, a.task, a.task_config, a.ckpt_name)
    env = off.class_decorator(args["task_name"])
    if a.mode == "precheck":
        precheck(off, env, a.task, a.task_config, args, itype, a.seed_start, a.want, a.max_tries, a.instr_max, a.out)
        fix_line("end")
        return 0
    if not (a.list and a.pass_name and a.port and a.xpl):
        ap.error("rollout needs --list --pass --port --xpl")
    lst = json.loads(Path(a.list).read_text())
    xpl = os.path.abspath(a.xpl)
    extra = {"list_sha256": file_sha(a.list), "official_sha256": off._evaldet_sha256}
    if a.ident:
        extra["ident"] = load_ident(a.ident, a.task, a.task_config)

    def factory():
        usr = {"task_name": a.task, "policy_name": "Pi_05", "protocol": "ws", "host": a.host, "port": a.port,
               "xpolicylab_root": xpl, "evaluation_id": f"robotwin-{a.task}-Pi_05-evaldet-{a.pass_name}",
               "trial_id": f"{a.task}-0", "action_case_id": f"{a.task}-case"}
        client = off.build_policy_client(usr)
        cs = sys.modules.get("client_server")
        where = os.path.abspath(getattr(cs, "__file__", "") or "")
        say(f"EVALDET_CLIENT xpolicylab={xpl} client_server={where}")
        if not where.startswith(xpl + os.sep):
            say(f"EVALDET_FATAL client_server imported from {where}, not from {xpl}")
            raise SystemExit(2)
        return client

    rollout(off, env, factory, a.task, a.task_config, args, lst, a.out, a.pass_name, os.environ.get("EVALDET_CASE_FILE"),
            extra, resume=a.resume, stamp=a.stamp)
    fix_line("end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
