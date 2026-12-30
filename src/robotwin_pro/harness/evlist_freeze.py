#!/usr/bin/env python3
"""evlist_freeze.py: freeze per-task evaluation seed lists from a fixed-shard survey.py expert run (standard library
only, Python 3.6+, run as python3 -I).

  evlist_freeze.py --survey-out <run>/out-<profile> [--check-against <other run>/out-<profile>] --tasks t1,t2
                   --n 50 --out <label dir> [--kind expert] [--first-shard 0]

Input: per task only the committed shards <survey-out>/<task>/shards/<kind>/done/<i>.jsonl and shard.json (never
parts/, claims/ or stale/). Rows are ordered by seed. The seeds must run without a hole from the first seed of shard
--first-shard (base + first*size); the first missing seed (a shard not committed, or a seed missing inside a shard)
ends the usable prefix (EVLIST_GAP). Walking that prefix in seed order, a seed is selected when its expert succeeded
(status "success" and success true) and its row has a non-empty instruction string; the walk stops at N selected. A
successful row without an instruction is an error for that task (EVLIST_NOINSTR; no list), never skipped.

--check-against: every walked seed (first seed .. last selected one; the whole prefix when the list is incomplete)
must be present in the other run's committed shards with the same status, success, instruction, instruction_unseen,
instruction_meta and info (strings normalized as shard_cmp.py does: own run root -> <RUN>, survey-<UTC>.py ->
survey.py, hex addresses in error texts -> 0x?), and the shard.json identity keys must be equal. Any difference: no
list for that task (EVLIST_MISMATCH). Other row fields that differ (after shard_cmp.py's exclusion of timing, secs,
shard_attempt, meta.utc/host/pid) are only counted (EVLIST_CHECK_NOTE, source.check.other_fields_differing).

Output (written atomically, never overwritten): <out>/precheck/<task>/list.json (schema 2; read by evaldet_client.py
rollout: task, task_config, selected[i].seed / .instruction) and <out>/precheck/manifest.json. selected[i].info is the
inner info dict play_once returned (row["info"]["info"]), as evaldet_client.py precheck stores it.

Lines: EVLIST_START, EVLIST_GAP, EVLIST_NOINSTR, EVLIST_MISMATCH, EVLIST_CHECK_NOTE, EVLIST_FATAL, EVLIST (per task
with a list), EVLIST_MANIFEST, EVLIST_TOTAL tasks_ok=<a>/<b>. Exit 0 when every task wrote a complete list, 1 when a
list is incomplete or a task failed, 2 on usage errors, an existing manifest, or an existing list.json (that task is
refused, the others continue).
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import socket
import sys
import time

SCHEMA = 2
IDENTITY_KEYS = ("task", "config", "embodiment", "robotwin_tree", "fix_profile_sha256", "shard_size", "shard_base")
# compared with --check-against; a difference blocks the task's list
REQUIRED = ("status", "success", "instruction", "instruction_unseen", "instruction_meta", "info")
# run bookkeeping excluded from the informative full-row comparison (as shard_cmp.py EXCLUDED["survey_row"])
EXCLUDED_ROW = ("timing", "secs", "shard_attempt", "meta.utc", "meta.host", "meta.pid")
ERROR_KEYS = {"trace", "error", "raised", "pose_error", "check_success_error", "planned_joints_legal_error",
              "close_error"}
CODE_COPY = re.compile(r"\b(survey|collect)-\d{8}T\d{6}Z\.py")
HEX = re.compile(r"0x[0-9a-fA-F]{6,}")
# failure fields copied into tried[] for a seed that was not selected (only those the row has)
FAIL_FIELDS = ("stage", "error_type", "error", "failure", "plan_success", "check_success", "check_success_error",
               "plan_success_at_stop", "unstable")
STATUSES = ("success", "fail", "unstable", "error", "timeout")  # what a committed shard may hold
SHOW = 10  # mismatching / instruction-less seeds printed per task


class TaskError(Exception):
    pass


def say(line):
    print(line)
    sys.stdout.flush()


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def utc_now():
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows, bad = [], 0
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


def indexed(d, suffix):
    out = {}
    if os.path.isdir(d):
        for x in os.listdir(d):
            if x.endswith(suffix) and x[: len(x) - len(suffix)].isdigit():
                out[int(x[: len(x) - len(suffix)])] = x
    return out


def write_new(path, obj):
    """Write JSON to a temporary file and move it to `path` without ever replacing an existing file.
    False when `path` exists. os.link is atomic and refuses an existing target; where hard links are not
    supported the existence check right before os.replace is the fallback."""
    if os.path.lexists(path):
        return False
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError:
            if os.path.lexists(path):
                return False
            os.replace(tmp, path)
        return True
    finally:
        if os.path.lexists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------------- normalization (copied from shard_cmp.py)
def strip(obj, excluded):
    if not isinstance(obj, dict):
        return obj
    paths = [p.split(".") for p in excluded]

    def walk(x, prefix):
        if not isinstance(x, dict):
            return x
        out = {}
        for k, v in x.items():
            p = prefix + [k]
            if p in paths:
                continue
            out[k] = walk(v, p) if any(q[: len(p)] == p and len(q) > len(p) for q in paths) else v
        return out

    return walk(obj, [])


def roots_of(path):
    a, r = os.path.abspath(path), os.path.realpath(path)
    return sorted({a, r}, key=len, reverse=True)


def norm(x, roots, key=None):
    if isinstance(x, str):
        for r in roots:
            x = x.replace(r, "<RUN>")
        x = CODE_COPY.sub(r"\1.py", x)
        if key in ERROR_KEYS:
            x = HEX.sub("0x?", x)
        return x
    if isinstance(x, dict):
        return {k: norm(v, roots, k) for k, v in x.items()}
    if isinstance(x, list):
        return [norm(v, roots, key) for v in x]
    return x


def diff_labels(a, b):
    """Top-level keys (plus the second key when the value is an object) whose values differ."""
    out = []
    for k in sorted(set(a) | set(b), key=str):
        if k in a and k in b and a[k] == b[k]:
            continue
        va, vb = a.get(k), b.get(k)
        if k in a and k in b and isinstance(va, dict) and isinstance(vb, dict):
            out += ["%s.%s" % (k, j) for j in sorted(set(va) | set(vb), key=str)
                    if j not in va or j not in vb or va[j] != vb[j]]
        else:
            out.append(str(k))
    return out


def trunc(x, n=160):
    s = compact(x)
    return s if len(s) <= n else s[: n - 3] + "..."


# ------------------------------------------------------------------------------------------------ reading
def load_side(out, task, kind):
    """shard.json, committed rows by seed and per-shard file facts of one run; TaskError on broken bookkeeping."""
    root = os.path.join(out, task, "shards", kind)
    sj = os.path.join(root, "shard.json")
    if not os.path.isfile(sj):
        raise TaskError("no %s (not a fixed-shard %s run of %s)" % (sj, kind, task))
    ident = read_json(sj)
    if ident.get("task") != task or (ident.get("kind") is not None and ident.get("kind") != kind):
        raise TaskError("%s is for task=%s kind=%s" % (sj, ident.get("task"), ident.get("kind")))
    size, base = ident.get("shard_size"), ident.get("shard_base")
    if not isinstance(size, int) or size < 1 or not isinstance(base, int):
        raise TaskError("%s has no valid shard_size/shard_base (%r, %r)" % (sj, size, base))
    rows, files = {}, {}
    for i, name in sorted(indexed(os.path.join(root, "done"), ".jsonl").items()):
        path = os.path.join(root, "done", name)
        rs, bad = read_jsonl(path)
        if bad:
            raise TaskError("%s: %d malformed line(s) in a committed shard" % (path, bad))
        files[i] = dict(index=i, file=os.path.relpath(path, out), sha256=sha256_file(path), rows=len(rs))
        lo, hi = base + i * size, base + (i + 1) * size
        for r in rs:
            s = r["seed"]
            if s in rows:
                raise TaskError("seed %d appears twice in the committed shards (%s)" % (s, path))
            if r.get("shard_index") != i or not lo <= s < hi:
                raise TaskError("seed %d in %s does not belong to shard %d (shard_index=%r)"
                                % (s, path, i, r.get("shard_index")))
            if r.get("shard_size") != size or r.get("shard_base") != base:
                raise TaskError("seed %d: row shard_size/base %r/%r differ from shard.json %r/%r"
                                % (s, r.get("shard_size"), r.get("shard_base"), size, base))
            meta = r.get("meta") or {}
            for k in IDENTITY_KEYS:
                if meta.get(k) != ident.get(k):
                    raise TaskError("seed %d: meta.%s=%r differs from shard.json %r" % (s, k, meta.get(k), ident.get(k)))
            if r.get("kind") != kind:
                raise TaskError("seed %d: row kind %r is not %s" % (s, r.get("kind"), kind))
            rows[s] = (i, r)
    return dict(root=root, shard_json=sj, ident=ident, size=size, base=base, rows=rows, files=files)


def prefix(side, first_shard):
    """(seeds of the hole-free prefix starting at base + first_shard*size, gap dict or None)."""
    start = side["base"] + first_shard * side["size"]
    have = side["rows"]
    seeds = []
    s = start
    while s in have:
        seeds.append(s)
        s += 1
    later = sorted(x for x in have if x > s)
    if not later and (s - side["base"]) % side["size"] == 0:
        return seeds, None  # ran to the end of the committed shards
    i = (s - side["base"]) // side["size"]
    kind = "missing_shard" if i not in side["files"] else "missing_seed"
    return seeds, dict(at_seed=s, shard=i, kind=kind, committed_after=sorted(j for j in side["files"] if j > i),
                       seeds_after=len(later))


def instr_ok(r):
    x = r.get("instruction")
    return isinstance(x, str) and bool(x.strip())


# ------------------------------------------------------------------------------------------------ one task
def freeze_task(a, task, tool_sha):
    t0 = time.time()
    A = load_side(a.survey_out, task, a.kind)
    ident = A["ident"]
    seeds, gap = prefix(A, a.first_shard)
    if gap:
        say("EVLIST_GAP task=%s at_seed=%d shard=%d kind=%s usable_seeds=%d committed_shards_after=%s seeds_after=%d "
            "(the prefix ends here)" % (task, gap["at_seed"], gap["shard"], gap["kind"], len(seeds),
                                        compact(gap["committed_after"]), gap["seeds_after"]))
    if not seeds:
        raise TaskError("no committed seed at the start of shard %d (seed %d)"
                        % (a.first_shard, A["base"] + a.first_shard * A["size"]))
    walked, selected, noinstr = [], [], []
    for s in seeds:
        if len(selected) >= a.n:
            break
        i, r = A["rows"][s]
        st, ok = r.get("status"), r.get("success")
        if st not in STATUSES:
            raise TaskError("seed %d has status %r in a committed shard" % (s, st))
        if bool(ok) != (st == "success"):
            raise TaskError("seed %d: status %r and success %r disagree" % (s, st, ok))
        walked.append(s)
        if not ok:
            continue
        if not instr_ok(r):
            noinstr.append(s)
            continue
        inner = r.get("info")
        if not isinstance(inner, dict) or not isinstance(inner.get("info"), dict):
            raise TaskError("seed %d succeeded with an instruction but its row has no info.info dict" % s)
        selected.append(dict(seed=s, instruction=r["instruction"], info=inner["info"], shard_index=i,
                             shard_pos=r.get("shard_pos")))
    if noinstr:
        for s in noinstr[:SHOW]:
            r = A["rows"][s][1]
            say("EVLIST_NOINSTR task=%s seed=%d instruction=%s instruction_meta=%s"
                % (task, s, trunc(r.get("instruction")), trunc(r.get("instruction_meta"), 300)))
        raise TaskError("%d successful seed(s) without an instruction string: %s"
                        % (len(noinstr), compact(noinstr[:SHOW])))
    later_noinstr = [s for s in seeds[len(walked):] if A["rows"][s][1].get("success") and not instr_ok(A["rows"][s][1])]
    if later_noinstr:
        say("EVLIST_NOTE task=%s successful_without_instruction_after_cut=%s (not walked, list unaffected)"
            % (task, compact(later_noinstr[:SHOW])))
    complete = len(selected) >= a.n

    # ---- check against the other run
    check = None
    if a.check_against:
        B = load_side(a.check_against, task, a.kind)
        ra, rb = roots_of(os.path.dirname(a.survey_out)), roots_of(os.path.dirname(a.check_against))
        id_diff = {k: [ident.get(k), B["ident"].get(k)] for k in IDENTITY_KEYS if ident.get(k) != B["ident"].get(k)}
        bad, other = [], {}
        for s in walked:
            ia, x = A["rows"][s]
            if s not in B["rows"]:
                bad.append(dict(seed=s, fields=["<absent in check run>"]))
                continue
            ib, y = B["rows"][s]
            nx, ny = norm({k: x.get(k) for k in REQUIRED}, ra), norm({k: y.get(k) for k in REQUIRED}, rb)
            if nx != ny:
                bad.append(dict(seed=s, fields=diff_labels(nx, ny),
                                a={k: trunc(nx[k], 120) for k in diff_labels_top(nx, ny)},
                                b={k: trunc(ny[k], 120) for k in diff_labels_top(nx, ny)}))
                continue
            fx, fy = norm(strip(x, EXCLUDED_ROW), ra), norm(strip(y, EXCLUDED_ROW), rb)
            if fx != fy:
                other[str(s)] = diff_labels(fx, fy)
        used_b = sorted({B["rows"][s][0] for s in walked if s in B["rows"]})
        check = dict(dir=os.path.abspath(a.check_against), seeds_checked=len(walked), required_fields=list(REQUIRED),
                     excluded_row_fields=list(EXCLUDED_ROW), identity_diff=id_diff, mismatches=bad,
                     other_fields_differing=other,
                     shard_files=[B["files"][i] for i in used_b],
                     result="identical" if not bad and not id_diff else "mismatch")
        if id_diff:
            say("EVLIST_MISMATCH task=%s shard_json_identity=%s" % (task, trunc(id_diff, 600)))
        for m in bad[:SHOW]:
            say("EVLIST_MISMATCH task=%s seed=%d fields=%s a=%s b=%s"
                % (task, m["seed"], ",".join(m["fields"]), trunc(m.get("a"), 300), trunc(m.get("b"), 300)))
        if other:
            say("EVLIST_CHECK_NOTE task=%s seeds_with_other_fields_differing=%d fields=%s (not blocking)"
                % (task, len(other), compact(sorted({f for v in other.values() for f in v}))[:400]))
        if check["result"] != "identical":
            raise TaskError("check against %s: %d seed(s) differ%s" % (
                check["dir"], len(bad), ", shard.json identity differs" if id_diff else ""))

    # ---- the list
    tried = []
    for s in walked:
        i, r = A["rows"][s]
        e = dict(seed=s, status=r.get("status"), success=bool(r.get("success")), shard_index=i,
                 shard_pos=r.get("shard_pos"), selected=bool(r.get("success")) and instr_ok(r))
        if not r.get("success"):
            for k in FAIL_FIELDS:
                if k in r:
                    v = r[k]
                    e[k] = v[:300] if isinstance(v, str) else v
        tried.append(e)
    used = sorted({A["rows"][s][0] for s in walked})
    gens, fixp = [], []
    for s in walked:
        m = A["rows"][s][1].get("meta") or {}
        g = m.get("instruction_generator")
        if A["rows"][s][1].get("success") and g not in gens:
            gens.append(g)
        if m.get("fix_profile") not in fixp:
            fixp.append(m.get("fix_profile"))
    source = dict(
        survey_out=os.path.abspath(a.survey_out), kind=a.kind, shard_size=A["size"], shard_base=A["base"],
        first_shard=a.first_shard, shards_used=used, gap=gap, robotwin_tree=ident.get("robotwin_tree"),
        fix_profile_sha256=ident.get("fix_profile_sha256"), embodiment=ident.get("embodiment"),
        shard_json=ident, shard_json_sha256=sha256_file(A["shard_json"]),
        shard_files=[A["files"][i] for i in used], check_against=check["dir"] if check else None,
        check=check, instruction_generator=gens, fix_profile_paths=fixp,
        selection="seeds ascending from base + first_shard*shard_size without a hole; selected iff status success "
                  "and a non-empty instruction string (survey.py: generate_episode_descriptions(task, [info['info']], "
                  "1, seed=seed), random.Random(f'{seed}:select').choice of 'seen'); stop at N",
        tool=dict(name="evlist_freeze.py", sha256=tool_sha, argv=sys.argv[1:], python=sys.version.split()[0]),
        created_utc=utc_now(), host=socket.gethostname(), complete=complete)
    lst = dict(
        schema=SCHEMA, task=task, task_config=ident.get("config"), seed_start=seeds[0], want=a.n, max_tries=None,
        partition="survey.py fixed shards size %d base %d, committed shards %s, seeds ascending"
                  % (A["size"], A["base"], compact(used)),
        instruction=dict(generator="generate_episode_descriptions", max_descriptions=1, type="seen",
                         select="random.Random(f'{seed}:select').choice", config_eval_instruction=None,
                         made_by="survey.py expert (fixed shards)"),
        official_script_sha256=None, fix_profile=fixp[0] if len(fixp) == 1 else fixp,
        complete=complete, tried=tried, selected=selected, source=source, wall_s=round(time.time() - t0, 2))
    return lst


def diff_labels_top(a, b):
    return [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--survey-out", required=True)
    ap.add_argument("--check-against")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="expert")
    ap.add_argument("--first-shard", type=int, default=0)
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    tasks = [t for t in a.tasks.split(",") if t]
    ok_name = re.compile(r"^[A-Za-z0-9._-]+$")
    if not tasks or len(set(tasks)) != len(tasks) or not all(ok_name.match(t) for t in tasks + [a.kind]):
        say("EVLIST_FATAL usage: bad or repeated task names %r / kind %r" % (a.tasks, a.kind))
        return 2
    if a.n < 1 or a.first_shard < 0:
        say("EVLIST_FATAL usage: --n must be >= 1 and --first-shard >= 0")
        return 2
    a.survey_out = os.path.abspath(a.survey_out)
    if a.check_against:
        a.check_against = os.path.abspath(a.check_against)
    for d in [a.survey_out] + ([a.check_against] if a.check_against else []):
        if not os.path.isdir(d):
            say("EVLIST_FATAL usage: missing dir %s" % d)
            return 2
    if a.check_against and os.path.realpath(a.check_against) == os.path.realpath(a.survey_out):
        say("EVLIST_FATAL usage: --check-against is the same dir as --survey-out")
        return 2
    pre = os.path.join(os.path.abspath(a.out), "precheck")
    mpath = os.path.join(pre, "manifest.json")
    if os.path.lexists(mpath):
        say("EVLIST_FATAL manifest exists, nothing written: %s" % mpath)
        return 2
    tool_sha = sha256_file(os.path.abspath(__file__))
    say("EVLIST_START survey_out=%s check_against=%s kind=%s tasks=%s n=%d first_shard=%d out=%s tool_sha256=%s python=%s"
        % (a.survey_out, a.check_against or "-", a.kind, ",".join(tasks), a.n, a.first_shard, pre, tool_sha,
           sys.version.split()[0]))
    os.makedirs(pre, exist_ok=True)
    manifest = dict(schema=1, created_utc=utc_now(), survey_out=a.survey_out, check_against=a.check_against,
                    kind=a.kind, n=a.n, first_shard=a.first_shard, tool_sha256=tool_sha, tasks={})
    n_ok, refused, failed = 0, False, False
    for task in tasks:
        try:
            lst = freeze_task(a, task, tool_sha)
        except TaskError as e:
            failed = True
            say("EVLIST_FATAL task=%s %s" % (task, str(e)[:900]))
            manifest["tasks"][task] = dict(written=False, reason=str(e)[:900])
            continue
        except (OSError, ValueError) as e:
            failed = True
            say("EVLIST_FATAL task=%s %s: %s" % (task, type(e).__name__, str(e)[:600]))
            manifest["tasks"][task] = dict(written=False, reason="%s: %s" % (type(e).__name__, str(e)[:600]))
            continue
        tdir = os.path.join(pre, task)
        os.makedirs(tdir, exist_ok=True)
        lpath = os.path.join(tdir, "list.json")
        if not write_new(lpath, lst):
            refused = True
            say("EVLIST_FATAL task=%s list exists, not overwritten: %s" % (task, lpath))
            manifest["tasks"][task] = dict(written=False, reason="list.json exists, not overwritten")
            continue
        sha = sha256_file(lpath)
        sel = [e["seed"] for e in lst["selected"]]
        tried = lst["tried"]
        checked = int(bool(lst["source"]["check"]) and lst["source"]["check"]["result"] == "identical")
        manifest["tasks"][task] = dict(
            written=True, list=os.path.relpath(lpath, os.path.abspath(a.out)), list_sha256=sha,
            selected=len(sel), tried=len(tried), first_seed=tried[0]["seed"], last_seed=tried[-1]["seed"],
            last_selected=sel[-1] if sel else None, complete=lst["complete"], checked=bool(checked),
            gap=lst["source"]["gap"], selected_seeds=sel)
        say("EVLIST task=%s selected=%d/%d tried=%d first=%d last=%d complete=%d list_sha256=%s checked=%d"
            % (task, len(sel), a.n, len(tried), tried[0]["seed"], tried[-1]["seed"], int(lst["complete"]), sha,
               checked))
        if lst["complete"]:
            n_ok += 1
    if write_new(mpath, manifest):
        say("EVLIST_MANIFEST path=%s sha256=%s tasks_written=%d" % (
            mpath, sha256_file(mpath), sum(1 for v in manifest["tasks"].values() if v["written"])))
    else:
        refused = True
        say("EVLIST_FATAL manifest appeared meanwhile, not overwritten: %s" % mpath)
    say("EVLIST_TOTAL tasks_ok=%d/%d" % (n_ok, len(tasks)))
    if refused:
        return 2
    return 0 if n_ok == len(tasks) and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
