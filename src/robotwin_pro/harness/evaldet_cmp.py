"""evaldet_cmp.py <pass dir A> <pass dir B> [--tasks t1,t2] [--json <report>]   (standard library only)

Compares two rollout passes of evaldet_client.py (<pass dir>/<task>/seed-<seed>.jsonl, episodes.jsonl) and the
server logs of evaldet_server.py (<pass dir>/<task>/server-infer.jsonl).
Per task and seed: the records are walked in order; the first differing record gives the layer
  image (camera colour sent to the policy) | state (joint state sent) | prompt | action (chunk returned by the policy)
  | action_exec (executed action) | simstate (scene state after a step) | end (status/success/steps) | meta |
  sequence (record kinds differ) | length (one file ends earlier)
with its index (obs o / call c / step t), the take_action count, and the max |a-b| over the floats stored there.
Server: per (seed, call index): same inputs and same noise but different output = inference nondeterministic;
different inputs = upstream divergence; same inputs, different noise = sampling differs.
Lines: EVALDET_CMP, EVALDET_CMPSRV, EVALDET_CMP_TASK, EVALDET_CMP_TOTAL.
"""
import argparse
import json
import os
import sys
from itertools import zip_longest


def jl(path):
    out = []
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    out.append({"k": "unparsable"})
    return out


def maxabs(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
        return None
    return max(abs(x - y) for x, y in zip(a, b))


def first_div(ra, rb):
    """(None, n) when equal, else (info dict, index)."""
    for i, (a, b) in enumerate(zip_longest(ra, rb)):
        if a is None or b is None:
            r = a or b
            return {"kind": "length", "rec": f"{r.get('k')}", "side": "A" if b is None else "B", "line": i}, i
        if a.get("k") != b.get("k"):
            return {"kind": "sequence", "rec": f"{a.get('k')}/{b.get('k')}", "line": i}, i
        k = a["k"]
        info = {"line": i, "cnt": a.get("cnt", a.get("t"))}
        if k == "meta":
            if a.get("instruction") != b.get("instruction") or a.get("seed") != b.get("seed"):
                return dict(info, kind="meta", rec="meta"), i
        elif k == "obs":
            if a.get("img") != b.get("img"):
                cams = sorted(c for c in (a.get("img") or {}) if (a.get("img") or {}).get(c) != (b.get("img") or {}).get(c))
                return dict(info, kind="image", rec=f"obs#{a.get('o')}", cams=cams, state_equal=a.get("state_sha") == b.get("state_sha"),
                            maxabs_state=maxabs(a.get("state"), b.get("state"))), i
            if a.get("state_sha") != b.get("state_sha") or a.get("state_all_sha") != b.get("state_all_sha"):
                return dict(info, kind="state", rec=f"obs#{a.get('o')}", maxabs_state=maxabs(a.get("state"), b.get("state"))), i
            if a.get("prompt_sha") != b.get("prompt_sha"):
                return dict(info, kind="prompt", rec=f"obs#{a.get('o')}"), i
        elif k == "call":
            if a.get("act_sha") != b.get("act_sha") or a.get("act_shape") != b.get("act_shape"):
                ma = [m for m in (maxabs(a.get("act_first"), b.get("act_first")), maxabs(a.get("act_last"), b.get("act_last"))) if m is not None]
                return dict(info, kind="action", rec=f"call#{a.get('c')}", shape=f"{json.dumps(a.get('act_shape'), separators=(',', ':'))}/{json.dumps(b.get('act_shape'), separators=(',', ':'))}",
                            maxabs_first_last=max(ma) if ma else None), i
        elif k == "step":
            if a.get("a_sha") != b.get("a_sha"):
                return dict(info, kind="action_exec", rec=f"step#{a.get('t')}"), i
            if a.get("sim") != b.get("sim"):
                m = maxabs(a.get("qpos"), b.get("qpos"))
                return dict(info, kind="simstate", rec=f"step#{a.get('t')}", maxabs_qpos=m, robot_qpos_equal=m == 0.0), i
        elif k == "end":
            for f in ("status", "success", "steps", "calls"):
                if a.get(f) != b.get(f):
                    return dict(info, kind="end", rec=f"end.{f}", a=a.get(f), b=b.get(f)), i
    return None, len(ra)


def fmt(d):
    return " ".join(f"{k}={json.dumps(v, separators=(',', ':'), sort_keys=True) if isinstance(v, (list, dict)) else v}" for k, v in d.items())


def cmp_server(ta, tb):
    """{seed: stats} from the two server logs of one task."""
    def index(rows):
        out = {}
        for r in rows or []:
            c = r.get("case") or {}
            out[(c.get("seed"), c.get("episode"), r.get("call"))] = r
        return out
    ia, ib = index(jl(os.path.join(ta, "server-infer.jsonl"))), index(jl(os.path.join(tb, "server-infer.jsonl")))
    res = {}
    for key in sorted(set(ia) | set(ib), key=lambda k: tuple(-1 if x is None else x for x in k)):
        s = res.setdefault(key[0], {"calls_a": 0, "calls_b": 0, "same_in_same_out": 0, "same_in_diff_out": 0, "diff_in": 0,
                                    "noise_diff": 0, "first_same_in_diff_out": None, "first_diff_in": None})
        a, b = ia.get(key), ib.get(key)
        s["calls_a"] += a is not None
        s["calls_b"] += b is not None
        if a is None or b is None:
            continue
        if a.get("inputs") != b.get("inputs"):
            s["diff_in"] += 1
            if s["first_diff_in"] is None:
                s["first_diff_in"] = key[2]
                s["first_diff_in_keys"] = sorted(k for k in set(a["inputs"]) | set(b["inputs"]) if a["inputs"].get(k) != b["inputs"].get(k))
        elif a.get("noise_sha") != b.get("noise_sha") or a.get("rng_sha") != b.get("rng_sha"):
            s["noise_diff"] += 1
        elif a.get("out_sha") == b.get("out_sha"):
            s["same_in_same_out"] += 1
        else:
            s["same_in_diff_out"] += 1
            if s["first_same_in_diff_out"] is None:
                s["first_same_in_diff_out"] = key[2]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tasks")
    ap.add_argument("--json")
    o = ap.parse_args(argv)
    tasks = o.tasks.split(",") if o.tasks else sorted(
        {d for p in (o.a, o.b) if os.path.isdir(p) for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))})
    tot = {"tasks": 0, "seeds": 0, "equal": 0, "differ": 0, "missing": 0, "kinds": {}, "srv_calls": 0, "srv_same_in_same_out": 0,
           "srv_same_in_diff_out": 0, "srv_diff_in": 0, "srv_noise_diff": 0, "succ_a": 0, "succ_b": 0}
    report = {"a": os.path.abspath(o.a), "b": os.path.abspath(o.b), "tasks": {}}
    for t in tasks:
        ta, tb = os.path.join(o.a, t), os.path.join(o.b, t)
        tot["tasks"] += 1
        names = sorted({n for d in (ta, tb) if os.path.isdir(d) for n in os.listdir(d) if n.startswith("seed-") and n.endswith(".jsonl")},
                       key=lambda n: int(n[5:-6]) if n[5:-6].isdigit() else -1)
        epa = {r.get("seed"): r for r in (jl(os.path.join(ta, "episodes.jsonl")) or [])}
        epb = {r.get("seed"): r for r in (jl(os.path.join(tb, "episodes.jsonl")) or [])}
        srv = cmp_server(ta, tb)
        tr = report["tasks"][t] = {}
        teq = tdiff = 0
        for n in names:
            seed = int(n[5:-6])
            tot["seeds"] += 1
            ra, rb = jl(os.path.join(ta, n)), jl(os.path.join(tb, n))
            ea, eb = epa.get(seed, {}), epb.get(seed, {})
            tot["succ_a"] += bool(ea.get("success"))
            tot["succ_b"] += bool(eb.get("success"))
            head = {"task": t, "seed": seed}
            if ra is None or rb is None:
                tot["missing"] += 1
                line = dict(head, equal="missing", side="A" if ra is None else "B")
            else:
                d, nrec = first_div(ra, rb)
                da, db = ea.get("digests") or {}, eb.get("digests") or {}
                dig = "".join("1" if da.get(s) == db.get(s) and da.get(s) else "0" for s in ("img", "state", "act", "sim"))
                common = {"succ": f"{int(bool(ea.get('success')))}/{int(bool(eb.get('success')))}", "steps": f"{ea.get('steps')}/{eb.get('steps')}",
                          "status": f"{ea.get('status')}/{eb.get('status')}", "dig_eq_img_state_act_sim": dig}
                if d is None:
                    tot["equal"] += 1
                    teq += 1
                    line = dict(head, equal=1, records=nrec, **common)
                else:
                    tot["differ"] += 1
                    tdiff += 1
                    tot["kinds"][d["kind"]] = tot["kinds"].get(d["kind"], 0) + 1
                    line = dict(head, equal=0, first=d.pop("kind"), at=d.pop("rec"), **d, **common)
            s = srv.get(seed)
            if s:
                tot["srv_calls"] += min(s["calls_a"], s["calls_b"])
                for k in ("same_in_same_out", "same_in_diff_out", "diff_in", "noise_diff"):
                    tot["srv_" + k] += s[k]
            tr[str(seed)] = {"client": line, "server": s}
            print("EVALDET_CMP " + fmt(line), flush=True)
            if s:
                print("EVALDET_CMPSRV " + fmt(dict(head, **s)), flush=True)
            elif os.path.isfile(os.path.join(ta, "server-infer.jsonl")) or os.path.isfile(os.path.join(tb, "server-infer.jsonl")):
                print("EVALDET_CMPSRV " + fmt(dict(head, calls="none_logged")), flush=True)
        print(f"EVALDET_CMP_TASK task={t} seeds={len(names)} equal={teq} differ={tdiff}", flush=True)
    print("EVALDET_CMP_TOTAL " + fmt(tot), flush=True)
    if o.json:
        report["total"] = tot
        with open(o.json + ".tmp", "w") as f:
            json.dump(report, f, indent=1, sort_keys=True)
        os.replace(o.json + ".tmp", o.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
