#!/usr/bin/env python3
"""evident.py: identity checks of an evaluation run of evaldet_job.sh (standard library only, Python 3.6+, python3 -I).
Written 2026-12-11 (round 2 prep). It reads files and writes only the --out / --ident JSON; it never touches the
simulator, the policy or the list itself, so it cannot change any evaluation number.

  check --list <list.json> --task T --task-config C --list-label L --tree-name N --tree-hash H --fix-file F --fix-sha S
        [--manifest <list label>/precheck/manifest.json] [--allow-mismatch 0|1] [--out <ident.json>]
      Which tree and fix profile the frozen list was screened on, against the tree / profile of this evaluation.
      List side: list.json (evlist_freeze.py schema 2) source.robotwin_tree (HEAD^{tree} of the screening checkout) and
      source.fix_profile_sha256; a list without them (evaldet_client.py precheck, schema 1) is "unknown" and counts as
      a mismatch. Eval side: --tree-hash (HEAD^{tree} that check_tree verified) and --fix-sha (SHA-256 of the packed
      profile the job verified). task and task_config must equal the list's (as evaldet_client.py rollout requires).
      Integrity (never overridable): when --manifest exists and names the task, its list_sha256 must equal the list's
      SHA-256 and its `screening` (asm2 manifests) must agree with the list's source fields.
      Prints one EVALDET_LISTID line. Exit 0 match, 0 mismatch with --allow-mismatch 1 (verdict=override; both sides
      are in the line and in --out), 3 mismatch without it (verdict=refused), 4 integrity error / unreadable list.
  ckpt --ident <ident.json> --record <server ckpt jsonl> --requested-dir D --requested-step S --kind official|own
      Adds the checkpoint section to ident.json (atomic rewrite): the request (dir, step, kind) and what the policy
      server actually loaded, from the JSON lines evaldet_server.py appends to $EVALDET_CKPT_LOG (restore_params:
      the params path opened, realpath; create_trained_policy: checkpoint dir; normalize.load: norm-stats dir).
      loaded_step = name of the loaded checkpoint dir when it is a number. loaded_matches_request = realpath of the
      loaded checkpoint dir equals realpath(D/S). Prints one EVALDET_CKPT line. Exit 0 (also with no record yet:
      loaded=null; the job calls it again after the client).
"""
import argparse
import hashlib
import json
import os
import sys
import time


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def short(x, n=12):
    return (x or "-")[:n] if isinstance(x, str) or x is None else str(x)


def list_side(path):
    raw = open(path, "rb").read()
    d = json.loads(raw.decode())
    s = d.get("source") if isinstance(d.get("source"), dict) else {}
    return dict(path=os.path.abspath(path), sha256=hashlib.sha256(raw).hexdigest(), schema=d.get("schema"),
                task=d.get("task"), task_config=d.get("task_config"), robotwin_tree=s.get("robotwin_tree"),
                fix_profile_sha256=s.get("fix_profile_sha256"), fix_profile=d.get("fix_profile"),
                survey_out=s.get("survey_out"), selected=len(d.get("selected") or []), complete=d.get("complete"))


def do_check(a):
    problems, integrity = [], []
    try:
        L = list_side(a.list)
    except (OSError, ValueError) as e:
        print("EVALDET_LISTID task=%s list=%s verdict=error problems=[%s]" % (a.task, a.list, ("unreadable list: %s" % e)[:300]), flush=True)
        return 4
    man = None
    if a.manifest and os.path.isfile(a.manifest):
        try:
            mobj = json.load(open(a.manifest))
            ent = (mobj.get("tasks") or {}).get(a.task)
            man = dict(path=os.path.abspath(a.manifest), sha256=sha256_file(a.manifest), kind=mobj.get("kind"),
                       entry_present=ent is not None)
            if ent is None:
                integrity.append("task not in manifest")
            else:
                man["list_sha256"] = ent.get("list_sha256")
                if ent.get("list_sha256") and ent["list_sha256"] != L["sha256"]:
                    integrity.append("list sha256 %s != manifest %s" % (L["sha256"][:12], ent["list_sha256"][:12]))
                scr = ent.get("screening")
                if isinstance(scr, dict):
                    man["screening"] = dict(robotwin_tree=scr.get("robotwin_tree"), fix_profile_sha256=scr.get("fix_profile_sha256"))
                    for k in ("robotwin_tree", "fix_profile_sha256"):
                        if scr.get(k) != L[k]:
                            integrity.append("manifest screening %s %s != list %s" % (k, short(scr.get(k)), short(L[k])))
        except (OSError, ValueError) as e:
            integrity.append("manifest unreadable: %s" % e)
    if L["task"] != a.task or L["task_config"] != a.task_config:
        integrity.append("list is for %s/%s, not %s/%s" % (L["task"], L["task_config"], a.task, a.task_config))
    if not L["robotwin_tree"]:
        problems.append("list has no screening tree")
    elif L["robotwin_tree"] != a.tree_hash:
        problems.append("screening tree %s != eval tree %s" % (short(L["robotwin_tree"]), short(a.tree_hash)))
    if not L["fix_profile_sha256"]:
        problems.append("list has no screening fix-profile sha256")
    elif L["fix_profile_sha256"] != a.fix_sha:
        problems.append("screening fix profile %s != eval fix profile %s" % (short(L["fix_profile_sha256"]), short(a.fix_sha)))
    allow = a.allow_mismatch == "1"
    match = not problems
    verdict = "error" if integrity else "ok" if match else "override" if allow else "refused"
    ident = dict(schema=1, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), task=a.task,
                 task_config=a.task_config, list_label=a.list_label, list=L, manifest=man,
                 eval=dict(tree_name=a.tree_name, tree_hash=a.tree_hash, fix_profile_file=a.fix_file, fix_profile_sha256=a.fix_sha,
                           task_config=a.task_config),
                 list_match=match, allow_mismatch=allow, verdict=verdict, mismatch=problems, integrity=integrity,
                 tool=dict(name="evident.py", sha256=sha256_file(os.path.abspath(__file__))))
    print("EVALDET_LISTID task=%s list_label=%s list_sha256=%s list_tree=%s list_fix=%s eval_tree=%s eval_fix=%s eval_tree_name=%s "
          "eval_fix_file=%s task_config=%s list_match=%d allow_mismatch=%d verdict=%s mismatch=%s integrity=%s" % (
              a.task, a.list_label, L["sha256"], L["robotwin_tree"] or "unknown", L["fix_profile_sha256"] or "unknown",
              a.tree_hash, a.fix_sha, a.tree_name, a.fix_file, a.task_config, int(match), int(allow), verdict,
              json.dumps(problems), json.dumps(integrity)), flush=True)
    if a.out:
        atomic_json(a.out, ident)
    return 4 if integrity else 0 if (match or allow) else 3


def read_record(path):
    out = []
    if path and os.path.isfile(path):
        for ln in open(path, errors="replace"):
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    return out


def do_ckpt(a):
    ident = json.load(open(a.ident))
    recs = read_record(a.record)
    rp = [r for r in recs if r.get("fn") == "restore_params"]
    ct = [r for r in recs if r.get("fn") == "create_trained_policy"]
    ns = [r for r in recs if r.get("fn") == "normalize.load"]
    loaded_dir = None
    if rp:
        loaded_dir = os.path.dirname(rp[-1].get("realpath") or rp[-1].get("path") or "") or None
    elif ct:
        loaded_dir = ct[-1].get("realpath") or ct[-1].get("path")
    want = os.path.realpath(os.path.join(a.requested_dir, str(a.requested_step)))
    step = os.path.basename(loaded_dir) if loaded_dir else None
    ck = dict(requested_dir=a.requested_dir, requested_step=a.requested_step, kind=a.kind, requested_realpath=want,
              record=os.path.abspath(a.record) if a.record else None, record_lines=len(recs),
              loaded_dir=loaded_dir, loaded_step=int(step) if step and step.isdigit() else step,
              loaded_matches_request=(loaded_dir == want) if loaded_dir else None,
              restore_params=rp, create_trained_policy=ct, norm_stats=ns,
              updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    ident["checkpoint"] = ck
    atomic_json(a.ident, ident)
    print("EVALDET_CKPT task=%s kind=%s requested=%s/%s loaded_dir=%s loaded_step=%s loaded_matches_request=%s "
          "restore_params_calls=%d norm_stats=%s params_meta_sha256=%s ident=%s" % (
              ident.get("task"), a.kind, a.requested_dir, a.requested_step, loaded_dir, ck["loaded_step"],
              {True: 1, False: 0, None: "unknown"}[ck["loaded_matches_request"]], len(rp),
              (ns[-1].get("realpath") if ns else None), (rp[-1].get("meta_sha256") if rp else None), a.ident), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    c = sp.add_parser("check")
    for k in ("--list", "--task", "--task-config", "--list-label", "--tree-name", "--tree-hash", "--fix-file", "--fix-sha"):
        c.add_argument(k, required=True)
    c.add_argument("--manifest")
    c.add_argument("--allow-mismatch", default="0", choices=("0", "1"))
    c.add_argument("--out")
    k = sp.add_parser("ckpt")
    k.add_argument("--ident", required=True)
    k.add_argument("--record")
    k.add_argument("--requested-dir", required=True)
    k.add_argument("--requested-step", required=True)
    k.add_argument("--kind", required=True)
    a = ap.parse_args()
    if a.cmd == "check":
        return do_check(a)
    if a.cmd == "ckpt":
        return do_ckpt(a)
    ap.error("check or ckpt")


if __name__ == "__main__":
    sys.exit(main())
