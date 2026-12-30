#!/usr/bin/env python3
"""evlist_assemble.py --evaldet <runs/evaldet dir> --out <label> --source <label>[=t1,t2,...] [--source ...]
                      [--expect N] [--dry]

Assembles one evaluation-list label (e.g. v1list50) from lists that were already frozen under other labels (v1list1,
the staging labels written by evlist_freeze.py). Standard library only, Python 3.6+, run with `python3 -I`.

For every --source label it reads <evaldet>/<label>/precheck/manifest.json (written by evlist_freeze.py) and takes
the tasks named after `=` (default: every task in that manifest). A task is taken only when the manifest says
written=true and complete=true; its list.json must have exactly the SHA-256 the manifest records (list_sha256).
The file is copied byte for byte to <evaldet>/<out>/precheck/<task>/list.json through a temporary file and a rename,
and read back: the copy must have the same SHA-256. Nothing existing is overwritten: the job refuses to start when
<out>/precheck/manifest.json or any <out>/precheck/<task> to be written exists. A task named by two sources, a task
named explicitly but missing, incomplete or with a hash mismatch is an error. Tasks of a source taken by default that
are incomplete are skipped and listed (they need more seeds or go to the triage queue).
Finally writes <out>/precheck/manifest.json (schema 1, kind "assembled"): per task the source label, source path,
list_sha256, selected/tried/first/last/complete/checked as in the source manifest, and the source manifest's SHA-256.
--expect N: exit 1 unless exactly N tasks were assembled. --dry: checks and prints, writes nothing.
Lines: EVASM_START, EVASM_SOURCE, EVASM task=.. (one per assembled task), EVASM_SKIP, EVASM_FATAL, EVASM_MANIFEST,
EVASM_TOTAL. Exit 0 all good, 1 skipped/expect mismatch (lists written), 2 error (nothing written).

asm2 version (2026-12-10, for v2list50; the copy in the parent code/ dir assembled v1list50 and is unchanged):
- a source label may itself be an assembled label (manifest kind "assembled", e.g. v1list50): its tasks count as written
  when the manifest names their list; the entry keeps the chain (origin_label / origin_path of the earlier assembly).
- per task the manifest also records `screening`, read from the list.json itself (source.* written by evlist_freeze.py):
  robotwin_tree, fix_profile_sha256, fix_profile (path of the profile file the survey rows name), survey_out,
  check_against, shard_size, shard_base; fields a list does not have are null. EVASM lines print tree= and fix= (12 hex).
- --want <label>=<tree>:<fix sha256> (repeatable): every task taken from that label must have exactly that screening
  tree and fix-profile SHA-256, otherwise it is an error (nothing written).
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

OK_NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def say(s):
    print(s, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def okname(s):
    return bool(s) and set(s) <= OK_NAME


def screening(path):
    """Screening provenance of a frozen list (evlist_freeze.py schema 2 `source`); missing fields are None."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return {}
    s = d.get("source") or {}
    return dict(robotwin_tree=s.get("robotwin_tree"), fix_profile_sha256=s.get("fix_profile_sha256"),
                fix_profile=d.get("fix_profile"), survey_out=s.get("survey_out"), check_against=s.get("check_against"),
                shard_size=s.get("shard_size"), shard_base=s.get("shard_base"), list_schema=d.get("schema"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaldet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--expect", type=int)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--want", action="append", default=[])
    a = ap.parse_args()
    screen_want = {}
    for w in a.want:
        lab, _, tf = w.partition("=")
        tr, _, fx = tf.partition(":")
        if not okname(lab) or not tr or not fx:
            say("EVASM_FATAL bad --want %s (label=tree:fix_sha256)" % w)
            return 2
        screen_want[lab] = (tr, fx)
    root = os.path.abspath(a.evaldet)
    if not okname(a.out):
        say("EVASM_FATAL bad --out %s" % a.out)
        return 2
    pre = os.path.join(root, a.out, "precheck")
    mpath = os.path.join(pre, "manifest.json")
    say("EVASM_START evaldet=%s out=%s sources=%s dry=%d tool_sha256=%s python=%s" % (
        root, a.out, ";".join(a.source), int(a.dry), sha(os.path.abspath(__file__)), sys.version.split()[0]))
    if os.path.lexists(mpath):
        say("EVASM_FATAL exists, nothing written: %s" % mpath)
        return 2
    plan, skipped, errors = {}, [], []
    srcinfo = {}
    for spec in a.source:
        label, _, names = spec.partition("=")
        if not okname(label) or label == a.out:
            errors.append("bad source label %r" % label)
            continue
        smp = os.path.join(root, label, "precheck", "manifest.json")
        try:
            man = json.load(open(smp))
        except (OSError, ValueError) as e:
            errors.append("source %s: manifest unreadable: %s" % (label, e))
            continue
        msha = sha(smp)
        srcinfo[label] = dict(manifest=smp, manifest_sha256=msha)
        tasks = man.get("tasks", {})
        assembled = man.get("kind") == "assembled"
        explicit = [t for t in names.split(",") if t] if names else None
        say("EVASM_SOURCE label=%s kind=%s manifest_sha256=%s tasks_in_manifest=%d taking=%s" % (
            label, man.get("kind") or "frozen", msha, len(tasks), ",".join(explicit) if explicit else "all-complete"))
        for t in (explicit if explicit is not None else sorted(tasks)):
            v = tasks.get(t)
            if v is not None and assembled:
                v = dict(v, written=bool(v.get("list")))
            if not okname(t):
                errors.append("bad task name %r" % t)
                continue
            why = None
            if v is None:
                why = "not in the manifest"
            elif not v.get("written"):
                why = "not written: %s" % (v.get("reason") or "")[:200]
            elif not v.get("complete"):
                why = "incomplete: selected=%s tried=%s" % (v.get("selected"), v.get("tried"))
            if why:
                if explicit is not None:
                    errors.append("%s/%s %s" % (label, t, why))
                else:
                    skipped.append((label, t, why))
                continue
            if t in plan:
                errors.append("task %s in two sources: %s and %s" % (t, plan[t]["source_label"], label))
                continue
            src = os.path.join(root, label, "precheck", t, "list.json")
            want = v.get("list_sha256")
            try:
                got = sha(src)
            except OSError as e:
                errors.append("%s/%s list unreadable: %s" % (label, t, e))
                continue
            if got != want:
                errors.append("%s/%s sha256 %s != manifest %s" % (label, t, got, want))
                continue
            dst = os.path.join(pre, t)
            if os.path.lexists(dst):
                errors.append("exists, not overwritten: %s" % dst)
                continue
            scr = screening(src)
            if label in screen_want and (scr.get("robotwin_tree"), scr.get("fix_profile_sha256")) != screen_want[label]:
                errors.append("%s/%s screened on tree %s with fix profile %s, want %s:%s" % (
                    label, t, scr.get("robotwin_tree"), scr.get("fix_profile_sha256"), screen_want[label][0], screen_want[label][1]))
                continue
            plan[t] = dict(source_label=label, source=src, list_sha256=got, selected=v.get("selected"),
                           tried=v.get("tried"), first_seed=v.get("first_seed"), last_seed=v.get("last_seed"),
                           last_selected=v.get("last_selected"), complete=v.get("complete"), checked=v.get("checked"),
                           source_manifest_sha256=msha, screening=scr)
            if assembled:
                plan[t].update(origin_label=v.get("source_label"), origin_path=v.get("source_path"))
    for label, t, why in skipped:
        say("EVASM_SKIP source=%s task=%s %s" % (label, t, why))
    if errors:
        for e in errors:
            say("EVASM_FATAL %s" % e)
        say("EVASM_TOTAL assembled=0 skipped=%d errors=%d (nothing written)" % (len(skipped), len(errors)))
        return 2
    for t in sorted(plan):
        p = plan[t]
        if not a.dry:
            d = os.path.join(pre, t)
            os.makedirs(d)
            tmp = os.path.join(d, ".list.json.tmp.%d" % os.getpid())
            with open(p["source"], "rb") as f, open(tmp, "wb") as g:
                g.write(f.read())
                g.flush()
                os.fsync(g.fileno())
            os.rename(tmp, os.path.join(d, "list.json"))
            back = sha(os.path.join(d, "list.json"))
            if back != p["list_sha256"]:
                say("EVASM_FATAL task=%s copy reads back as %s, want %s" % (t, back, p["list_sha256"]))
                return 2
            p["list"] = os.path.join(t, "list.json")
        say("EVASM task=%s source=%s list_sha256=%s selected=%s tried=%s checked=%s tree=%s fix=%s%s" % (
            t, p["source_label"], p["list_sha256"], p["selected"], p["tried"], p["checked"],
            (p["screening"].get("robotwin_tree") or "-")[:12], (p["screening"].get("fix_profile_sha256") or "-")[:12],
            " (dry)" if a.dry else ""))
    rc = 0 if not skipped else 1
    if a.expect is not None and a.expect != len(plan):
        say("EVASM_EXPECT want=%d got=%d" % (a.expect, len(plan)))
        rc = 1
    if not a.dry:
        man = dict(schema=1, kind="assembled", label=a.out,
                   created_utc=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                   tool_sha256=sha(os.path.abspath(__file__)), sources=srcinfo,
                   skipped=[dict(source=l, task=t, why=w) for l, t, w in skipped],
                   tasks={t: dict({k: v for k, v in p.items() if k != "source"}, source_path=p["source"])
                          for t, p in sorted(plan.items())})
        tmp = mpath + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as f:
            json.dump(man, f, indent=1, sort_keys=True)
        if os.path.lexists(mpath):
            os.remove(tmp)
            say("EVASM_FATAL manifest appeared meanwhile, not overwritten: %s" % mpath)
            return 2
        os.rename(tmp, mpath)
        say("EVASM_MANIFEST path=%s sha256=%s tasks=%d" % (mpath, sha(mpath), len(plan)))
    say("EVASM_TOTAL assembled=%d skipped=%d errors=0%s" % (len(plan), len(skipped), " dry" if a.dry else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
