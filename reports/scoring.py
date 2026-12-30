"""Summarize complete paired evaluations, including unstable setups."""

import csv
import io
import re
from collections import Counter

LABELS = {
    "baseline": "Baseline",
    "noise": "Image noise",
    "light": "Lighting",
    "camera": "Head camera",
    "robot": "Robot start",
    "background": "Background",
    "layout": "Layout",
    "language": "Language",
}
STATES = {"success", "failed", "unstable"}
FIELDS = ("by_condition", "by_task", "effects", "valid_effects", "episodes", "pairs")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pct(n, d):
    return round(100 * n / d, 4) if d else None


def count(condition, task, rows):
    n = len(rows)
    wins = sum(r["success"] for r in rows)
    missing = sum(r["status"] == "unstable" for r in rows)
    return dict(
        condition=condition,
        task=task,
        success=wins,
        n=n,
        policy_failed=n - wins - missing,
        unstable=missing,
        evaluated=n - missing,
        success_pct=pct(wins, n),
        evaluated_pct=pct(wins, n - missing),
        unstable_pct=pct(missing, n),
        inferences=sum(r["calls"] for r in rows),
        steps=sum(r["steps"] for r in rows),
    )


def contrast(condition, task, rows):
    transitions = Counter(r["transition"] for r in rows)
    n = len(rows)
    b = sum(r["baseline"] == "success" for r in rows)
    p = sum(r["perturbed"] == "success" for r in rows)
    m = transitions["unstable"]
    matched = transitions["lost"] + transitions["retained"]
    return dict(
        condition=condition,
        task=task,
        baseline=b,
        perturbed=p,
        n=n,
        delta_pp=pct(p - b, n),
        unstable=m,
        valid_n=n - m,
        valid_baseline=matched,
        valid_delta_pp=pct(p - matched, n - m),
        **{k: transitions[k] for k in ("retained", "lost", "gained", "both_failed")},
    )


def pair(b, r):
    flag = "unstable"
    if r["status"] != "unstable":
        flag = ("lost", "retained")[r["success"]] if b["success"] else ("both_failed", "gained")[r["success"]]
    return dict(
        condition=r["condition"],
        task=r["task"],
        seed=r["seed"],
        baseline=b["status"],
        perturbed=r["status"],
        transition=flag,
    )


def summarize(episodes):
    """Require the full 50 x 8 x 50 matrix, preserving the within-task order for comparison."""
    cells = {}
    for e in episodes:
        key = e["condition"], e["task"]
        require(key[0] in LABELS and re.fullmatch(r"[a-z0-9_]+", key[1]), "Unknown condition or task")
        require(
            all(type(e[k]) is int and e[k] >= 0 for k in ("seed", "steps", "calls")), "Invalid count or seed"
        )
        require(
            e["status"] in STATES
            and type(e["success"]) is int
            and e["success"] in (0, 1)
            and bool(e["success"]) == (e["status"] == "success"),
            "Invalid outcome",
        )
        if e["status"] == "unstable":
            require(
                key[0] in ("layout", "robot") and e["steps"] == e["calls"] == 0 and e["error"],
                "Invalid unstable setup",
            )
        else:
            require(e["calls"] == (e["steps"] + 49) // 50 > 0 and not e["error"], "Invalid policy episode")
        cells.setdefault(key, []).append(e)
    tasks = sorted({t for _, t in cells})
    require(len(tasks) == 50 and len(cells) == 400, "Missing task or condition")
    totals, by_task, pairs, effects, valid, ordered = [], [], [], [], [], []
    for c in LABELS:
        trials = []
        matched = []
        for t in tasks:
            base = cells["baseline", t]
            rows = cells[c, t]
            seeds = [r["seed"] for r in rows]
            require(
                len(rows) == len(set(seeds)) == 50 and seeds == [b["seed"] for b in base],
                f"Bad seed order: {c} {t}",
            )
            trials.extend(rows)
            by_task.append(count(c, t, rows))
            if c != "baseline":
                sub = [pair(b, r) for b, r in zip(base, rows, strict=True)]
                matched.extend(sub)
                effects.append(contrast(c, t, sub))
        ordered.extend(trials)
        totals.append(count(c, "all", trials))
        if matched:
            valid.append(contrast(c, "all", matched))
            pairs.extend(matched)
    return dict(
        by_condition=totals,
        by_task=by_task,
        episodes=ordered,
        pairs=pairs,
        effects=effects,
        valid_effects=valid,
    )


def table(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def write_tables(out, data):
    for k in FIELDS:
        rows = data[k]
        if data.get("synthetic"):
            rows = [dict(source="synthetic_demo", **row) for row in rows]
        (out / (k + ".csv")).write_bytes(table(rows))
