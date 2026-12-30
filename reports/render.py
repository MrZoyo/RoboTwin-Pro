"""Build the portable RoboTwin Pro benchmark report from the paired tables."""

import html
import json
import re
from pathlib import Path

TEMPLATE = Path(__file__).with_name("report.html")
CODES = {
    "baseline": "v6",
    "noise": "X01 · X08",
    "light": "X02 · X10",
    "camera": "X03",
    "robot": "X04 · X12 · X16",
    "background": "X05 · X13",
    "layout": "X06 · X09",
    "language": "X14",
}


def _outcomes(data):
    """Keep the original per-task order. Join by identity, not by CSV row offsets."""
    episodes = {}
    for row in data["episodes"]:
        task = row["task"]
        case = episodes.setdefault(task, {}).setdefault(row["seed"], {})
        case[row["condition"]] = [row["status"], row["steps"], row["calls"], row.get("error")]
    for pair in data["pairs"]:
        case = episodes[pair["task"]][pair["seed"]]
        side = case[pair["condition"]]
        if case["baseline"][0] != pair["baseline"] or side[0] != pair["perturbed"]:
            raise ValueError(f"Inconsistent paired outcome for {pair['task']} seed {pair['seed']}")
    return {task: [[seed, case] for seed, case in cases.items()] for task, cases in episodes.items()}


def _scoreboard(rows, labels):
    base = next(r["success_pct"] for r in rows if r["condition"] == "baseline")
    cards = []
    for r in sorted(rows, key=lambda a: -a["success_pct"]):
        group = r["condition"]
        name = html.escape(labels[group])
        rate = r["success_pct"]
        change = rate - base
        delta = "—" if group == "baseline" else f"{change:+.2f}"
        built = "—" if r["evaluated_pct"] is None else f"{r['evaluated_pct']:.2f}%"
        cards.append(
            f'<tr class="{group}"><td>{name}</td>'
            f'<td><div class="meter"><span><i style="width:{rate:.2f}%"></i></span>'
            f"<strong>{rate:.2f}%</strong></div></td>"
            f"<td>{r['success']:,} / {r['n']:,}</td>"
            f'<td class="{"down" if change < 0 else ""}">{delta}</td>'
            f"<td>{r['unstable']:,}</td>"
            f'<td title="{r["success"]:,} successes / {r["evaluated"]:,} stable scenes">{built}</td>'
            f"<td>{r['inferences']:,}</td></tr>"
        )
    return "\n".join(cards)


def render(data: dict, *, provenance: str = "NVIDIA") -> str:
    """Return one offline HTML file. All charts, data and CSV tools are embedded."""
    synthetic = data.get("synthetic", False)
    labels = data["labels"]
    rows = {r["condition"]: r for r in data["by_condition"]}
    base = rows["baseline"]
    worst = min((row for key, row in rows.items() if key != "baseline"), key=lambda row: row["success_pct"])
    slots = sum(r["n"] for r in rows.values())
    built = sum(r["evaluated"] for r in rows.values())
    keys = ("labels", "by_condition", "by_task", "effects", "valid_effects")
    payload = {key: data[key] for key in keys if key in data}
    payload.update(codes=CODES, cases=_outcomes(data), synthetic=synthetic)
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    context = {
        "data": raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
        "rows": _scoreboard(rows.values(), labels),
        "units": f"{len(data['by_task']):,}",
        "slots": f"{slots:,}",
        "built": f"{built:,}",
        "calls": f"{sum(r['inferences'] for r in rows.values()):,}",
        "steps": f"{sum(r['steps'] for r in rows.values()):,}",
        "baseline": f"{base['success_pct']:.2f}%",
        "current": f"{worst['success_pct']:.2f}%",
        "drop": f"{worst['success_pct'] - base['success_pct']:+.2f}",
        "focus": worst["condition"],
        "name": html.escape(labels[worst["condition"]]),
        "unstable": f"{slots - built:,}",
        "title": "Synthetic demo" if synthetic else html.escape(provenance),
        "subtitle": (
            "All outcomes, calls and steps are generated examples. No policy or simulator was run."
            if synthetic
            else "Verified evaluation · One checkpoint and runtime"
            + (" · Native SAPIEN" if provenance == "NVIDIA" else "")
        ),
        "badge": '<strong class="demo">Synthetic demo · Illustrative data only</strong>' if synthetic else "",
        "printlabel": "Synthetic demo · Illustrative data only" if synthetic else "",
        "scope": (
            "Synthetic demo · Every outcome is fictional. Use the collector with real logs to measure a policy."
            if synthetic
            else "These scores describe one checkpoint in simulation. Real robot performance remains untested."
        ),
    }
    template = TEMPLATE.read_text(encoding="utf-8")
    return re.sub(r"@@([a-z]+)@@", lambda m: context[m[1]], template)
