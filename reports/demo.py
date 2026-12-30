"""Generate a deterministic synthetic example of the offline report using the bundled case order."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from render import render
from scoring import LABELS, summarize, write_tables


def examples():
    # Allow a fresh source checkout to run the example without installing dependencies.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from robotwin_pro.protocol import PRECHECK, validate_cases
    finally:
        sys.path.pop(0)
    validate_cases()
    manifest = json.loads((PRECHECK / "manifest.json").read_bytes())
    for task, item in manifest["tasks"].items():
        entries = json.loads((PRECHECK / item["list"]).read_bytes())["selected"]
        for condition in LABELS:
            # Arbitrary per-task cutoffs exercise all transition categories without modeling any policy.
            cutoff = 60 + hashlib.sha256(f"{task}/{condition}".encode()).digest()[0] % 130
            for entry in entries:
                seed = entry["seed"]
                draw = hashlib.sha256(f"demo/{task}/{seed}/{condition}".encode()).digest()
                unstable = condition in ("layout", "robot") and draw[0] < 9
                win = not unstable and draw[1] < cutoff
                steps = 0 if unstable else 20 + draw[2]
                yield dict(
                    condition=condition,
                    task=task,
                    seed=seed,
                    success=int(win),
                    status="unstable" if unstable else "success" if win else "failed",
                    steps=steps,
                    calls=(steps + 49) // 50,
                    error="Synthetic setup failure" if unstable else "",
                )


def generate(out):
    data = summarize(examples())
    data.update(synthetic=True, labels=LABELS)
    page = render(data)
    out.mkdir(parents=True, exist_ok=False)
    write_tables(out, data)
    (out / "RoboTwin-Pro.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for the synthetic demo")
    args = parser.parse_args()
    try:
        generate(args.out)
    except FileExistsError:
        parser.error("Choose a fresh output directory")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Synthetic demo only. No policy or simulation was run. Open {args.out / 'RoboTwin-Pro.html'}")


if __name__ == "__main__":
    main()
