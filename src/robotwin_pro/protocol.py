"""Portable, hash-bound case lists. No simulator or policy imports."""

from collections import Counter
from pathlib import Path

from .common import read, require, sha

PACKAGE = Path(__file__).resolve().parent
HARNESS_DIR = PACKAGE / "harness"
PRECHECK = PACKAGE / "precheck"
PROFILE = PACKAGE / "profiles" / "corrected.v6.json"
V3_LIST = "f56684717a9f7bb50418ba35da11613b3cc2cac2e72ca202668d84a393492a43"
SOURCE_LIST = "18d7c90f266aae49afc722832117dc78cf4af9424bed271931314a6c6b8af03f"


def validate_cases(root=PRECHECK):
    """Check all memberships, screening reasons and ordered prompts against the release pin."""
    manifest = Path(root) / "manifest.json"
    require(sha(manifest) == V3_LIST, "Unexpected portable v3list50 manifest")
    data = read(manifest)
    require(data["source_manifest_sha256"] == SOURCE_LIST, "Wrong source manifest")
    require(len(data["tasks"]) == 50 and data["label"] == "v3list50", "Wrong case set")
    counts = Counter()
    for task, record in data["tasks"].items():
        path = manifest.parent / record["list"]
        require(sha(path) == record["list_sha256"], f"Changed task list: {task}")
        listing = read(path)
        require(
            listing["complete"] is True
            and listing["task"] == task
            and listing["task_config"] == "demo_clean",
            f"Wrong task or config: {task}",
        )
        chosen = listing["selected"]
        tried = listing["tried"]
        require(len(tried) == record["tried"], f"Missing screening records: {task}")
        counts.update(row["status"] for row in tried)
        seeds = [entry["seed"] for entry in chosen]
        require(
            len(seeds) == len(set(seeds)) == record["selected"] == 50
            and seeds == [row["seed"] for row in tried if row["selected"]]
            and all(entry["instruction"].strip() and isinstance(entry["info"], dict) for entry in chosen)
            and all(listing["source"][k] == v for k, v in record["screening"].items()),
            f"Screening or prompt mismatch: {task}",
        )
    return {
        "manifest_sha256": V3_LIST,
        "tasks": len(data["tasks"]),
        "cases": counts["success"],
        "screening": dict(sorted(counts.items())),
    }
