"""Check the frozen cases, prepare RoboTwin, or evaluate a policy."""

import argparse
import json
import subprocess
import sys
from contextlib import redirect_stdout

from . import __version__, patchset, pro_rollout, protocol
from .common import read, require, sha
from .native import curobo_overlay, pro_language


def check_install():
    cases = protocol.validate_cases()
    require(sha(protocol.PROFILE) == pro_rollout.V6, "Unexpected corrected.v6 profile")
    for filename, digest in pro_rollout.HARNESS.items():
        require(sha(protocol.HARNESS_DIR / filename) == digest, f"Changed harness: {filename}")
    require(
        sha(protocol.HARNESS_DIR / "evaldet_server.py")
        == "9eb1530d7f492030b5753799fd53db89f5f2ae005e4ef52acddc4648ddf6c405",
        "Changed policy server",
    )
    require(sha(pro_language.OVERLAY) == pro_language.OVERLAY_SHA256, "Changed language pool")
    bundle = patchset.load_bundle()
    require(bundle["manifest"]["applied_tree"] == pro_rollout.pro_plus.TREE, "Unexpected RoboTwin tree")
    with redirect_stdout(sys.stderr):
        overlay = curobo_overlay.load_bundle(protocol.PACKAGE / "bundled" / "curobo_patches_v1")
    require(overlay["applied_tree"] == "36e575a874d5ac0d12e030b36c10ed1e2b0cde30", "Unexpected cuRobo tree")
    require(len(bundle["manifest"]["patches"]) == 42, "Wrong simulator patch count")
    return dict(
        cases,
        patches=42,
        planner_patches=len(overlay["patches"]),
        profile="corrected.v6",
        scope="offline",
        gpu_tested=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="robotwin-pro", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Verify bundled cases, profile, harness and patches offline")
    task = sub.add_parser("cases", help="Inspect the frozen prompts and seeds for one task")
    task.add_argument("task", nargs="?", help="Omit to list the 50 task names")
    pro_rollout.arguments(sub.add_parser("pro-rollout", help=pro_rollout.__doc__))
    patchset.add_parsers(sub)
    args = parser.parse_args(argv)
    try:
        if args.command == "pro-rollout":
            return pro_rollout.run(args)
        if args.command == "check":
            result = check_install()
        elif args.command == "cases":
            protocol.validate_cases()
            tasks = read(protocol.PRECHECK / "manifest.json")["tasks"]
            if args.task is None:
                result = sorted(tasks)
            else:
                require(args.task in tasks, f"Unknown task: {args.task}")
                result = read(protocol.PRECHECK / tasks[args.task]["list"])["selected"]
        else:
            result = patchset.run(args)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError, curobo_overlay.Fail) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(isinstance(result, dict) and result.get("ok") is False)


if __name__ == "__main__":
    raise SystemExit(main())
