"""Launcher checks use stand-ins for the GPU driver, policy and downloaded resources."""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "run_task.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="Linux launcher uses Bash")


def test_example_syntax_and_server_pin():
    script = SCRIPT.read_text()
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    for code in re.findall(r"```bash\n(.*?)\n```", (ROOT / "docs/runtime.md").read_text(), re.DOTALL):
        subprocess.run(["bash", "-n"], input=code, text=True, check=True)
    server = ROOT / "src/robotwin_pro/harness/evaldet_server.py"
    assert hashlib.sha256(server.read_bytes()).hexdigest() in script


@pytest.mark.parametrize("args", [["bad"], ["smoke", "../task"], ["full", "stamp_seal", "unknown"]])
def test_bad_request_stops_before_probing(args):
    result = subprocess.run(["bash", str(SCRIPT), *args], env={"PATH": os.defpath}, capture_output=True)
    assert result.returncode == 2
    assert b"Set TREE" not in result.stderr


def test_preflight_quotes_paths_and_stops_before_policy(tmp_path):
    base = tmp_path / "test inputs"
    base.mkdir()
    runs = base / "output logs"
    runs.mkdir()

    def stub(name, source):
        exe = base / name
        exe.write_text("#!/usr/bin/env bash\nset -eu\n" + source)
        exe.chmod(0o755)
        return str(exe)

    stub(
        "git",
        """if [[ $2 == "$TREE" ]]; then echo e5607fc35615aa9bc5ccc02df0e52445025303e6
elif [[ $2 == "$TREE/XPolicyLab" ]]; then echo fa431ecd893ee706883e64fe5fe1464ec8cd928d
else exit 1; fi
""",
    )
    stub("sha256sum", "exit 0")
    stub("robotwin-pro", r"""printf '%s\n' "$@" > "$RUNS/args"; exit "${RESULT:-0}" """)
    env = dict(
        PATH=os.pathsep.join([str(base), str(Path(sys.executable).parent), os.defpath]),
        TREE=str(base / "RoboTwin"),
        CKPT_KIND="official",
        CKPT=str(base / "policy checkpoints"),
        OPENPI_DATA_HOME=str(base / "cache"),
        MP_CUROBO_OVERLAY=str(base / "overlay"),
        RUNS=str(runs),
        POLICY_PYTHON=stub("policy", 'touch "$RUNS/started"; exit 1'),
        SIM_PYTHON=sys.executable,
    )
    invocation = ["bash", str(SCRIPT), "check", "stamp_seal", "language"]
    subprocess.run(invocation, env=env, check=True)
    args = (runs / "args").read_text().splitlines()
    assert args[0] == "pro-rollout"
    assert args[args.index("--checkpoint-kind") + 1] == "official"
    assert args[args.index("--ckpt-name") + 1] == env["CKPT"]
    assert args[args.index("--perturbation") + 1] == "language"
    assert args[args.index("--limit") + 1] == "2"
    assert "--dry-run" in args
    assert not (runs / "started").exists()
    assert subprocess.run(invocation, env=dict(env, RESULT="17")).returncode == 17
    assert len(list(runs.glob("stamp_seal-language-check-*"))) == 2
