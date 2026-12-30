"""Check the identity verifier in a standalone interpreter."""

import hashlib
import json
import re
import subprocess
import sys

from robotwin_pro.protocol import HARNESS_DIR as BUNDLE

TREE = "3cc1c6914dfdb7df755c0fda53e7ab6247d90c4f"
OLD_TREE = "6bb1c0eb23041b38c75025f28299f35add645e35"
V6 = "c030c9515ba334dd8dbdefc04dd9aba1d7b6597e9cb305812320afedbf21c1b0"


def _list(tmp_path, tree=TREE, fix=V6, task="lift_pot"):
    data = {
        "schema": 2,
        "task": task,
        "task_config": "demo_clean",
        "selected": [{"seed": 100000, "instruction": "Lift the pot."}],
        "complete": True,
        "source": {"robotwin_tree": tree, "fix_profile_sha256": fix},
    }
    path = tmp_path / f"list-{task}-{tree[:8]}.json"
    path.write_text(json.dumps(data))
    return path


def _check(tmp_path, listfile, allow="0", manifest=None):
    out = tmp_path / "ident.json"
    out.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-I",
        str(BUNDLE / "evident.py"),
        "check",
        "--list",
        str(listfile),
        "--task",
        "lift_pot",
    ]
    cmd += ["--task-config", "demo_clean", "--list-label", "v3list50", "--tree-name", "ea8b2112-p3cc1c691"]
    cmd += [
        "--tree-hash",
        TREE,
        "--fix-file",
        "corrected.v6.json",
        "--fix-sha",
        V6,
        "--allow-mismatch",
        allow,
    ]
    cmd += ["--out", str(out)] + (["--manifest", str(manifest)] if manifest else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("EVALDET_LISTID"))
    return proc.returncode, dict(re.findall(r"(\w+)=(\S+)", line)), out


def _manifest_for(tmp_path, listfile, sha=None, tree=TREE):
    entry = {
        "list_sha256": sha or hashlib.sha256(listfile.read_bytes()).hexdigest(),
        "screening": {"robotwin_tree": tree, "fix_profile_sha256": V6},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"kind": "assembled", "tasks": {"lift_pot": entry}}))
    return path


def test_evident_list_identity_verdicts(tmp_path):
    same = _list(tmp_path)
    rc, line, out = _check(tmp_path, same, manifest=_manifest_for(tmp_path, same))
    assert rc == 0 and line["verdict"] == "ok" and line["list_match"] == "1"
    assert json.loads(out.read_text())["verdict"] == "ok"
    # A list screened on another tree: refused without the switch, override with it (both sides recorded).
    old = _list(tmp_path, tree=OLD_TREE)
    rc, line, out = _check(tmp_path, old, manifest=_manifest_for(tmp_path, old, tree=OLD_TREE))
    assert rc == 3 and line["verdict"] == "refused" and line["list_tree"] == OLD_TREE
    rc, line, out = _check(tmp_path, old, allow="1", manifest=_manifest_for(tmp_path, old, tree=OLD_TREE))
    assert rc == 0 and line["verdict"] == "override" and line["allow_mismatch"] == "1"
    ident = json.loads(out.read_text())
    assert ident["list"]["robotwin_tree"] == OLD_TREE and ident["eval"]["tree_hash"] == TREE
    # Integrity errors are never overridden: a list whose bytes differ from the manifest's hash.
    rc, line, _ = _check(tmp_path, same, allow="1", manifest=_manifest_for(tmp_path, same, sha="0" * 64))
    assert rc == 4 and line["verdict"] == "error"
    # A list for another task is an integrity error as well.
    other = _list(tmp_path, task="place_shoe")
    rc, line, _ = _check(tmp_path, other, allow="1")
    assert rc == 4 and line["verdict"] == "error"


def test_evident_checkpoint_record(tmp_path):
    listfile = _list(tmp_path)
    rc, _, ident = _check(tmp_path, listfile)
    assert rc == 0
    ckpt = (tmp_path / "ckpt" / "run").resolve()
    (ckpt / "29999" / "params").mkdir(parents=True)
    record = tmp_path / "server-ckpt.jsonl"
    record.write_text(json.dumps({"fn": "restore_params", "path": str(ckpt / "29999" / "params")}) + "\n")

    def run(step):
        cmd = [sys.executable, "-I", str(BUNDLE / "evident.py"), "ckpt", "--ident", str(ident), "--record"]
        cmd += [str(record), "--requested-dir", str(ckpt), "--requested-step", step, "--kind", "own"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0
        return json.loads(ident.read_text())["checkpoint"]

    loaded = run("29999")
    assert loaded["loaded_step"] == 29999 and loaded["loaded_matches_request"] is True
    assert run("20000")["loaded_matches_request"] is False
