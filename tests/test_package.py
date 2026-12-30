import json
import shutil
import sys

import pytest

from robotwin_pro import protocol
from robotwin_pro.__main__ import main


def test_install_and_cases(capsys):
    assert main(["check"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert (check["patches"], check["planner_patches"], check["cases"]) == (42, 1, 2500)
    assert check["screening"] == {"error": 1, "fail": 543, "success": 2500, "unstable": 27}
    assert check["gpu_tested"] is False
    assert main(["cases"]) == 0
    tasks = json.loads(capsys.readouterr().out)
    assert len(tasks) == 50 and "stamp_seal" in tasks
    assert main(["cases", "stamp_seal"]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert len(entries) == 50 and entries[0]["seed"] == 100000
    with pytest.raises(SystemExit):
        main(["cases", "../unexpected"])


def test_cli_has_no_ml_imports():
    import subprocess

    code = """import sys
from robotwin_pro.__main__ import main
assert main(['check']) == 0
assert not {'torch', 'jax', 'cv2', 'numpy', 'sapien', 'openpi'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=protocol.PACKAGE.parent, check=True)


def test_tampering_is_rejected(tmp_path):
    root = shutil.copytree(protocol.PRECHECK, tmp_path / "copied")
    path = root / "stamp_seal/list.json"
    data = json.loads(path.read_bytes())
    data["selected"].reverse()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed task list"):
        protocol.validate_cases(root)
    (root / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        protocol.validate_cases(root)
