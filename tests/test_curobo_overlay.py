"""native/curobo_overlay.py against a throw-away git repository that stands in for cuRobo.

No GPU, nvcc, torch or network. A Python one-liner writes fake extension files during the build tests.
With MP_CUROBO_UPSTREAM, a separate test applies the bundled patch to a local checkout without compiling.
"""

import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/robotwin_pro/native/curobo_overlay.py"
REAL_BUNDLE = ROOT / "src/robotwin_pro/bundled/curobo_patches_v1"
SO_SUFFIX = ".cpython-310-x86_64-linux-gnu.so"
MODULES = ("lbfgs_step_cu", "line_search_cu")
IDENTITY = {
    "GIT_AUTHOR_NAME": "model-profiling",
    "GIT_AUTHOR_EMAIL": "model-profiling@noreply.invalid",
    "GIT_COMMITTER_NAME": "model-profiling",
    "GIT_COMMITTER_EMAIL": "model-profiling@noreply.invalid",
    "GIT_AUTHOR_DATE": "2026-12-08T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-12-08T00:00:00+00:00",
}
# Stand-in for setup.py build_ext: argv = build_temp, modules, stub flag, optional pid file, optional sleep.
FAKE_BUILD = (
    """
import os, sys, time
bt, mods, stub = sys.argv[1], sys.argv[2].split(","), sys.argv[3] == "stub"
os.makedirs(bt, exist_ok=True)
open(os.path.join(bt, "obj.o"), "w").write("object")
if len(sys.argv) > 4:
    open(sys.argv[4], "w").write(str(os.getpid()))
    time.sleep(float(sys.argv[5]))
lib = os.path.join("src", "curobo", "curobolib")
for m in mods:
    open(os.path.join(lib, m + "%s"), "wb").write(b"fake extension " + m.encode())
    if stub:
        open(os.path.join(lib, m + ".py"), "w").write("STUB = True\\n")
print("fake build done")
"""
    % SO_SUFFIX
)


def load():
    spec = importlib.util.spec_from_file_location("curobo_overlay_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_env():
    env = dict(os.environ)
    env.update(IDENTITY)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def git(repo, *args):
    cmd = ["git", "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", "-C", str(repo), *args]
    return subprocess.run(cmd, env=git_env(), check=True, capture_output=True, text=True).stdout.strip()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_source(repo, readme="stand-in for cuRobo\n"):
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo / "setup.py", "raise SystemExit('the tests replace the build command')\n")
    write(repo / "README.md", readme)
    write(repo / "src/curobo/__init__.py", '__version__ = "0.7.8"\n')
    write(repo / "src/curobo/curobolib/__init__.py", "")
    for name in ("lbfgs_step_kernel.cu", "line_search_kernel.cu"):
        write(repo / "src/curobo/curobolib/cpp" / name, "".join(f"// line {i}\n" for i in range(20)))
    os.symlink("setup.py", repo / "setup_link.py")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return git(repo, "rev-parse", "HEAD")


def make_world(tmp_path):
    src, bundle = tmp_path / "curobo-src", tmp_path / "bundle"
    base = make_source(src)
    git(src, "checkout", "-q", "-b", "patched")
    for name in ("lbfgs_step_kernel.cu", "line_search_kernel.cu"):
        p = src / "src/curobo/curobolib/cpp" / name
        p.write_text(p.read_text().replace("// line 7\n", "// line 7 (reduction fixed)\n"))
    git(src, "commit", "-q", "-am", "Fix the reductions")
    patch = git(src, "format-patch", "-1", "--stdout") + "\n"
    tree = git(src, "rev-parse", "HEAD^{tree}")
    commit = git(src, "rev-parse", "HEAD")
    git(src, "checkout", "-q", "main")
    git(src, "branch", "-q", "-D", "patched")
    write(src / "README.md", "a later upstream commit\n")
    git(src, "commit", "-q", "-am", "later")
    bundle.mkdir()
    pname = "0001-Fix-the-reductions.patch"
    (bundle / pname).write_text(patch)
    (bundle / "series").write_text(pname + "\n")
    (bundle / "LICENSE.curobo").write_text("licence text\n")
    manifest = {
        "schema_version": 1,
        "name": "test_patches_v1",
        "upstream": {"repository": "local", "base_commit": base, "version": "0.7.8"},
        "patches": [{"file": pname, "sha256": sha(bundle / pname), "fix_ids": ["P02-curobo-reduction-fix"]}],
        "series_sha256": sha(bundle / "series"),
        "applied_tree": tree,
        "applied_commit": commit,
        "license_file": "LICENSE.curobo",
        "license_sha256": sha(bundle / "LICENSE.curobo"),
        "git_identity": IDENTITY,
        "overlay": {"marker": "MP_OVERLAY.json", "env": "MP_CUROBO_OVERLAY"},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1))
    out = tmp_path / "overlays" / "curobo-test"
    return SimpleNamespace(src=src, bundle=bundle, out=out, base=base, tree=tree, manifest=manifest)


@pytest.fixture
def w(tmp_path):
    return make_world(tmp_path)


def run_tool(*args, timeout=60):
    cmd = [sys.executable, str(SCRIPT), *[str(a) for a in args]]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def build_cmd(stub=False, extra=()):
    return ["{python}", "-c", FAKE_BUILD, "{build_temp}", ",".join(MODULES), "stub" if stub else "-", *extra]


def build(w, *extra, cmd=None, import_check=False, out=None):
    args = [
        "build",
        "--source",
        w.src,
        "--bundle",
        w.bundle,
        "--output",
        out or w.out,
        "--python",
        sys.executable,
    ]
    args += ["--build-command", json.dumps(cmd or build_cmd())]
    if not import_check:
        args.append("--no-import-check")
    return run_tool(*args, *extra)


def leftovers(w):
    parent = w.out.parent
    return sorted(p for p in os.listdir(parent) if p.startswith(".")) if parent.exists() else []


def source_state(src):
    return (
        git(src, "rev-parse", "HEAD"),
        git(src, "status", "--porcelain", "--untracked-files=all", "--ignored"),
        git(src, "for-each-ref"),
    )


def marker(path):
    return json.loads((Path(path) / "MP_OVERLAY.json").read_text())


def set_manifest(w, **changes):
    m = json.loads((w.bundle / "manifest.json").read_text())
    m.update(changes)
    (w.bundle / "manifest.json").write_text(json.dumps(m, indent=1))


# ======================================================================================= build
def test_happy_path_layout_marker_and_untouched_source(w):
    before = source_state(w.src)
    r = build(w)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OVERLAY_DONE cmd=build result=built rc=0" in r.stdout
    assert "OVERLAY export tracked=7 exported=7" in r.stdout
    assert source_state(w.src) == before
    assert leftovers(w) == []

    m = marker(w.out)
    assert m["schema"] == 1 and m["patch_set"] == "test_patches_v1"
    assert m["base_commit"] == w.base and m["applied_tree"] == w.tree
    assert len(m["applied_commit"]) == 40
    assert m["patches"] == [{"file": p["file"], "sha256": p["sha256"]} for p in w.manifest["patches"]]
    assert m["source"] == os.path.realpath(w.src)
    assert m["build_cmd"] == build_cmd()
    assert set(m["build_env"]) == {
        "FORCE_CUDA",
        "TORCH_CUDA_ARCH_LIST",
        "CUDA_HOME",
        "MAX_JOBS",
        "SETUPTOOLS_SCM_PRETEND_VERSION",
        "PATH",
    }
    assert m["build_env"]["TORCH_CUDA_ARCH_LIST"] == "8.0;8.6;8.9;9.0+PTX"
    assert m["build_env"]["MAX_JOBS"] == "8" and m["build_env"]["SETUPTOOLS_SCM_PRETEND_VERSION"] == "0.7.8"
    assert "nvcc" in m and "gcc" in m
    assert m["python"] == sys.executable
    lib = w.out / "src/curobo/curobolib"
    assert m["so"] == {n + SO_SUFFIX: sha(lib / (n + SO_SUFFIX)) for n in MODULES}
    assert m["built_utc"].endswith("Z") and m["host"]

    assert "(reduction fixed)" in (lib / "cpp/lbfgs_step_kernel.cu").read_text()
    assert (w.out / "README.md").read_text() == "stand-in for cuRobo\n"  # base commit, not the later one
    assert os.readlink(w.out / "setup_link.py") == "setup.py"
    assert "fake build done" in (w.out / "MP_BUILD.log").read_text()
    names = {n for _, dirs, files in os.walk(w.out) for n in dirs + files}
    assert ".git" not in names and "obj.o" not in names

    v = run_tool("verify", "--overlay", w.out, "--bundle", w.bundle)
    assert v.returncode == 0, v.stdout
    i = run_tool("identity", "--overlay", w.out)
    assert i.returncode == 0
    ident = json.loads(i.stdout)
    assert ident["overlay"] == os.path.realpath(w.out)
    assert ident["marker_sha256"] == sha(w.out / "MP_OVERLAY.json")
    assert ident["applied_tree"] == w.tree


def test_reuse_and_never_touch_an_existing_output(w):
    assert build(w).returncode == 0
    mfile = w.out / "MP_OVERLAY.json"
    before = (mfile.read_bytes(), mfile.stat().st_mtime_ns)
    r = build(w)
    assert r.returncode == 0 and "result=reused rc=0" in r.stdout and "OVERLAY build tmp=" not in r.stdout
    assert (mfile.read_bytes(), mfile.stat().st_mtime_ns) == before

    so = w.out / "src/curobo/curobolib" / (MODULES[0] + SO_SUFFIX)
    so.write_bytes(b"changed")
    r = build(w)
    assert r.returncode == 2 and "does not verify" in r.stdout
    assert so.read_bytes() == b"changed" and mfile.read_bytes() == before[0]

    empty = w.out.parent / "empty"
    empty.mkdir()
    r = build(w, out=empty)
    assert r.returncode == 2 and empty.is_dir() and os.listdir(empty) == []
    assert leftovers(w) == []


@pytest.mark.parametrize("what", ["patch_sha256", "patch_bytes", "series_sha256", "series_order"])
def test_bundle_tamper_is_refused(w, what):
    pname = w.manifest["patches"][0]["file"]
    if what == "patch_sha256":
        set_manifest(w, patches=[{"file": pname, "sha256": "0" * 64}])
    elif what == "patch_bytes":
        (w.bundle / pname).write_text((w.bundle / pname).read_text() + " ")
    elif what == "series_sha256":
        set_manifest(w, series_sha256="1" * 64)
    else:
        (w.bundle / "series").write_text("other.patch\n")
        set_manifest(w, series_sha256=sha(w.bundle / "series"))
    r = build(w)
    assert r.returncode == 2 and "OVERLAY_FATAL bundle" in r.stdout
    assert not w.out.exists() and leftovers(w) == []
    assert run_tool("verify", "--overlay", w.out, "--bundle", w.bundle).returncode == 2


def test_wrong_applied_tree_is_refused_after_am(w):
    set_manifest(w, applied_tree="2" * 40)
    before = source_state(w.src)
    r = build(w)
    assert r.returncode == 2 and "tree mismatch" in r.stdout and "OVERLAY cleanup" in r.stdout
    assert not w.out.exists() and leftovers(w) == []
    assert source_state(w.src) == before


def test_source_without_the_base_commit_is_refused(w, tmp_path):
    other = tmp_path / "other"
    assert make_source(other, readme="another history\n") != w.base
    w.src = other
    r = build(w)
    assert r.returncode == 2 and "does not contain the base commit" in r.stdout
    assert not w.out.exists() and leftovers(w) == []


def test_build_failure_leaves_nothing(w):
    cmd = ["{python}", "-c", "import sys; print('x' * 500); print('boom'); sys.exit(1)"]
    r = build(w, cmd=cmd)
    assert r.returncode == 3 and "OVERLAY build rc=1" in r.stdout
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith("OVERLAY BUILDLOG | ")]
    assert tail[-1] == "OVERLAY BUILDLOG | boom" and len(tail[0]) == len("OVERLAY BUILDLOG | ") + 300
    assert not w.out.exists() and leftovers(w) == []


def test_build_timeout(w):
    t0 = time.time()
    r = build(w, "--timeout", "1", cmd=["{python}", "-c", "import time; time.sleep(60)"])
    assert r.returncode == 3 and "build timed out" in r.stdout
    assert time.time() - t0 < 30
    assert not w.out.exists() and leftovers(w) == []


def test_bad_build_command(w):
    args = ["build", "--source", w.src, "--bundle", w.bundle, "--output", w.out, "--python", sys.executable]
    r = run_tool(*args, "--build-command", '{"not": "a list"}')
    assert r.returncode == 2 and "--build-command must be" in r.stdout
    assert not w.out.exists() and leftovers(w) == []


def test_sigterm_kills_the_build_and_removes_the_temp_dir(w, tmp_path):
    pid_file = tmp_path / "build.pid"
    cmd = build_cmd(extra=(str(pid_file), "60"))
    args = ["build", "--source", w.src, "--bundle", w.bundle, "--output", w.out, "--python", sys.executable]
    args += ["--build-command", json.dumps(cmd), "--no-import-check"]
    p = subprocess.Popen([sys.executable, str(SCRIPT), *map(str, args)], stdout=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 30
        while not pid_file.exists() or not pid_file.read_text():
            assert time.time() < deadline and p.poll() is None
            time.sleep(0.05)
        child = int(pid_file.read_text())
        assert leftovers(w) != []
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 143 and "result=sigterm rc=143" in out
    assert not w.out.exists() and leftovers(w) == []
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


# ======================================================================================= verify / checks
def test_verify_detects_changes(w):
    assert build(w).returncode == 0
    lib = "src/curobo/curobolib"

    def variant(name, change):
        d = w.out.parent / name
        shutil.copytree(w.out, d, symlinks=True)
        change(d)
        r = run_tool("verify", "--overlay", d, "--bundle", w.bundle)
        assert r.returncode == 2, r.stdout
        return r.stdout

    def modify(d):
        (d / lib / (MODULES[0] + SO_SUFFIX)).write_bytes(b"other bytes")

    def extra(d):
        (d / lib / ("extra_cu" + SO_SUFFIX)).write_bytes(b"x")

    def other_tree(d):
        m = marker(d)
        m["applied_tree"] = "3" * 40
        (d / "MP_OVERLAY.json").write_text(json.dumps(m, indent=1))

    def no_so(d):
        for n in MODULES:
            os.remove(d / lib / (n + SO_SUFFIX))
        m = marker(d)
        m["so"] = {}
        (d / "MP_OVERLAY.json").write_text(json.dumps(m, indent=1))

    assert "result=so_hash:" + MODULES[0] + SO_SUFFIX in variant("modified", modify)
    assert "result=so_set" in variant("extra", extra)
    assert "result=applied_tree" in variant("tree", other_tree)
    assert "result=so_set" in variant("empty", no_so)
    assert "marker_unreadable" in variant("nomarker", lambda d: os.remove(d / "MP_OVERLAY.json"))
    assert run_tool("identity", "--overlay", w.out.parent / "nomarker").returncode == 2


def test_reference_lib(w, tmp_path):
    same, other = tmp_path / "ref-same", tmp_path / "ref-other"
    same.mkdir()
    other.mkdir()
    for n in MODULES:
        (same / (n + ".cpython-310-x86_64-linux-gnu.so")).write_bytes(b"installed build")
        (other / (n + ".cpython-310-x86_64-linux-gnu.so")).write_bytes(b"installed build")
    (other / "geom_cu.cpython-310-x86_64-linux-gnu.so").write_bytes(b"x")

    r = build(w, "--reference-lib", other)
    assert r.returncode == 2 and "match=0" in r.stdout
    assert not w.out.exists() and leftovers(w) == []
    r = build(w, "--reference-lib", same)
    assert r.returncode == 0 and "match=1" in r.stdout
    assert (
        run_tool("verify", "--overlay", w.out, "--bundle", w.bundle, "--reference-lib", same).returncode == 0
    )
    r = run_tool("verify", "--overlay", w.out, "--bundle", w.bundle, "--reference-lib", other)
    assert r.returncode == 2 and "so_modules" in r.stdout
    r = run_tool("verify", "--overlay", w.out, "--bundle", w.bundle, "--reference-lib", tmp_path / "missing")
    assert r.returncode == 2 and "reference_lib_missing" in r.stdout


@pytest.mark.skipif(
    SO_SUFFIX in importlib.machinery.EXTENSION_SUFFIXES, reason="the fake .so would shadow the .py stubs"
)
def test_import_check_resolves_inside_the_overlay(w):
    r = build(w, cmd=build_cmd(stub=True), import_check=True)
    assert r.returncode == 0, r.stdout
    real = os.path.realpath(w.out.parent)
    imports = [ln for ln in r.stdout.splitlines() if ln.startswith("OVERLAY import curobo")]
    assert len(imports) == 1 + len(MODULES)
    assert all(real in ln and "/.curobo-test.building." in ln for ln in imports)  # checked before the rename
    assert "OVERLAY import rc=0" in r.stdout
    r = build(w, import_check=True)  # reuse: checked in place
    assert r.returncode == 0 and "result=reused" in r.stdout
    assert os.path.join(os.path.realpath(w.out), "src", "curobo") in r.stdout


def test_import_check_failure_installs_nothing(w):
    r = build(w, import_check=True)  # fake .so files only: the extension modules do not import
    assert r.returncode == 2 and "import check" in r.stdout and "not_in_overlay=" in r.stdout
    assert not w.out.exists() and leftovers(w) == []


# ======================================================================================= static
def test_script_parses_as_python_310_and_imports_only_stdlib(tmp_path):
    source = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 10))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)
    py310 = shutil.which("python3.10")
    if py310:
        code = "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)"
        subprocess.run([py310, "-I", "-c", code, str(SCRIPT), str(tmp_path / "c.pyc")], check=True)


def test_real_bundle_is_self_consistent():
    m = json.loads((REAL_BUNDLE / "manifest.json").read_text())
    files = [p["file"] for p in m["patches"]]
    for p in m["patches"]:
        assert sha(REAL_BUNDLE / p["file"]) == p["sha256"]
        touched = {
            ln.split(" b/", 1)[1]
            for ln in (REAL_BUNDLE / p["file"]).read_text().splitlines()
            if ln.startswith("diff --git a/")
        }
        assert touched == {f["path"] for f in p["files"]}
    series = [ln.strip() for ln in (REAL_BUNDLE / "series").read_text().splitlines() if ln.strip()]
    assert series == files
    assert sha(REAL_BUNDLE / "series") == m["series_sha256"]
    assert sha(REAL_BUNDLE / m["license_file"]) == m["license_sha256"]
    assert m["overlay"]["marker"] == "MP_OVERLAY.json" and m["overlay"]["env"] == "MP_CUROBO_OVERLAY"
    assert set(m["git_identity"]) == set(IDENTITY)
    checked = load().load_bundle(str(REAL_BUNDLE))["_checked"]
    assert checked["base"] == "d64c4b005459db10c5dd867d8b30a87d5bda9bdb" and checked["version"] == "0.7.8"
    assert checked["tree"] == m["applied_tree"]


def test_real_curobo_patch_tree(tmp_path):
    upstream = os.environ.get("MP_CUROBO_UPSTREAM")
    if not upstream:
        pytest.skip("Set MP_CUROBO_UPSTREAM to a local cuRobo clone to run")
    source = Path(upstream).resolve(strict=True)
    m = json.loads((REAL_BUNDLE / "manifest.json").read_text())
    tree = tmp_path / "curobo"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", source, tree], check=True)
    git = ["git", "-C", tree]
    subprocess.run([*git, "checkout", "-q", "--detach", m["upstream"]["base_commit"]], check=True)
    assert sha(tree / "LICENSE") == m["license_sha256"]
    for patch in m["patches"]:
        subprocess.run(
            [*git, "-c", "commit.gpgSign=false", "am", REAL_BUNDLE / patch["file"]],
            env={**os.environ, **m["git_identity"]},
            check=True,
        )
    assert subprocess.check_output([*git, "rev-parse", "HEAD^{tree}"], text=True).strip() == m["applied_tree"]
