"""curobo_overlay.py: build, check and identify a patched cuRobo "overlay" next to the installed cuRobo.

Standalone script: standard library only, runs under Python 3.10 (the simulator venv) or later. It does not
import the robotwin_pro package, never writes into the cuRobo checkout it is given and never changes an
existing overlay. Pinned upstream: NVlabs/curobo d64c4b005459db10c5dd867d8b30a87d5bda9bdb (v0.7.8); the patch
set is a bundle directory (series, *.patch, manifest.json, NOTICE.md, LICENSE.curobo), for example
src/robotwin_pro/bundled/curobo_patches_v1.

An overlay is a directory whose src/ RoboTwin puts first on sys.path in place of the installed cuRobo:

  <overlay>/MP_OVERLAY.json   marker (manifest.json overlay.marker), written last before the checks
  <overlay>/MP_BUILD.log      output of the build command
  <overlay>/src/curobo/...    tracked files of the patched tree; compiled *.so in src/curobo/curobolib/
  <overlay>/setup.py, ...     all other tracked files of the patched tree (no .git)

Subcommands

  build    --source CHECKOUT --bundle DIR --output DIR --python PY [--jobs 8]
           [--arch-list '8.0;8.6;8.9;9.0+PTX'] [--cuda-home /usr/local/cuda] [--timeout 2700]
           [--reference-lib DIR] [--no-import-check] [--build-command JSON_LIST]
    1. The bundle is checked: SHA-256 of every patch file, `series` equal to the manifest's patch list,
       series_sha256 and license_sha256. --source must be a git checkout that contains upstream.base_commit.
    2. --output exists: it is verified as by `verify` (and the checks of step 6 run); it is reused (exit 0)
       or the run fails (exit 2). An existing output is never deleted, changed or overwritten.
    3. Otherwise a temporary directory .<output name>.building.<unique> is made next to --output (same
       filesystem). In it: `git clone --no-hardlinks --no-checkout --source`, checkout of the base commit,
       `git am` of the series with the fixed identity of manifest.json git_identity, HEAD^{tree} compared with
       applied_tree, the tracked files exported with `git archive` (no .git; file count checked).
    4. Build in the export with cwd = export dir, stdin closed, output to MP_BUILD.log, a wall-clock limit of
       --timeout seconds (then SIGTERM to the process group, SIGKILL 30 s later). Default command:
         {python} setup.py build_ext --inplace --build-temp {build_temp}
       with FORCE_CUDA=1, TORCH_CUDA_ARCH_LIST=--arch-list, CUDA_HOME=--cuda-home, MAX_JOBS=--jobs,
       SETUPTOOLS_SCM_PRETEND_VERSION=<upstream.version>, PATH=<dir of --python>:<cuda home>/bin:$PATH,
       PYTHONNOUSERSITE=1. --build-command (JSON list of strings, for tests) replaces only this command; the
       placeholders {python} and {build_temp} in its items are substituted; it is recorded in the marker.
    5. MP_OVERLAY.json is written and the export verified.
    6. Checks of the fresh export (before it is moved) or of a reused overlay: with --reference-lib, the
       set of extension module names (file name up to the first '.', *.so only) equals the installed build's;
       unless --no-import-check, --python imports curobo and every curobo.curobolib.<module> in a subprocess
       with PYTHONPATH=<dir>/src in front, PYTHONNOUSERSITE=1, PYTHONDONTWRITEBYTECODE=1 (torch first when
       importable), and every module must resolve to a file inside <dir>.
    7. The export is renamed to --output. If another build put --output in place meanwhile, the own build is
       discarded and the other one is verified and checked as in step 2 (lost race).
    The temporary directory is removed on every exit path, SIGTERM and SIGINT included (the build process
    group is terminated first).

  verify   --overlay DIR --bundle DIR [--reference-lib DIR]
    The bundle is checked as in build step 1; the marker's schema, base_commit, applied_tree and patches
    (file names and SHA-256 in order) equal the manifest; the *.so files in src/curobo/curobolib are exactly
    those listed in the marker's "so" with the same SHA-256, at least one; with --reference-lib the module
    name sets agree.

  identity --overlay DIR
    Prints one JSON line: the marker plus "overlay" (absolute path) and "marker_sha256".

Marker (MP_OVERLAY.json, indent=1): schema (1), patch_set (manifest name), base_commit, applied_tree,
applied_commit, patches [{file, sha256}], source (realpath of --source), build_cmd (the command template),
build_env {FORCE_CUDA, TORCH_CUDA_ARCH_LIST, CUDA_HOME, MAX_JOBS, SETUPTOOLS_SCM_PRETEND_VERSION, PATH}, nvcc
(first 'release' line of `nvcc --version` or null), gcc (first line of `gcc --version` or null), python
(--python as given), so {file name: sha256}, built_utc, host. The RoboTwin side needs only base_commit and
applied_tree.

Log lines (stdout): `OVERLAY <event> key=value ...`; fatal errors `OVERLAY_FATAL <message> utc=..`; a failed
build prints the last 40 lines of MP_BUILD.log (each cut to 300 characters) as `OVERLAY BUILDLOG | <line>`.
build and verify end with `OVERLAY_DONE cmd=<cmd> result=<r> rc=<n>`, r one of built, reused,
reused_after_race, ok, failed, sigterm, sigint.

Exit codes: 0 ok (built, reused or verified); 2 bad input, bundle/tree/marker mismatch, failed
clone/am/export, failed verification or import check; 3 build command failed or timed out; 130 SIGINT;
143 SIGTERM.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

VERSION = "curobo-overlay-1 2026-12-08"
MARKER_DEFAULT = "MP_OVERLAY.json"
BUILD_LOG = "MP_BUILD.log"
LIB_REL = os.path.join("src", "curobo", "curobolib")
SCHEMA = 1
DEFAULT_BUILD_CMD = ["{python}", "setup.py", "build_ext", "--inplace", "--build-temp", "{build_temp}"]
GIT = [
    "git",
    "-c",
    "safe.directory=*",
    "-c",
    "advice.detachedHead=false",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "core.hooksPath=/dev/null",
]
IDENTITY_KEYS = (
    "GIT_AUTHOR_NAME",
    "GIT_AUTHOR_EMAIL",
    "GIT_COMMITTER_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_AUTHOR_DATE",
    "GIT_COMMITTER_DATE",
)
KILL_GRACE_S = 30.0
TAIL_LINES = 40
TAIL_WIDTH = 300


class Fail(Exception):
    """A refusal or failure with its exit code; the message goes to an OVERLAY_FATAL line."""

    def __init__(self, message, code=2):
        Exception.__init__(self, message)
        self.code = code


class Interrupted(BaseException):
    def __init__(self, signum):
        BaseException.__init__(self, signum)
        self.signum = signum


# ======================================================================================= helpers
def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(line):
    print(line, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(args, cwd=None, env=None, check=True):
    """Run git with the fixed -c options; returns stripped stdout. Raises Fail(2) on a non-zero exit."""
    p = subprocess.run(
        GIT + list(args),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and p.returncode != 0:
        raise Fail(f"git {' '.join(args)} failed rc={p.returncode}: {p.stderr.strip()[-300:]}")
    return p.stdout.strip() if p.returncode == 0 else None


def first_line(cmd, env, needle=None):
    """First line of a tool's --version output (containing `needle` if given), or None."""
    try:
        p = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError:
        return None
    if p.returncode != 0:
        return None
    for line in p.stdout.splitlines():
        if needle is None or needle in line.lower():
            return line.strip() or None
    return None


def so_files(lib_dir):
    """{file name: path} of the *.so files directly in lib_dir (regular files or links to them)."""
    return {
        os.path.basename(p): p for p in sorted(glob.glob(os.path.join(lib_dir, "*.so"))) if os.path.isfile(p)
    }


def module_names(lib_dir):
    """Sorted extension module names (file name up to the first '.') of the *.so files in lib_dir."""
    return sorted({n.split(".", 1)[0] for n in so_files(lib_dir)})


# ======================================================================================= bundle
def load_bundle(bundle):
    """Check the bundle directory against its manifest.json; returns the manifest. Raises Fail(2)."""
    mpath = os.path.join(bundle, "manifest.json")
    try:
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError) as e:
        raise Fail(f"bundle manifest unreadable {mpath}: {type(e).__name__}: {e}")
    try:
        base = man["upstream"]["base_commit"]
        version = man["upstream"]["version"]
        tree = man["applied_tree"]
        patches = [(p["file"], p["sha256"]) for p in man["patches"]]
        series_sha = man["series_sha256"]
        ident = {k: man["git_identity"][k] for k in IDENTITY_KEYS}
    except (KeyError, TypeError) as e:
        raise Fail(f"bundle manifest {mpath} lacks a field: {e}")
    if not patches:
        raise Fail(f"bundle manifest {mpath} lists no patches")
    for name, want in patches:
        if os.path.basename(name) != name or name in ("", ".", ".."):
            raise Fail(f"bundle patch name not a plain file name: {name!r}")
        p = os.path.join(bundle, name)
        if not os.path.isfile(p):
            raise Fail(f"bundle patch missing {p}")
        got = sha256_file(p)
        if got != want:
            raise Fail(f"bundle patch sha256 mismatch {name}: file {got} manifest {want}")
    spath = os.path.join(bundle, "series")
    if not os.path.isfile(spath):
        raise Fail(f"bundle series missing {spath}")
    got = sha256_file(spath)
    if got != series_sha:
        raise Fail(f"bundle series_sha256 mismatch: file {got} manifest {series_sha}")
    with open(spath, encoding="utf-8") as f:
        series = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if series != [n for n, _ in patches]:
        raise Fail(f"bundle series {series} differs from the manifest patches {[n for n, _ in patches]}")
    lic = man.get("license_file")
    if lic:
        lp = os.path.join(bundle, lic)
        if not os.path.isfile(lp):
            raise Fail(f"bundle licence file missing {lp}")
        if man.get("license_sha256") and sha256_file(lp) != man["license_sha256"]:
            raise Fail(f"bundle license_sha256 mismatch {lic}")
    for v, k in ((base, "base_commit"), (tree, "applied_tree")):
        if not isinstance(v, str) or len(v) != 40:
            raise Fail(f"bundle manifest {k} is not a full hash: {v!r}")
    man["_checked"] = {
        "base": base,
        "version": version,
        "tree": tree,
        "patches": patches,
        "identity": ident,
        "marker": (man.get("overlay") or {}).get("marker") or MARKER_DEFAULT,
    }
    say(
        f"OVERLAY bundle ok name={man.get('name')} base={base} tree={tree} patches={len(patches)} "
        f"manifest_sha256={sha256_file(mpath)}"
    )
    return man


# ======================================================================================= verify
def read_marker(overlay, marker_name=MARKER_DEFAULT):
    path = os.path.join(overlay, marker_name)
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        raise Fail(f"marker unreadable {path}: {type(e).__name__}: {e}")
    if not isinstance(m, dict):
        raise Fail(f"marker {path} is not a JSON object")
    return m


def compare_modules(lib_dir, reference_lib):
    """Problems (list of str) when the module name sets of lib_dir and reference_lib differ."""
    mo = module_names(lib_dir)
    if not os.path.isdir(reference_lib):
        say(f"OVERLAY so_modules overlay={','.join(mo)} reference=missing:{reference_lib} match=0")
        return ["reference_lib_missing"]
    mr = module_names(reference_lib)
    ok = bool(mo) and mo == mr
    say(f"OVERLAY so_modules overlay={','.join(mo)} reference={','.join(mr)} match={int(ok)}")
    return [] if ok else ["so_modules"]


def verify_dir(overlay, man, reference_lib=None):
    """Problems (list of str, empty = ok) of an overlay directory against the checked manifest."""
    c = man["_checked"]
    try:
        m = read_marker(overlay, c["marker"])
    except Fail as e:
        say(f"OVERLAY verify overlay={overlay} result=marker_unreadable detail={str(e)[:300]}")
        return ["marker_unreadable"]
    bad = []
    if m.get("schema") != SCHEMA:
        bad.append("schema")
    for key, want in (("base_commit", c["base"]), ("applied_tree", c["tree"])):
        if m.get(key) != want:
            bad.append(key)
    try:
        got = [(p["file"], p["sha256"]) for p in m.get("patches") or []]
    except (KeyError, TypeError):
        got = None
    if got != c["patches"]:
        bad.append("patches")
    lib = os.path.join(overlay, LIB_REL)
    want_so = m.get("so") if isinstance(m.get("so"), dict) else {}
    have = so_files(lib)
    if not want_so or set(want_so) != set(have):
        bad.append("so_set")
    for n in sorted(set(want_so) & set(have)):
        if sha256_file(have[n]) != want_so[n]:
            bad.append("so_hash:" + n)
    if reference_lib:
        bad += compare_modules(lib, reference_lib)
    say(f"OVERLAY verify overlay={overlay} so={len(have)} result={','.join(bad) or 'ok'}")
    return bad


IMPORT_CHECK = r"""
import importlib, os, sys
ov = os.path.realpath(sys.argv[1]) + os.sep
try:
    import torch
    tv = torch.__version__
except ImportError:
    tv = "none"
bad = []
try:
    import curobo
    f, v = os.path.realpath(curobo.__file__), getattr(curobo, "__version__", "?")
except Exception as e:
    f, v = "ERR:%s:%s" % (type(e).__name__, str(e)[:160]), "?"
print("OVERLAY import curobo=%s version=%s torch=%s" % (f, v, tv))
if not f.startswith(ov):
    bad.append("curobo")
for n in [x for x in sys.argv[2].split(",") if x]:
    try:
        p = os.path.realpath(importlib.import_module("curobo.curobolib." + n).__file__)
    except Exception as e:
        p = "ERR:%s:%s" % (type(e).__name__, str(e)[:160])
    print("OVERLAY import curobo.curobolib.%s=%s" % (n, p))
    if not p.startswith(ov):
        bad.append(n)
if bad:
    print("OVERLAY import not_in_overlay=%s sys_path_head=%s" % (",".join(bad), sys.path[:5]))
sys.exit(1 if bad else 0)
"""


def import_check(overlay, python, timeout=600):
    """Problems (list of str) of importing curobo and its extension modules from <overlay>/src."""
    mods = module_names(os.path.join(overlay, LIB_REL))
    env = dict(os.environ)
    src = os.path.join(os.path.abspath(overlay), "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        p = subprocess.run(
            [python, "-c", IMPORT_CHECK, overlay, ",".join(mods)],
            cwd=overlay,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        say(f"OVERLAY import result=error detail={type(e).__name__}: {str(e)[:300]}")
        return ["import_check_error"]
    for line in p.stdout.splitlines():
        say(line[:400])
    say(
        f"OVERLAY import rc={p.returncode} modules={len(mods)} result={'ok' if p.returncode == 0 else 'fail'}"
    )
    return [] if p.returncode == 0 else ["import"]


def checks(overlay, man, a):
    """verify + module-set comparison + import check; raises Fail(2) on any problem."""
    bad = verify_dir(overlay, man, a.reference_lib)
    if bad:
        raise Fail(f"overlay does not verify {overlay}: {','.join(bad)}")
    if a.reference_lib is None:
        say("OVERLAY so_modules reference=none (no --reference-lib)")
    if a.no_import_check:
        say("OVERLAY import skipped (--no-import-check)")
    elif import_check(overlay, a.python_exe):
        raise Fail(f"import check: cuRobo does not resolve to {overlay}")


# ======================================================================================= build
class Build:
    """State of one build: temporary directory and the running build process (for the signal path)."""

    def __init__(self):
        self.tmp = None
        self.proc = None

    def kill_child(self, grace=10.0):
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        for sig, wait_s in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(p.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                p.wait(timeout=wait_s)
                return
            except subprocess.TimeoutExpired:
                continue

    def cleanup(self):
        t, self.tmp = self.tmp, None
        if t and os.path.lexists(t):
            shutil.rmtree(t, ignore_errors=True)
            say(f"OVERLAY cleanup tmp={t} removed={int(not os.path.lexists(t))}")


def export_tree(repo, dest):
    os.mkdir(dest)
    arch = subprocess.Popen(
        GIT + ["-C", repo, "archive", "--format=tar", "HEAD"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    try:
        tar = subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=arch.stdout, stderr=subprocess.PIPE)
    finally:
        arch.stdout.close()
        rc_arch = arch.wait()
    if rc_arch != 0 or tar.returncode != 0:
        raise Fail(f"export failed git_archive_rc={rc_arch} tar_rc={tar.returncode}: {tar.stderr[-300:]!r}")
    tracked = len([x for x in git(["-C", repo, "ls-files", "-z"]).split("\0") if x])
    exported = 0
    for root, dirs, files in os.walk(dest):
        exported += len(files) + sum(1 for d in dirs if os.path.islink(os.path.join(root, d)))
    say(f"OVERLAY export tracked={tracked} exported={exported}")
    if tracked != exported:
        raise Fail(f"export count mismatch tracked={tracked} exported={exported}")


def run_build(b, cmd, cwd, env, log_path, timeout):
    """Runs cmd in its own process group with output to log_path; returns (rc, wall_s, timed_out)."""
    t0 = time.time()
    with open(log_path, "wb") as log:
        b.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = b.proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            say(f"OVERLAY build timeout after_s={timeout:g} (SIGTERM to the process group)")
            b.kill_child(grace=KILL_GRACE_S)
            rc, timed_out = None, True
    b.proc = None
    return rc, round(time.time() - t0, 1), timed_out


def tail_log(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()[-TAIL_LINES:]
    except OSError:
        lines = ["<no build log>"]
    for line in lines:
        say("OVERLAY BUILDLOG | " + line[:TAIL_WIDTH])


def write_marker(path, marker):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(marker, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def build_fresh(b, a, man, out):
    c = man["_checked"]
    parent, name = os.path.split(out)
    b.tmp = tempfile.mkdtemp(prefix=f".{name}.building.", dir=parent)
    repo, o, bt = os.path.join(b.tmp, "git"), os.path.join(b.tmp, "ov"), os.path.join(b.tmp, "bt")
    say(f"OVERLAY build tmp={b.tmp}")
    git(["clone", "-q", "--no-hardlinks", "--no-checkout", a.source_real, repo])
    git(["-C", repo, "checkout", "-q", "-b", "mp", c["base"]])
    env_am = dict(os.environ)
    env_am.update(c["identity"])
    for pname, _ in c["patches"]:
        p = subprocess.run(
            GIT + ["-C", repo, "am", "-q", os.path.join(os.path.abspath(a.bundle), pname)],
            env=env_am,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if p.returncode != 0:
            say(f"OVERLAY am_failed patch={pname} detail={p.stdout.strip()[-300:]!r}")
            raise Fail(f"git am {pname} failed rc={p.returncode}")
    tree = git(["-C", repo, "rev-parse", "HEAD^{tree}"])
    head = git(["-C", repo, "rev-parse", "HEAD"])
    say(
        f"OVERLAY am head={head} tree={tree} want_tree={c['tree']} "
        f"commit_match={int(head == man.get('applied_commit'))}"
    )
    if tree != c["tree"]:
        raise Fail(f"tree mismatch {tree} != {c['tree']}")
    export_tree(repo, o)

    py_dir = os.path.dirname(a.python_exe)
    build_env = {
        "FORCE_CUDA": "1",
        "TORCH_CUDA_ARCH_LIST": a.arch_list,
        "CUDA_HOME": a.cuda_home,
        "MAX_JOBS": str(a.jobs),
        "SETUPTOOLS_SCM_PRETEND_VERSION": c["version"],
        "PATH": os.pathsep.join([py_dir, os.path.join(a.cuda_home, "bin"), os.environ.get("PATH", "")]),
    }
    env = dict(os.environ)
    env.update(build_env)
    env["PYTHONNOUSERSITE"] = "1"
    nvcc = first_line(["nvcc", "--version"], env, needle="release")
    gcc = first_line(["gcc", "--version"], env)
    template = a.build_cmd_template
    cmd = [x.replace("{python}", a.python_exe).replace("{build_temp}", bt) for x in template]
    say(
        f'OVERLAY build_env nvcc="{nvcc}" gcc="{gcc}" arch={a.arch_list} max_jobs={a.jobs} '
        f"cuda_home={a.cuda_home} timeout_s={a.timeout:g}"
    )
    say(f"OVERLAY build_cmd {json.dumps(template)}")
    rc, wall, timed_out = run_build(b, cmd, o, env, os.path.join(o, BUILD_LOG), a.timeout)
    say(f"OVERLAY build rc={rc} wall_s={wall} timed_out={int(timed_out)}")
    if timed_out or rc != 0:
        tail_log(os.path.join(o, BUILD_LOG))
        raise Fail("build timed out" if timed_out else f"build rc={rc}", code=3)

    lib = os.path.join(o, LIB_REL)
    marker = {
        "schema": SCHEMA,
        "patch_set": man.get("name"),
        "base_commit": c["base"],
        "applied_tree": tree,
        "applied_commit": head,
        "patches": [{"file": n, "sha256": s} for n, s in c["patches"]],
        "source": a.source_real,
        "build_cmd": list(template),
        "build_env": build_env,
        "nvcc": nvcc,
        "gcc": gcc,
        "python": a.python,
        "so": {n: sha256_file(p) for n, p in so_files(lib).items()},
        "built_utc": utc_now(),
        "host": socket.gethostname(),
    }
    write_marker(os.path.join(o, c["marker"]), marker)
    say(f"OVERLAY marker so={len(marker['so'])} file={os.path.join(o, c['marker'])}")
    checks(o, man, a)
    try:
        os.rename(o, out)
    except OSError as e:
        say(f"OVERLAY lost_race overlay={out} (discarding own build: {type(e).__name__})")
        return "lost_race"
    say(f"OVERLAY built overlay={out}")
    return "built"


def resolve_python(python):
    exe = python if os.sep in python else shutil.which(python)
    if not exe or not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        raise Fail(f"--python not an executable: {python}")
    return os.path.abspath(exe)


def check_source(source, base):
    if not os.path.isdir(source):
        raise Fail(f"--source not a directory: {source}")
    real = os.path.realpath(source)
    if git(["-C", real, "rev-parse", "--git-dir"], check=False) is None:
        raise Fail(f"--source is not a git checkout: {source}")
    if git(["-C", real, "cat-file", "-e", base + "^{commit}"], check=False) is None:
        raise Fail(f"--source {source} does not contain the base commit {base}")
    say(f"OVERLAY source {real} has_base=1")
    return real


def build_main(a):
    b = Build()
    result, rc = "failed", 2
    out = os.path.abspath(a.output)

    def on_signal(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise Interrupted(signum)

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    say(f"OVERLAY start cmd=build version={VERSION} output={out} host={socket.gethostname()} utc={utc_now()}")
    try:
        try:
            a.build_cmd_template = DEFAULT_BUILD_CMD
            if a.build_command is not None:
                try:
                    t = json.loads(a.build_command)
                except ValueError as e:
                    raise Fail(f"--build-command is not JSON: {e}")
                if not isinstance(t, list) or not t or not all(isinstance(x, str) for x in t):
                    raise Fail("--build-command must be a non-empty JSON list of strings")
                a.build_cmd_template = t
            if a.timeout <= 0 or a.jobs <= 0:
                raise Fail("--timeout and --jobs must be positive")
            man = load_bundle(a.bundle)
            a.source_real = check_source(a.source, man["_checked"]["base"])
            a.python_exe = resolve_python(a.python)
            if os.path.lexists(out):
                if not os.path.isdir(out) or os.path.islink(out):
                    raise Fail(f"--output exists and is not a directory: {out}")
                say(f"OVERLAY reuse overlay={out}")
                checks(out, man, a)
                result = "reused"
            else:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                result = build_fresh(b, a, man, out)
                b.cleanup()
                if result == "lost_race":
                    checks(out, man, a)
                    result = "reused_after_race"
            rc = 0
        except Fail as e:
            say(f"OVERLAY_FATAL {e} utc={utc_now()}")
            rc = e.code
        except Interrupted as e:
            name = "sigterm" if e.signum == signal.SIGTERM else "sigint"
            say(f"OVERLAY {name} utc={utc_now()}")
            b.kill_child()
            result, rc = name, 128 + e.signum
        finally:
            b.kill_child()
            b.cleanup()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    if rc != 0 and result not in ("sigterm", "sigint"):
        result = "failed"
    say(f"OVERLAY_DONE cmd=build result={result} rc={rc} overlay={out} utc={utc_now()}")
    return rc


def verify_main(a):
    try:
        man = load_bundle(a.bundle)
        if not os.path.isdir(a.overlay):
            raise Fail(f"--overlay not a directory: {a.overlay}")
        bad = verify_dir(os.path.abspath(a.overlay), man, a.reference_lib)
        rc = 2 if bad else 0
    except Fail as e:
        say(f"OVERLAY_FATAL {e} utc={utc_now()}")
        rc = e.code
    say(f"OVERLAY_DONE cmd=verify result={'ok' if rc == 0 else 'failed'} rc={rc}")
    return rc


def identity_main(a):
    path = os.path.join(a.overlay, MARKER_DEFAULT)
    try:
        m = read_marker(a.overlay)
    except Fail as e:
        say(f"OVERLAY_FATAL {e} utc={utc_now()}")
        return 2
    m["overlay"] = os.path.realpath(a.overlay)
    m["marker_sha256"] = sha256_file(path)
    print(json.dumps(m, sort_keys=True), flush=True)
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build or reuse an overlay")
    b.add_argument("--source", required=True, help="git checkout of cuRobo that contains the base commit")
    b.add_argument("--bundle", required=True, help="patch bundle directory (manifest.json, series, *.patch)")
    b.add_argument("--output", required=True, help="overlay directory to create (or reuse after checks)")
    b.add_argument(
        "--python", required=True, help="interpreter with torch; runs setup.py and the import check"
    )
    b.add_argument("--jobs", type=int, default=8, help="MAX_JOBS")
    b.add_argument("--arch-list", default="8.0;8.6;8.9;9.0+PTX", help="TORCH_CUDA_ARCH_LIST")
    b.add_argument("--cuda-home", default="/usr/local/cuda", help="CUDA_HOME")
    b.add_argument("--timeout", type=float, default=2700.0, help="wall-clock limit of the build command (s)")
    b.add_argument("--reference-lib", default=None, help="dir with the installed build's *.so (curobolib)")
    b.add_argument("--no-import-check", action="store_true", help="skip the import check")
    b.add_argument("--build-command", default=None, help="JSON list replacing the setup.py build_ext command")
    v = sub.add_parser("verify", help="check an overlay against a bundle")
    v.add_argument("--overlay", required=True)
    v.add_argument("--bundle", required=True)
    v.add_argument("--reference-lib", default=None)
    i = sub.add_parser("identity", help="print the marker as one JSON line")
    i.add_argument("--overlay", required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "build":
        return build_main(a)
    if a.cmd == "verify":
        return verify_main(a)
    return identity_main(a)


if __name__ == "__main__":
    sys.exit(main())
