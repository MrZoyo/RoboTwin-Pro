"""RoboTwin patch set: export, apply, all-off equivalence check and identity.

Standard library only. Calls the system ``git`` and never imports RoboTwin code.
"""

import ast
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .common import identity, read, require, sha

BUNDLE = Path(__file__).resolve().parent / "bundled" / "robotwin_patches_v1"
MANIFEST = "manifest.json"
SERIES = "series"
FIXES = "fixes.v1.json"
NOTICE = "NOTICE.md"
SWITCH_MODULE = "_mp_fixes"
SWITCH_FILE = "envs/_mp_fixes.py"
SWITCH_CALLS = ("on", "on_any")
PROFILE_KEYS = {"schema", "name", "fixes", "description"}
PROFILE_SCHEMA = 1
DEFAULT_BRANCH = "mp-robotwin-patches-v1"
# Fixed identity and dates: commits made by `git am` and the exported patch bytes do not depend on
# who runs the tool or when.
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "model-profiling",
    "GIT_AUTHOR_EMAIL": "model-profiling@noreply.invalid",
    "GIT_COMMITTER_NAME": "model-profiling",
    "GIT_COMMITTER_EMAIL": "model-profiling@noreply.invalid",
    "GIT_AUTHOR_DATE": "2026-12-08T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-12-08T00:00:00+00:00",
}
FORMAT_PATCH = [
    "-c",
    "diff.noprefix=false",
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "format.signOff=false",
    "format-patch",
    "--no-signature",
    "--zero-commit",
    "-N",
    "--full-index",
    "--diff-algorithm=myers",
]
AM = ["-c", "commit.gpgSign=false", "-c", "core.autocrlf=false", "am", "--whitespace=nowarn", "--quiet"]
FIX_TRAILER = "Fix-Id:"


def _git(root, *args, env=None, check=True):
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        env=None if env is None else {**os.environ, **env},
    )
    if check and proc.returncode != 0:
        raise ValueError(f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc


def _out(root, *args):
    return _git(root, *args).stdout.decode().strip()


def series_identity(patches):
    return identity([{"file": p["file"], "sha256": p["sha256"]} for p in patches])


def _read_series(directory):
    """The fixes table may already contain the next revision during a refresh."""
    for name in (MANIFEST, SERIES, FIXES, NOTICE):
        require(not (directory / name).is_symlink(), f"Unexpected symlink in patch bundle: {name}")
    manifest = read(directory / MANIFEST)
    require(manifest.get("schema_version") == 1, "Unsupported patch set manifest schema")
    if "notice_sha256" in manifest:
        require(
            (directory / NOTICE).is_file() and sha(directory / NOTICE) == manifest["notice_sha256"],
            "Patch attribution notice missing or changed",
        )
    names = [line for line in (directory / SERIES).read_text().splitlines() if line.strip()]
    patches = manifest["patches"]
    require(names == [p["file"] for p in patches], "series and manifest patch order differ")
    require(
        sorted(names) == sorted(p.name for p in directory.glob("*.patch")),
        "Patch files in the bundle differ from series",
    )
    for p in patches:
        path = directory / p["file"]
        require(not path.is_symlink() and path.is_file(), f"Expected a regular patch: {p['file']}")
        require(sha(path) == p["sha256"], f"Patch file changed: {p['file']}")
    require(series_identity(patches) == manifest["series_sha256"], "series_sha256 does not match patches")
    return manifest


def load_bundle(directory=None):
    """Read a bundle and check series, patch files, fixes table and their hashes agree."""
    directory = Path(directory or BUNDLE).resolve()
    manifest = _read_series(directory)
    patches = manifest["patches"]
    require(sha(directory / FIXES) == manifest["fixes_sha256"], "Fix table changed")
    fixes = read(directory / FIXES)
    registered = [i for p in patches for i in p["fix_ids"]]
    require(len(registered) == len(set(registered)), "A fix ID is registered by two patches")
    require(
        [f["id"] for f in fixes["fixes"]] == registered,
        "Fix table IDs differ from the IDs registered by the patches",
    )
    for f in fixes["fixes"]:
        owner = next(p["file"] for p in patches if f["id"] in p["fix_ids"])
        require(f["patch"] == owner, f"Fix {f['id']} names the wrong patch")
    return {"directory": directory, "manifest": manifest, "fixes": fixes, "fix_ids": registered}


def validate_profile(path, fix_ids):
    """Apply the same rules as envs/_mp_fixes.py to a profile file; return its identity."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw.decode())
    require(isinstance(data, dict), "Fix profile must be a JSON object")
    require(set(data) <= PROFILE_KEYS, f"Unknown fix profile keys: {sorted(set(data) - PROFILE_KEYS)}")
    require(type(data.get("schema")) is int and data["schema"] == PROFILE_SCHEMA, "Wrong fix profile schema")
    require(isinstance(data.get("name"), str) and data["name"], "Fix profile needs a name")
    fixes = data.get("fixes")
    require(isinstance(fixes, dict), "Fix profile needs a fixes object")
    for key, value in fixes.items():
        require(key in fix_ids, f"Unregistered fix ID in profile: {key}")
        require(type(value) is bool, f"Fix {key} must be true or false")
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "name": data["name"],
        "enabled": sorted(k for k, v in fixes.items() if v),
    }


# ---------------------------------------------------------------------------
# All-off equivalence


class _Switch(ast.Constant):
    """A boolean that comes from a switch call; only these are folded."""


def _switch(value, like):
    return ast.copy_location(_Switch(value=value), like)


def _is_switch(node):
    return isinstance(node, _Switch)


def _is_switch_call(node):
    f = node.func
    return (
        isinstance(f, ast.Attribute)
        and f.attr in SWITCH_CALLS
        and isinstance(f.value, ast.Name)
        and f.value.id == SWITCH_MODULE
    )


def _is_switch_import(node):
    # `from . import _mp_fixes` / `from .. import _mp_fixes` inside envs/, or
    # `from envs import _mp_fixes` in modules outside the envs package.
    return (
        isinstance(node, ast.ImportFrom)
        and ((node.level >= 1 and node.module is None) or (node.level == 0 and node.module == "envs"))
        and [(a.name, a.asname) for a in node.names] == [(SWITCH_MODULE, None)]
    )


class _Fold(ast.NodeTransformer):
    """Replace switch calls with constants and fold only what that makes constant.

    A switch call is True when it names a fix in `enabled`, else False.
    """

    def __init__(self, enabled=()):
        self.enabled = frozenset(enabled)
        self.ids = set()
        self.errors = []

    def visit_Call(self, node):
        if not _is_switch_call(node):
            return self.generic_visit(node)
        value = False
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                self.ids.add(arg.value)
                value = value or arg.value in self.enabled
            elif (
                isinstance(arg, ast.Starred)
                and isinstance(arg.value, ast.Attribute)
                and isinstance(arg.value.value, ast.Name)
                and arg.value.value.id == SWITCH_MODULE
            ):
                if self.enabled:
                    self.errors.append(
                        f"line {node.lineno}: cannot resolve *{SWITCH_MODULE} IDs with fixes on"
                    )
            else:
                self.errors.append(f"line {node.lineno}: switch arguments must be string literals")
        if node.keywords or not node.args:
            self.errors.append(f"line {node.lineno}: switch call needs positional fix IDs only")
        return _switch(value, node)

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and _is_switch(node.operand):
            return _switch(not node.operand.value, node)
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        absorbing = isinstance(node.op, ast.Or)  # True decides `or`, False decides `and`
        values = list(node.values)
        # Only leading constants fold: `x and False` still evaluates x.
        while values and _is_switch(values[0]):
            if values[0].value is absorbing:
                return values[0]
            values.pop(0)
        if not values:
            return _switch(not absorbing, node)
        if len(values) == 1:
            return values[0]
        node.values = values
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        if _is_switch(node.test):
            return node.body if node.test.value else node.orelse
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        if _is_switch(node.test):
            return node.body if node.test.value else node.orelse
        return node

    def visit_ImportFrom(self, node):
        return None if _is_switch_import(node) else node


def fold_switches(tree, enabled=()):
    """Return (tree with the `enabled` fixes on and every other switch off, fix IDs named, errors)."""
    folder = _Fold(enabled)
    tree = folder.visit(tree)
    return tree, folder.ids, folder.errors


def _line(node):
    return getattr(node, "lineno", None)


def _snippet(node):
    if _is_switch(node):
        return f"<unfolded switch value {node.value}>"
    if isinstance(node, ast.AST):
        try:
            text = ast.unparse(node)
        except Exception:  # noqa: BLE001 - best-effort description only
            text = ast.dump(node)
    else:
        text = repr(node)
    return text if len(text) <= 160 else text[:157] + "..."


def first_difference(patched, base, path="module", lines=(None, None)):
    """Walk two ASTs together and describe the first place they differ."""
    if isinstance(patched, ast.AST) and isinstance(base, ast.AST):
        lines = (_line(patched) or lines[0], _line(base) or lines[1])
        if type(patched).__name__ != type(base).__name__:
            return _describe(path, patched, base, lines)
        for field in base._fields:
            found = first_difference(
                getattr(patched, field, None), getattr(base, field, None), f"{path}.{field}", lines
            )
            if found:
                return found
        return None
    if isinstance(patched, list) and isinstance(base, list):
        for index, (a, b) in enumerate(zip(patched, base)):
            found = first_difference(a, b, f"{path}[{index}]", lines)
            if found:
                return found
        if len(patched) != len(base):
            n = min(len(patched), len(base))
            a = patched[n] if len(patched) > n else None
            b = base[n] if len(base) > n else None
            sub = (_line(a) or lines[0], _line(b) or lines[1])
            return _describe(f"{path}[{n}] (length {len(patched)} vs {len(base)})", a, b, sub)
        return None
    if type(patched) is not type(base) or patched != base:
        return _describe(path, patched, base, lines)
    return None


def _describe(path, patched, base, lines):
    return {
        "ast_path": path,
        "patched_line": lines[0],
        "base_line": lines[1],
        "patched": _snippet(patched),
        "base": _snippet(base),
    }


def compare_all_off(base_text, patched_text, name="<file>", enabled=()):
    """Compare a patched file, folded with only `enabled` fixes on, against a reference file.

    With no fix enabled the reference is the base file (all-off equivalence); with one fix
    enabled it is the upstream file the fix backports (fidelity). difference None means equal.
    """
    base = ast.parse(base_text, filename=name)
    folded, ids, errors = fold_switches(ast.parse(patched_text, filename=name), enabled)
    result = {"switch_ids": sorted(ids), "errors": errors, "difference": None}
    if ast.dump(folded) != ast.dump(base):
        result["difference"] = first_difference(folded, base) or {
            "ast_path": "module",
            "detail": "dump differs",
        }
    return result


def _known_ids(text):
    """Keys of the KNOWN dict literal in envs/_mp_fixes.py."""
    for node in ast.parse(text).body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "KNOWN" and isinstance(node.value, ast.Dict):
            keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
            require(len(keys) == len(node.value.keys), "KNOWN must be a literal dict of string keys")
            return keys
    raise ValueError(f"{SWITCH_FILE} has no literal KNOWN dict")


def _changes(root, base):
    """Tracked changes of the working tree against base, plus untracked files."""
    raw = _git(
        root, "diff", "--raw", "-z", "--no-renames", "--no-ext-diff", "--ignore-submodules=dirty", base
    )
    parts = raw.stdout.decode().split("\0")
    changes = []
    for i in range(0, len(parts) - 1, 2):
        old_mode, new_mode, _, _, status = parts[i].lstrip(":").split(" ")
        changes.append({"path": parts[i + 1], "status": status, "old_mode": old_mode, "new_mode": new_mode})
    untracked = _git(root, "ls-files", "-z", "--others", "--exclude-standard").stdout.decode().split("\0")
    changes += [{"path": p, "status": "A?", "old_mode": None, "new_mode": None} for p in untracked if p]
    return sorted(changes, key=lambda c: c["path"])


def verify(source, bundle_dir=None):
    """Static check that the checkout behaves like the base with every switch off."""
    b = load_bundle(bundle_dir)
    m = b["manifest"]
    root = Path(source).resolve()
    base = m["upstream"]["base_commit"]
    _git(root, "cat-file", "-e", base + "^{commit}")
    allowed_new = set(m["new_files"])
    files, problems, used_ids = [], [], set()
    for c in _changes(root, base):
        path, row = c["path"], {"path": c["path"], "status": c["status"]}
        files.append(row)
        if c["status"].startswith("A"):
            row["check"] = "new file on allow list" if path in allowed_new else "new file not allowed"
            if path not in allowed_new:
                problems.append(f"{path}: new file is not on the manifest allow list")
            continue
        if c["status"] != "M" or c["old_mode"] != c["new_mode"]:
            row["check"] = "deleted or mode/type changed"
            problems.append(f"{path}: status {c['status']} {c['old_mode']}->{c['new_mode']} is not allowed")
            continue
        if not path.endswith(".py"):
            row["check"] = "bytes differ from base"
            problems.append(f"{path}: non-Python base file changed")
            continue
        base_text = _git(root, "show", f"{base}:{path}").stdout.decode()
        try:
            r = compare_all_off(base_text, (root / path).read_text(), path)
        except SyntaxError as error:
            row["check"] = "syntax error"
            problems.append(f"{path}: {error}")
            continue
        used_ids |= set(r["switch_ids"])
        row.update(r)
        if r["errors"] or r["difference"]:
            row["check"] = "differs with every switch off"
            problems.append(f"{path}: {r['difference'] or r['errors']}")
        else:
            row["check"] = "AST equal with every switch off"
    switch_path = root / SWITCH_FILE
    known = _known_ids(switch_path.read_text()) if switch_path.is_file() else []
    if not switch_path.is_file():
        problems.append(f"{SWITCH_FILE} is missing; the patch set is not applied")
    elif sorted(known) != sorted(b["fix_ids"]):
        problems.append(f"KNOWN {sorted(known)} differs from manifest fix IDs {sorted(b['fix_ids'])}")
    if used_ids - set(known):
        problems.append(f"Switch calls name unregistered IDs: {sorted(used_ids - set(known))}")
    for path in allowed_new:
        if not (root / path).is_file():
            problems.append(f"{path}: expected new file is missing")
    head_tree = _out(root, "rev-parse", "HEAD^{tree}")
    clean = _out(root, "status", "--porcelain", "--ignore-submodules=dirty") == ""
    return {
        "ok": not problems,
        "status": "equivalent_when_all_off" if not problems else "not_equivalent",
        "source": str(root),
        "base_commit": base,
        "files": files,
        "problems": problems,
        "switch_ids_used": sorted(used_ids),
        "known_ids": known,
        "head_tree": head_tree,
        "worktree_clean": clean,
        "tree_matches_manifest": clean and head_tree == m["applied_tree"],
    }


def _patched_files(patch_text):
    return sorted(
        {line.split(" b/", 1)[1] for line in patch_text.splitlines() if line.startswith("diff --git a/")}
    )


def fidelity(source, bundle_dir=None):
    """Check each backport against its upstream commit.

    For every fix with a `fidelity` entry in the fix table: fold that fix on and every other
    switch off, then compare each listed file with the same file at the upstream commit (AST),
    or compare a new data file with the upstream file byte for byte. The comparison is only
    meaningful when the upstream commit is the only change to that file after the base; this
    is checked too. The checkout must contain the upstream commits.
    """
    b = load_bundle(bundle_dir)
    root = Path(source).resolve()
    base = b["manifest"]["upstream"]["base_commit"]
    results, problems = [], []
    for fix in b["fixes"]["fixes"]:
        spec = fix.get("fidelity")
        if not spec:
            continue
        commit = fix["upstream_reference"]["commit"]
        row = {"id": fix["id"], "commit": commit, "files": [], "not_compared": spec.get("not_compared", [])}
        results.append(row)
        patch_files = set(_patched_files((b["directory"] / fix["patch"]).read_text())) - {SWITCH_FILE}
        listed = {f["path"] for f in spec["files"]} | {f["path"] for f in row["not_compared"]}
        if patch_files != listed:
            problems.append(
                f"{fix['id']}: fidelity lists {sorted(listed)}, patch changes {sorted(patch_files)}"
            )
        if _git(root, "cat-file", "-e", commit + "^{commit}", check=False).returncode:
            row["check"] = "upstream commit not in checkout"
            problems.append(f"{fix['id']}: upstream commit {commit} not in the checkout")
            continue
        for f in spec["files"]:
            item = {"path": f["path"], "upstream_path": f["upstream_path"], "compare": f["compare"]}
            row["files"].append(item)
            history = _out(root, "log", "--format=%H", f"{base}..{commit}", "--", f["upstream_path"]).split()
            item["upstream_changes_since_base"] = history
            if history != [commit]:
                item["check"] = "upstream file has other changes since base"
                problems.append(f"{fix['id']}: {f['upstream_path']} changed by {history} since base")
                continue
            target = _git(root, "show", f"{commit}:{f['upstream_path']}").stdout
            current = (root / f["path"]).read_bytes()
            if f["compare"] == "bytes":
                equal = target == current
                item["check"] = "bytes equal" if equal else "bytes differ"
            else:
                require(f["compare"] == "ast", f"Unknown fidelity comparison {f['compare']}")
                r = compare_all_off(target.decode(), current.decode(), f["path"], enabled={fix["id"]})
                item.update({"errors": r["errors"], "difference": r["difference"]})
                equal = not r["errors"] and r["difference"] is None
                item["check"] = "AST equal with only this fix on" if equal else "AST differs"
            if not equal:
                problems.append(f"{fix['id']}: {f['path']} {item['check']}: {item.get('difference')}")
        row["check"] = (
            "faithful" if not any(p.startswith(fix["id"] + ":") for p in problems) else "not faithful"
        )
    return {
        "ok": not problems,
        "status": "faithful_to_upstream" if not problems else "not_faithful",
        "source": str(root),
        "fixes": results,
        "problems": problems,
    }


# ---------------------------------------------------------------------------
# Export, apply, identity


def export(output, bundle_dir=None):
    b = load_bundle(bundle_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    names = [p["file"] for p in b["manifest"]["patches"]] + [SERIES, MANIFEST, FIXES, NOTICE]
    for name in names:
        shutil.copyfile(b["directory"] / name, output / name)
    return {
        "ok": True,
        "output": str(output.resolve()),
        "files": names,
        "base_commit": b["manifest"]["upstream"]["base_commit"],
        "applied_tree": b["manifest"]["applied_tree"],
        "series_sha256": b["manifest"]["series_sha256"],
    }


def apply(source, bundle_dir=None, branch=DEFAULT_BRANCH):
    b = load_bundle(bundle_dir)
    m = b["manifest"]
    root = Path(source).resolve()
    base = m["upstream"]["base_commit"]
    require(_out(root, "rev-parse", "HEAD") == base, f"Checkout HEAD is not the base commit {base}")
    require(_out(root, "status", "--porcelain") == "", "Checkout has local changes or untracked files")
    _git(root, "checkout", "-q", "-b", branch)
    for p in m["patches"]:
        proc = _git(root, *AM, str(b["directory"] / p["file"]), env=GIT_IDENTITY, check=False)
        if proc.returncode != 0:
            _git(root, "am", "--abort", check=False)
            raise ValueError(f"git am failed on {p['file']}: {proc.stderr.decode(errors='replace').strip()}")
    tree = _out(root, "rev-parse", "HEAD^{tree}")
    require(tree == m["applied_tree"], f"Applied tree {tree} differs from manifest {m['applied_tree']}")
    return {
        "ok": True,
        "source": str(root),
        "branch": branch,
        "base_commit": base,
        "head": _out(root, "rev-parse", "HEAD"),
        "applied_tree": tree,
        "tree_matches_manifest": True,
        "patches": [p["file"] for p in m["patches"]],
    }


def patch_identity(source, profile=None, bundle_dir=None):
    b = load_bundle(bundle_dir)
    m = b["manifest"]
    root = Path(source).resolve()
    base = m["upstream"]["base_commit"]
    tree = _out(root, "rev-parse", "HEAD^{tree}")
    clean = _out(root, "status", "--porcelain", "--ignore-submodules=dirty") == ""
    ancestor = _git(root, "merge-base", "--is-ancestor", base, "HEAD", check=False).returncode == 0
    return {
        "ok": True,
        "source": str(root),
        "base_commit": base,
        "base_is_ancestor": ancestor,
        "head": _out(root, "rev-parse", "HEAD"),
        "head_tree": tree,
        "worktree_clean": clean,
        "tree_matches_manifest": clean and tree == m["applied_tree"],
        "manifest_sha256": sha(b["directory"] / MANIFEST),
        "series_sha256": m["series_sha256"],
        "fix_ids": b["fix_ids"],
        "profile": None if profile is None else validate_profile(profile, b["fix_ids"]),
        "profile_env": m["fix_profile_env"],
    }


def _fix_ids_of(patch_text):
    message = patch_text.split("\n---\n", 1)[0]
    return [line[len(FIX_TRAILER) :].strip() for line in message.splitlines() if line.startswith(FIX_TRAILER)]


def _stage_series(root, directory, old):
    base = old["upstream"]["base_commit"]
    _git(root, *FORMAT_PATCH, "-o", str(directory), f"{base}..HEAD")
    names = sorted(p.name for p in directory.glob("*.patch"))
    require(names, "Refusing to refresh with an empty patch series")
    patches = [
        {"file": n, "sha256": sha(directory / n), "fix_ids": _fix_ids_of((directory / n).read_text())}
        for n in names
    ]
    (directory / SERIES).write_text("".join(n + "\n" for n in names))
    added = _out(root, "diff", "--name-only", "--diff-filter=A", "--no-renames", base, "HEAD").splitlines()
    manifest = {
        **old,
        "patches": patches,
        "series_sha256": series_identity(patches),
        "applied_tree": _out(root, "rev-parse", "HEAD^{tree}"),
        "new_files": sorted(added),
        "fixes_sha256": sha(directory / FIXES),
        "git_identity": GIT_IDENTITY,
    }
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return load_bundle(directory)["manifest"]


def refresh(source, bundle_dir):
    """Regenerate from a clean authoring checkout and the already updated fixes table."""
    directory = Path(bundle_dir).resolve()
    old = _read_series(directory)
    owned = [p["file"] for p in old["patches"]]
    root = Path(source).resolve()
    base = old["upstream"]["base_commit"]
    require(
        _git(root, "merge-base", "--is-ancestor", base, "HEAD", check=False).returncode == 0, "Not on base"
    )
    require(_out(root, "status", "--porcelain") == "", "Authoring checkout has local changes")
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp)
        shutil.copyfile(directory / FIXES, staged / FIXES)
        if "notice_sha256" in old:
            shutil.copyfile(directory / NOTICE, staged / NOTICE)
        manifest = _stage_series(root, staged, old)
        names = [p["file"] for p in manifest["patches"]]
        # Refuse concurrent edits, then publish just the generated files, manifest last.
        require(_read_series(directory) == old, "Manifest changed during refresh")
        require(sha(directory / FIXES) == manifest["fixes_sha256"], "Fix table changed during refresh")
        backup = staged / "previous"
        backup.mkdir()
        for name in [*owned, SERIES, MANIFEST]:
            shutil.copy2(directory / name, backup / name)
        installed = []
        try:
            for name in set(owned) - set(names):
                (directory / name).unlink()
            for name in [*names, SERIES, MANIFEST]:
                (staged / name).replace(directory / name)
                installed.append(name)
        except OSError:
            for name in installed:
                if not (backup / name).exists():
                    (directory / name).unlink(missing_ok=True)
            for path in backup.iterdir():
                path.replace(directory / path.name)
            raise
    return {
        "ok": True,
        "bundle": str(directory.resolve()),
        **{k: manifest[k] for k in ("applied_tree", "series_sha256")},
    }


def add_parsers(sub):
    q = sub.add_parser("patch-export", help="Copy the RoboTwin patch set to a new directory")
    q.add_argument("--output", required=True)
    q = sub.add_parser("patch-apply", help="Apply the patch set to a clean checkout at the base commit")
    q.add_argument("--source", required=True)
    q.add_argument("--branch", default=DEFAULT_BRANCH)
    q = sub.add_parser("patch-verify", help="Check the checkout equals upstream with every fix off")
    q.add_argument("--source", required=True)
    q = sub.add_parser("patch-fidelity", help="Check each backport against its upstream commit")
    q.add_argument("--source", required=True)
    q = sub.add_parser("patch-identity", help="Print base, tree, series and profile identity")
    q.add_argument("--source", required=True)
    q.add_argument("--profile")
    q = sub.add_parser("patch-refresh", help="Maintainer: regenerate patches and manifest from commits")
    q.add_argument("--source", required=True)
    q.add_argument("--bundle", required=True)
    for name in ("patch-apply", "patch-verify", "patch-fidelity", "patch-identity"):
        sub.choices[name].add_argument("--patches", help="Exported patch directory (default: bundled)")


def run(a):
    if a.command == "patch-export":
        return export(a.output)
    if a.command == "patch-apply":
        return apply(a.source, a.patches, a.branch)
    if a.command == "patch-verify":
        return verify(a.source, a.patches)
    if a.command == "patch-fidelity":
        return fidelity(a.source, a.patches)
    if a.command == "patch-identity":
        return patch_identity(a.source, a.profile, a.patches)
    require(a.command == "patch-refresh", f"Unknown patch command {a.command}")
    return refresh(a.source, a.bundle)
