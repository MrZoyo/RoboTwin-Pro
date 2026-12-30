"""Small, strict identity and append-only output helpers."""

import hashlib
import json
import os
import subprocess
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(Path(path).read_text(), parse_constant=reject)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode().strip()


def inventory(root):
    root = Path(root).resolve()
    require(root.is_dir(), f"Missing asset directory: {root}")
    files = []
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"Symlink in frozen asset: {path}")
        if path.is_file():
            files.append(
                {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}
            )
    require(files, f"Empty asset: {root}")
    return files


def verify_inventory(root, files, *, exact=True):
    root = Path(root).resolve()
    names = set()
    for row in files:
        p = Path(row["path"])
        require(
            not p.is_absolute() and ".." not in p.parts and p.as_posix() not in names,
            "Unsafe or duplicate inventory member",
        )
        names.add(p.as_posix())
        path = root / p
        require(path.resolve().is_relative_to(root) and not path.is_symlink(), "Asset escaped root")
        require(
            path.is_file() and path.stat().st_size == row["bytes"] and sha(path) == row["sha256"],
            f"Asset identity mismatch: {path}",
        )
    if exact:
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        require(actual == names, "Asset inventory membership changed")


def source_identity(root):
    root = Path(root).resolve()
    # Scope is Git files, not environments, weights or arbitrary untracked data.
    names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
    files = []
    for name in sorted(set(names) - {""}):
        path = root / name
        if path.is_file():
            files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha(path)})
    return {
        "commit": git(root, "rev-parse", "HEAD"),
        "diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--binary"])
        ).hexdigest(),
        "status": git(root, "status", "--porcelain"),
        "files": files,
    }
