"""collect.py: scripted-expert demonstrations with the official RoboTwin collection code + RGB-D-ID sidecar.

Standalone script (standard library at import time; numpy, h5py, cv2/PIL, sapien and the RoboTwin modules are
imported lazily inside the functions that run in the simulator). It does not import the robotwin_pro
package and does not modify RoboTwin sources. Pinned upstream: RoboTwin-Platform/RoboTwin
ea8b21121ebb3cd201ff5b3fe361944ac94eda3f. Derived from the 2026-11-24 sftgen.py driver (claims, two phases per
seed, replay failures moved aside, one shared carry for several workers, summarize).

A worker imports scripts/collect_data.py as a module, replaces only its module-level `run` (the seed loop) and
calls the official `main(task_name, task_config)`, so the task object, task config, embodiment files and every
argument the task sees are built by the official code. Per seed: phase 1 (setup_demo + play_once with
need_plan=True, plan_success and check_success, planned_joints_legal, save_traj_data), then phase 2
(setup_demo with need_plan=False + the saved joint paths, play_once with save_data=True,
build_episode_instructions, close_env, merge_pkl_to_hdf5_video, remove_data_cache, check_success).
now_ep_num = the seed, so files are episode_<seed:07d>. A phase-2 exception or a failed final check_success
marks the seed replay_error / replay_fail and its files are moved to stale/ (nothing is deleted). Seeds are
claimed with O_EXCL files.
Worker health rule: an exception other than UnStableError raised by setup_demo (either phase) is status
setup_error. Two consecutive setup_error seeds in one worker mean the process is broken (e.g. a failed GPU
kernel build leaves the robot without its planner): COLLECT_FATAL worker unhealthy, both seeds are released
(record and claim moved to stale/<job>-w<W>-unhealthy/, marker released/<seed>; a seed released once before
keeps its record) and the worker exits with code 3.

Sidecar (identity "sidecar": true, the default): the task instance's `_take_picture` is wrapped. After the
official call returned and FRAME_IDX advanced (a frame was saved), the hook reads, for every camera the
official get_obs rendered in that call, the Color, Position and Segmentation pictures of that same render
(get_obs -> _update_render -> cameras.update_picture -> take_picture on the wrist and static cameras,
_base_task.py:438-440, camera.py:273-280; the observer camera only when data_type.third_view, which renders
it in get_observer_rgb, camera.py:366-367). The hook never renders, steps physics or draws random numbers:
it calls only Camera.get_picture (GPU->CPU download of the existing textures), getters of the robot and
actors, and reads env.now_obs (the deepcopy get_obs keeps, _base_task.py:500). Each frame it checks that
the RGB rebuilt from the Color picture equals the RGB the official code stored in that frame.
Observation-only wrappers (same arguments, same return value, no RNG): the actor factories in the task
module's namespace (for slot -> modelname/model_id), rand_create_cluttered_actor in the _base_task module
(distractors), and a counter around Scene.step (simulation step of each saved frame). The official HDF5,
video, instruction and seed files are therefore byte-identical with the sidecar on or off.

Conventions of the sidecar (format SIDECAR_FORMAT):
  depth  cameras/<cam>/depth_mm_u16 [T,H,W] uint16 millimetres = rint(-Position.z * 1000); 0 = invalid: no
         geometry (alpha of the Color picture == 0, the rule of the official get_depth, camera.py:426-445),
         NaN/Inf, or a rounded value outside 1..65535.
  ids    cameras/<cam>/actor_id_u16 [T,H,W] uint16 = Segmentation channel 1 (actor level = entity
         per_scene_id; channel 0 is the mesh level, camera.py:385-387), checked < 65536 before the cast;
         0 = no entity. --mesh-ids also stores channel 0 as mesh_id_u16.
  names  cameras are named as in the official HDF5 vision/<name> (pkl2hdf5.py CAMERA_MAP: cam_head,
         cam_left_wrist, cam_right_wrist, cam_third_view); the observer camera, which the official HDF5 never
         stores, is "observer".
  frames sidecar frame k = pkl frame k (T frames); the official HDF5 keeps frames 0..T-2 as state and 1..T-1
         as action (pkl2hdf5.py:115-116) and vision frames 0..T-2.

Subcommands
  prepare   --carry DIR --identity JSON --job STAMP   create or check identity.json, move stale claims aside
  worker    --carry DIR --rt RT --task T --task-config C --worker W --job STAMP [--preview N]
  summarize --carry DIR [--final]                     manifest.json, scene_info.json, seed.txt; COLLECT_TOTAL
Carry: identity.json, claims/<seed>, seeds/<seed>.json, events/<job>-w<W>.txt, preview/, stale/<tag>/...,
released/<seed>, jobs/<job>.json (written by the job wrapper), manifest.json,
raw/<task>/<embodiment>/{data,video,instruction,_traj_data,.cache,sidecar} (the official layout under
save_path, plus sidecar/episode_<seed:07d>.h5).

Dropped from sftgen.py: the stamp_seal / stack_blocks_three TASK_METRICS, the per-frame check_success probe
and the priv/*.npz file (the sidecar carries task-object poses and joints per frame instead).

Fixed shards (identity "shard_size": K, "shard_base": B; B defaults to "base" in range mode, 0 in list mode;
both are identity: `prepare` refuses other values). Use this mode for anything that must be reproducible:
the scripted expert's result for a seed depends on the seeds run before it in the same process, and the
dynamic claims above make the process partition differ between runs. Shard i holds the seeds of the carry in
[B + i*K, B + (i+1)*K) (range mode: those >= base; list mode: the listed ones). A `worker` claims ONE shard
(shards/claims/<i>, O_EXCL) before it builds the environment, runs its seeds in ascending order, writes the
commit marker shards/done/<i>.json and exits (code 0); code 4 when there is nothing left to claim. The job
script starts a fresh process for the next shard. A shard counts only once committed: `prepare` (each job)
and `release --job J --worker W --rc N` (after a slot's process died) move the records and files of every
uncommitted shard to stale/<job>-shard<i>-a<attempt>-<reason>/; the worker does the same itself when the
health rule or a first-sidecar self-check stops it. Range mode "until target kept": shards are claimed in
index order from the shard holding base (a free worker waits while the shards in flight could still reach
the target); the dataset is the first `target` kept seeds in ascending seed order over the contiguous
committed prefix of shards. Every other kept episode of a committed shard (later seeds of the deciding shard,
shards after it) is surplus: `summarize` sets its status to 'surplus' (surplus.was = 'kept'), moves its files
to stale/surplus-<utc>/seed<seed>/ and keeps it out of seed.txt, scene_info.json and the manifest's kept
list; a later larger target moves them back. The dataset therefore depends on the identity and the target
only, not on the number of workers or on preemption. Records gain shard_index, shard_pos, shard_size,
shard_base, shard_attempt.
"""

import argparse
import functools
import hashlib
import inspect
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter

VERSION = "collect-2 2026-12-09"
SIDECAR_FORMAT = "mp-robotwin-rgbd-id-sidecar-1"
DEFAULT_EMBODIMENT_DIR = "aloha_agilex"
STATUSES = (
    "kept",
    "expert_fail",
    "illegal_joints",
    "unstable",
    "error",
    "replay_fail",
    "replay_error",
    "sidecar_error",
    "setup_error",
    "surplus",
)
# fixed shards: rollback reasons that count against a shard (process trouble); sigterm, sigint, timeout and
# prepare (an earlier job stopped) do not. A shard rolled back MAX_SHARD_FAILURES times for these is not
# claimed again (summarize reports it as blocked).
COUNTED_ROLLBACKS = ("unhealthy", "fatal", "crash")
MAX_SHARD_FAILURES = 3
EXIT_NO_SHARD = 4
KEPT_LIKE = ("kept", "surplus")
SHARD = {"index": None}  # the shard this worker process runs (for the SIGTERM line)
# envs/utils/pkl2hdf5.py:19-24 @ea8b2112; the worker prefers the live module's CAMERA_MAP.
OFFICIAL_CAMERA_MAP = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
    "front_camera": "cam_third_view",
}
OBSERVER_NAME = "observer"
PREVIEW_CELL = (160, 120)  # width, height of one preview tile
FACTORY_NAMES = (
    "create_actor",
    "create_obj",
    "create_glb",
    "create_urdf_obj",
    "create_sapien_urdf_obj",
    "rand_create_actor",
    "rand_create_obj",
    "rand_create_glb",
    "rand_create_urdf_obj",
    "rand_create_sapien_urdf_obj",
    "create_box",
    "create_sphere",
    "create_cylinder",
    "create_visual_box",
)
CLUTTER_FACTORY = "rand_create_cluttered_actor"
# task attributes never scanned for task objects (scene, robot, cameras, clutter, bookkeeping)
EXCLUDED_ATTRS = {
    "cameras",
    "robot",
    "scene",
    "engine",
    "renderer",
    "viewer",
    "table",
    "wall",
    "ground",
    "now_obs",
    "info",
    "left_joint_path",
    "right_joint_path",
    "size_dict",
    "prohibited_area",
    "data_type",
    "folder_path",
    "direction_light_lst",
    "point_light_lst",
    "cluttered_item_info",
    "obj_names",
}
SCENE_NAMES = ("table", "wall", "ground")


class SelfCheckError(Exception):
    """A sidecar self-check failed; the message is the COLLECT_SELFCHECK detail."""


class IdOverflow(SelfCheckError):
    pass


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(line):
    print("\n" + line, flush=True)


def selfcheck(name, ok, detail="", seed=None, level=None):
    lvl = level or ("ok" if ok else "FAIL")
    say(f"COLLECT_SELFCHECK check={name} result={lvl} seed={seed} {detail}"[:1500])
    return ok


def jsonable(x):
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    if isinstance(x, (set, frozenset)):
        return sorted(x, key=str)
    if isinstance(x, tuple):
        return list(x)
    return str(x)


def dumps(obj, **kw):
    return json.dumps(obj, default=jsonable, sort_keys=True, **kw)


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(dumps(obj, indent=1))
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def median(values):
    v = sorted(values)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def side_of_x(x):
    """Task-object side as the tasks decide it (x > 0 right arm, x < 0 left arm)."""
    if x is None:
        return None
    return "right" if x > 0 else ("left" if x < 0 else "center")


# ------------------------------------------------------------------------------ pure array helpers
def alpha8(color):
    """Alpha of a Color picture exactly as the official get_rgba quantises it (camera.py:335-336)."""
    import numpy as np

    return (np.asarray(color)[..., 3] * 255).clip(0, 255).astype(np.uint8)


def rgb8(color):
    """RGB of a Color picture exactly as the official get_rgba + get_rgb produce it (camera.py:328, 336)."""
    import numpy as np

    return (np.asarray(color) * 255).clip(0, 255).astype("uint8")[:, :, :3]


def depth_mm_u16(position, alpha=None):
    """(uint16 depth in mm, bool valid mask) from a Position picture [H,W,>=3]; invalid pixels are 0.

    depth = rint(-z * 1000) (z of the OpenGL camera frame, so -z is the distance along the optical axis, the
    official get_depth formula camera.py:416-417). Invalid: alpha == 0 (no geometry; alpha as uint8 from
    alpha8()), non-finite, or a rounded value outside 1..65535. The input is not modified.
    """
    import numpy as np

    pos = np.asarray(position)
    if pos.ndim != 3 or pos.shape[2] < 3:
        raise SelfCheckError(f"Position picture shape {pos.shape} is not [H,W,>=3]")
    with np.errstate(invalid="ignore", over="ignore"):
        mm = np.rint(-pos[..., 2].astype(np.float64) * 1000.0)
        valid = np.isfinite(mm) & (mm >= 1) & (mm <= 65535)
    if alpha is not None:
        a = np.asarray(alpha)
        if a.shape != valid.shape:
            raise SelfCheckError(f"alpha shape {a.shape} differs from depth shape {valid.shape}")
        valid &= a > 0
    out = np.zeros(mm.shape, dtype=np.uint16)
    out[valid] = mm[valid].astype(np.uint16)
    return out, valid


def ids_u16(seg, channel):
    """(uint16 id image, max id) from a Segmentation picture [H,W,>channel]; raises if an id is >= 65536."""
    import numpy as np

    a = np.asarray(seg)
    if a.ndim != 3 or a.shape[2] <= channel:
        raise SelfCheckError(f"Segmentation picture shape {a.shape} has no channel {channel}")
    ch = a[..., channel]
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(ch)) or not np.all(ch == np.floor(ch)):
            raise SelfCheckError(f"Segmentation dtype {a.dtype} holds non-integer values")
    elif a.dtype.kind not in "iu":
        raise SelfCheckError(f"Segmentation dtype {a.dtype} is not numeric")
    if ch.size == 0:
        return ch.astype(np.uint16), 0
    lo, hi = int(ch.min()), int(ch.max())
    if lo < 0 or hi >= 65536:
        raise IdOverflow(f"channel {channel} ids span {lo}..{hi}, not inside 0..65535")
    return ch.astype(np.uint16), hi


def step_stats(steps, save_freq):
    """Statistics of the simulation-step gaps between consecutive saved frames, and the self-check verdict."""
    diffs = [int(b) - int(a) for a, b in zip(steps, steps[1:])]
    pos = [d for d in diffs if d > 0]
    mode_pos = Counter(pos).most_common(1)[0][0] if pos else None
    out = dict(
        frames=len(steps),
        first=steps[0] if steps else None,
        last=steps[-1] if steps else None,
        diff_min=min(diffs) if diffs else None,
        diff_median=median(diffs),
        diff_max=max(diffs) if diffs else None,
        n_zero=sum(1 for d in diffs if d == 0),
        n_negative=sum(1 for d in diffs if d < 0),
        n_lt_save_freq=sum(1 for d in diffs if save_freq and d < save_freq),
        n_eq_save_freq=sum(1 for d in diffs if d == save_freq),
        mode_positive=mode_pos,
    )
    problems = []
    if any(s is None or int(s) < 0 for s in steps):
        problems.append("missing step stamps")
    if out["n_negative"]:
        problems.append(f"{out['n_negative']} decreasing gaps")
    if len(steps) > 1 and not problems and int(steps[-1]) <= int(steps[0]):
        problems.append("the counter did not advance")
    if save_freq and pos and mode_pos != save_freq:
        problems.append(f"most common positive gap {mode_pos} != save_freq {save_freq}")
    out["ok"] = not problems
    out["problems"] = problems
    return out


def frac_stats(values):
    return dict(min=min(values) if values else None, median=median(values))


def unknown_ids(seen, table):
    """Non-zero ids seen in any ID image that the id table does not list."""
    known = {int(r["id"]) for r in table}
    return sorted(int(i) for i in seen if int(i) != 0 and int(i) not in known)


def resize_nearest(img, width, height):
    import numpy as np

    a = np.asarray(img)
    rows = (np.arange(height) * a.shape[0]) // height
    cols = (np.arange(width) * a.shape[1]) // width
    return a[rows][:, cols]


def depth_gray(depth):
    """Depth (uint16 mm, 0 invalid) -> uint8 grey, near bright, invalid black; per-image min/max scaling."""
    import numpy as np

    d = np.asarray(depth).astype(np.float64)
    v = d > 0
    out = np.zeros(d.shape, dtype=np.uint8)
    if v.any():
        lo, hi = d[v].min(), d[v].max()
        span = hi - lo if hi > lo else 1.0
        out[v] = (255 - (d[v] - lo) / span * 225).clip(30, 255).astype(np.uint8)
    return out


def id_colors(ids):
    """uint16 ids -> deterministic pseudo colours [H,W,3]; id 0 black."""
    import numpy as np

    i = np.asarray(ids).astype(np.uint32)
    h = (i * np.uint32(2654435761)) & np.uint32(0xFFFFFFFF)
    rgb = np.stack([(h >> 8) & 255, (h >> 16) & 255, (h >> 24) & 255], axis=-1).astype(np.uint8)
    rgb |= np.uint8(64)
    rgb[i == 0] = 0
    return rgb


def preview_image(rows):
    """rows: list of (rgb [H,W,3] uint8, depth uint16, ids uint16) -> one RGB mosaic, a row per frame."""
    import numpy as np

    w, h = PREVIEW_CELL
    out = []
    for rgb, depth, ids in rows:
        g = depth_gray(resize_nearest(depth, w, h))
        out.append(
            np.concatenate(
                [
                    resize_nearest(rgb, w, h)[..., :3].astype(np.uint8),
                    np.repeat(g[..., None], 3, axis=2),
                    id_colors(resize_nearest(ids, w, h)),
                ],
                axis=1,
            )
        )
    return np.concatenate(out, axis=0)


def encode_jpeg(rgb, quality=60):
    """JPEG bytes of an RGB image with cv2 (BGR order) or PIL, whichever imports."""
    import numpy as np

    try:
        import cv2

        ok, buf = cv2.imencode(
            ".jpg", np.ascontiguousarray(rgb[..., ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if ok:
            return bytes(buf.tobytes()), "cv2"
    except ImportError:
        pass
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(b, format="JPEG", quality=quality)
    return b.getvalue(), "PIL"


# ------------------------------------------------------------------------------- carry bookkeeping
class Carry:
    def __init__(self, root, embodiment_dir=None):
        self.root = root
        for d in ("claims", "seeds", "events", "stale", "jobs", "preview", "released"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        if embodiment_dir is None:
            try:
                embodiment_dir = self.identity().get("embodiment_dir")
            except (OSError, ValueError):
                embodiment_dir = None
        self.emb = embodiment_dir or DEFAULT_EMBODIMENT_DIR

    def p(self, *a):
        return os.path.join(self.root, *a)

    def identity(self):
        with open(self.p("identity.json")) as f:
            return json.load(f)

    def claimed(self):
        return {int(x) for x in os.listdir(self.p("claims")) if x.isdigit()}

    def records(self):
        out = {}
        for x in os.listdir(self.p("seeds")):
            if x.endswith(".json") and x[:-5].isdigit():
                with open(self.p("seeds", x)) as f:
                    out[int(x[:-5])] = json.load(f)
        return out

    def claim(self, seed, job, worker):
        try:
            fd = os.open(self.p("claims", str(seed)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(
                json.dumps(
                    {
                        "job": job,
                        "worker": worker,
                        "utc": now(),
                        "host": socket.gethostname(),
                        "pid": os.getpid(),
                    }
                )
            )
        return True

    def raw(self, task):
        return self.p("raw", task, self.emb)

    def sidecar(self, task, seed):
        return os.path.join(self.raw(task), "sidecar", f"episode_{seed:07d}.h5")

    def sidecar_tmp(self, task, seed):
        return os.path.join(self.raw(task), "sidecar", f".episode_{seed:07d}.h5.tmp.{os.getpid()}")

    def seed_files(self, task, seed):
        """Every path an attempt on this seed may have written (official names under save_path, plus ours)."""
        r = self.raw(task)
        out = [
            os.path.join(r, "data", f"episode_{seed:07d}.hdf5"),
            os.path.join(r, "video", f"episode_{seed:07d}.mp4"),
            os.path.join(r, "instruction", f"episode_{seed:07d}.json"),
            os.path.join(r, "_traj_data", f"episode{seed}.pkl"),
            os.path.join(r, ".cache", f"episode{seed}"),
            self.sidecar(task, seed),
            self.p("preview", f"episode_{seed:07d}.jpg"),
        ]
        sdir = os.path.join(r, "sidecar")
        if os.path.isdir(sdir):
            pre = f".episode_{seed:07d}.h5.tmp."
            out += [os.path.join(sdir, x) for x in sorted(os.listdir(sdir)) if x.startswith(pre)]
        return out

    def move_aside(self, task, seed, tag):
        """Move this seed's files (if any) to stale/<tag>/seed<seed>/; nothing is deleted."""
        dst = self.p("stale", tag, f"seed{seed}")
        moved = []
        for src in self.seed_files(task, seed):
            if os.path.lexists(src):
                os.makedirs(dst, exist_ok=True)
                os.replace(src, os.path.join(dst, os.path.basename(src.rstrip("/"))))
                moved.append(os.path.basename(src))
        return moved

    def release(self, seed, tag, info):
        """Give a seed back after an unhealthy worker recorded it: record and claim go to stale/<tag>/ and
        released/<seed> marks it. A seed released once before keeps its record ('kept'): failing setup in two
        processes is a property of the seed, and releasing it again could loop."""
        try:
            fd = os.open(self.p("released", str(seed)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return "kept"
        with os.fdopen(fd, "w") as f:
            f.write(dumps(dict(info, utc=now(), host=socket.gethostname(), pid=os.getpid())))
        dst = self.p("stale", tag)
        os.makedirs(dst, exist_ok=True)
        for src, name in (
            (self.p("seeds", f"{seed}.json"), f"seed{seed}.json"),
            (self.p("claims", str(seed)), f"claim-{seed}"),
        ):
            if os.path.lexists(src):
                os.replace(src, os.path.join(dst, name))
        return "released"

    # ---- fixed shards (identity shard_size): shards/claims/<i>, shards/done/<i>.json,
    # shards/rollbacks/<i>.jsonl
    def sp(self, *a):
        return self.p("shards", *a)

    def _shard_dirs(self):
        for d in ("claims", "done", "rollbacks"):
            os.makedirs(self.sp(d), exist_ok=True)

    def _shard_files(self, sub, suffix):
        d = self.sp(sub)
        if not os.path.isdir(d):
            return {}
        out = {}
        for x in os.listdir(d):
            stem = x[: -len(suffix)] if suffix else x
            if (not suffix or x.endswith(suffix)) and stem.isdigit():
                try:
                    with open(os.path.join(d, x)) as f:
                        out[int(stem)] = json.load(f)
                except (OSError, ValueError):
                    out[int(stem)] = {}
        return out

    def shard_commits(self):
        return self._shard_files("done", ".json")

    def shard_claims(self):
        return self._shard_files("claims", "")

    def claim_shard(self, i, info):
        self._shard_dirs()
        try:
            fd = os.open(self.sp("claims", str(i)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(dumps(info))
        return True

    def commit_shard(self, i, marker):
        self._shard_dirs()
        write_json(self.sp("done", f"{i}.json"), marker)

    def shard_rollbacks(self, i):
        path = self.sp("rollbacks", f"{i}.jsonl")
        out = []
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        continue
        return out

    def shard_failures(self, i):
        return sum(1 for r in self.shard_rollbacks(i) if r.get("reason") in COUNTED_ROLLBACKS)

    def rollback_shard(self, i, seeds, task, reason, job, info=None):
        """Move everything an uncommitted shard wrote (records, official files, sidecars, previews) and its
        claim to stale/<job>-shard<i>-a<attempt>-<reason>/; append a line to shards/rollbacks/<i>.jsonl.
        A committed shard is never touched (returns None)."""
        if os.path.exists(self.sp("done", f"{i}.json")):
            return None
        claim = self.shard_claims().get(i)
        attempt = (claim or {}).get("attempt") or len(self.shard_rollbacks(i)) + 1
        tag = f"{job}-shard{i}-a{attempt}-{reason}"
        dst = self.p("stale", tag)
        records = []
        for s in seeds:
            self.move_aside(task, s, tag)
            src = self.p("seeds", f"{s}.json")
            if os.path.lexists(src):
                os.makedirs(dst, exist_ok=True)
                os.replace(src, os.path.join(dst, f"seed{s}.json"))
                records.append(s)
        if os.path.lexists(self.sp("claims", str(i))):
            os.makedirs(dst, exist_ok=True)
            os.replace(self.sp("claims", str(i)), os.path.join(dst, f"shard-claim-{i}"))
        entry = dict(
            info or {},
            shard=i,
            reason=reason,
            job=job,
            attempt=attempt,
            claim=claim,
            records_moved=records,
            stale=os.path.relpath(dst, self.root),
            utc=now(),
            host=socket.gethostname(),
            pid=os.getpid(),
        )
        self._shard_dirs()
        with open(self.sp("rollbacks", f"{i}.jsonl"), "a") as f:
            f.write(dumps(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry


def shard_seeds(ident, i):
    """Seeds of shard i in ascending order (the order the shard's process runs them)."""
    k, b = ident["shard_size"], ident["shard_base"]
    lo, hi = b + i * k, b + (i + 1) * k
    if ident["mode"] == "list":
        return sorted({s for s in ident["seeds"] if lo <= s < hi})
    return [s for s in range(lo, hi) if s >= ident["base"]]


def shard_indices(ident):
    """Shards of the carry in claim order. Range mode: from the shard holding base to the one holding
    base + max_tries - 1; whole shards, so up to K - 1 seeds more than max_tries may be tried."""
    k, b = ident["shard_size"], ident["shard_base"]
    if ident["mode"] == "list":
        return sorted({(s - b) // k for s in ident["seeds"]})
    first = (ident["base"] - b) // k
    last = (ident["base"] + max(1, int(ident["max_tries"])) - 1 - b) // k
    return list(range(first, last + 1))


def next_shard(ident, commits, claims, failures, speculate=0):
    """('claim', i), ('wait', why) or ('none', why) for a worker of a fixed-shard carry.

    commits {i: marker} (marker['kept'] = kept seeds at commit), claims {i: claim}, failures {i: counted
    rollbacks}. Range mode: the target is decided once the contiguous committed prefix holds `target` kept
    seeds (none). Otherwise the lowest shard that is neither committed nor claimed is claimed, unless the
    shards before it could already hold `target` kept seeds counting every seed in flight as kept: then the
    worker waits while shards are in flight, or claims it anyway if fewer than `speculate` shards are already
    in flight beyond that point (speculation costs GPU time, never changes the dataset). A shard with
    MAX_SHARD_FAILURES counted rollbacks is not claimed, and nothing after it is."""
    inflight = {i for i in claims if i not in commits}
    idx = shard_indices(ident)
    if ident["mode"] == "list":
        for i in idx:
            if i in commits or i in inflight:
                continue
            if failures.get(i, 0) >= MAX_SHARD_FAILURES:
                return ("wait", "inflight") if inflight else ("none", f"blocked:{i}")
            return "claim", i
        return ("wait", "inflight") if inflight else ("none", "all_committed")
    n = ident["target"]
    prefix_kept = 0
    for i in idx:
        if i not in commits:
            break
        prefix_kept += len(commits[i].get("kept") or [])
    if prefix_kept >= n:
        return "none", "target_reached"
    upper, spec = 0, 0  # upper: kept in committed shards + every seed in flight, over the shards before i
    for i in idx:
        if i in commits:
            upper += len(commits[i].get("kept") or [])
        elif i in inflight:
            spec += int(upper >= n)
            upper += len(shard_seeds(ident, i))
        else:
            if failures.get(i, 0) >= MAX_SHARD_FAILURES:
                return ("wait", "inflight") if inflight else ("none", f"blocked:{i}")
            if upper >= n and spec >= speculate:
                return "wait", "inflight_may_reach_target"  # upper >= n needs a shard in flight here
            return "claim", i
    return ("wait", "inflight") if inflight else ("none", "max_tries")


def shard_view(ident, commits, statuses):
    """Which kept episodes form the dataset. statuses {seed: status} of the committed shards' records.

    Range mode: walk the shards from the one holding base while they are committed (the contiguous prefix);
    in ascending seed order the first `target` kept (or surplus) seeds are the dataset, the shard of the
    target-th is the deciding shard, every later kept seed of the prefix and every kept seed of a committed
    shard after a gap is surplus once the target is decided and 'pending' before. List mode: every kept
    seed of a committed shard is in the dataset."""

    def kept(i):
        return [s for s in shard_seeds(ident, i) if statuses.get(s) in KEPT_LIKE]

    view = dict(dataset=[], surplus=[], pending=[], decided=False, deciding_shard=None, prefix=[])
    if ident["mode"] == "list":
        for i in sorted(commits):
            view["dataset"] += kept(i)
        view["decided"] = set(shard_indices(ident)) <= set(commits)
        view["prefix"] = sorted(commits)
        return view
    n = ident["target"]
    first = shard_indices(ident)[0]
    i = first
    while i in commits:
        view["prefix"].append(i)
        for s in kept(i):
            if len(view["dataset"]) < n:
                view["dataset"].append(s)
                if len(view["dataset"]) == n:
                    view["decided"], view["deciding_shard"] = True, i
            else:
                view["surplus"].append(s)
        i += 1
    for j in sorted(commits):
        if j >= first and j not in view["prefix"]:
            view["surplus" if view["decided"] else "pending"] += kept(j)
    return view


def next_seed(carry, ident, opts):
    """A newly claimed seed, 'wait' (target may be reached by seeds in flight), or None (nothing left)."""
    recs = carry.records()
    claimed = carry.claimed()
    kept = sum(1 for r in recs.values() if r["status"] == "kept")
    inflight = len(claimed - set(recs))
    if ident["mode"] == "list":
        for s in ident["seeds"]:
            if s not in claimed and carry.claim(s, opts["job"], opts["worker"]):
                return s
        return None
    if kept >= ident["target"]:
        return None
    if kept + inflight >= ident["target"]:
        return "wait" if inflight else None
    if len(claimed) >= ident["max_tries"]:
        return "wait" if inflight else None
    s = ident["base"]  # the lowest unclaimed seed, so a seed set aside by `prepare` is redone
    for _ in range(100000):
        if s not in claimed and carry.claim(s, opts["job"], opts["worker"]):
            return s
        claimed.add(s)
        s += 1
    return "wait"


# -------------------------------------------------------------------------- observation-only hooks
STEP = {"n": 0}


def _counted(fn):
    @functools.wraps(fn)
    def step(*a, **k):
        STEP["n"] += 1
        return fn(*a, **k)

    step._mp_collect_counter = True
    return step


def install_step_counter(scene):
    """Count Scene.step() calls. First choice: the scene's class (RoboTwin always calls self.scene.step(),
    _base_task.py:175,189,415,944,1537,1727); fallback: the instance. Returns 'class', 'instance' or None."""
    cls = type(scene)
    shadowed = "step" in (getattr(scene, "__dict__", None) or {})
    if not shadowed and getattr(getattr(cls, "step", None), "_mp_collect_counter", False):
        return "class"
    try:
        if not shadowed:
            setattr(cls, "step", _counted(cls.step))
            if getattr(type(scene).step, "_mp_collect_counter", False):
                return "class"
    except (AttributeError, TypeError):
        pass
    try:
        if getattr(scene.step, "_mp_collect_counter", False):
            return "instance"
        scene.step = _counted(scene.step)
        if getattr(scene.step, "_mp_collect_counter", False):
            return "instance"
    except (AttributeError, TypeError):
        pass
    return None


class FactoryLog:
    """Which (modelname, model_id) each task object came from, recorded around the actor factories."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.objects = []  # (seq, fn, modelname, model_id, ids, object)
        self.clutter = []  # (modelname, model_id, ids)

    def by_id(self):
        out = {}
        for seq, fn, mn, mid, ids, _ in self.objects:
            for i in ids:
                out.setdefault(i, dict(seq=seq, fn=fn, modelname=mn, model_id=mid))
        return out

    def clutter_ids(self):
        return {i: dict(modelname=mn, model_id=mid) for mn, mid, ids in self.clutter for i in ids}


def _bound(sig, a, k):
    try:
        ba = sig.bind_partial(*a, **k)
        ba.apply_defaults()
        return dict(ba.arguments)
    except (TypeError, ValueError):
        return dict(k)


def wrap_factory(fn, name, log, clutter=False):
    if getattr(fn, "_mp_collect_factory", False):
        return fn
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    @functools.wraps(fn)
    def factory(*a, **k):
        out = fn(*a, **k)
        try:
            args = _bound(sig, a, k) if sig is not None else dict(k)
            mn = args.get("modelname")
            mid = args.get("model_id", args.get("modelid"))
            obj = out[1] if clutter and isinstance(out, tuple) and len(out) == 2 else out
            if obj is not None:
                ids = [i for i, _ in entities_of(obj)]
                if clutter:
                    log.clutter.append((mn, mid, ids))
                else:
                    log.objects.append((len(log.objects), name, mn, mid, ids, obj))
        except Exception:  # observation only: never reaches the task
            pass
        return out

    factory._mp_collect_factory = True
    return factory


def install_factory_hooks(env, log):
    """Wrap the factories bound in the task module and rand_create_cluttered_actor in _base_task."""
    done = []
    mod = sys.modules.get(type(env).__module__)
    for name in FACTORY_NAMES:
        if mod is not None and callable(getattr(mod, name, None)):
            setattr(mod, name, wrap_factory(getattr(mod, name), name, log))
            done.append(name)
    for klass in type(env).__mro__:
        if klass.__name__ == "Base_Task":
            bmod = sys.modules.get(klass.__module__)
            if bmod is not None and callable(getattr(bmod, CLUTTER_FACTORY, None)):
                setattr(
                    bmod,
                    CLUTTER_FACTORY,
                    wrap_factory(getattr(bmod, CLUTTER_FACTORY), CLUTTER_FACTORY, log, clutter=True),
                )
                done.append(CLUTTER_FACTORY)
    return done


# ------------------------------------------------------------------------ scene entities, id table
def _name(x):
    for attr in ("get_name",):
        f = getattr(x, attr, None)
        if callable(f):
            try:
                return str(f())
            except Exception:
                pass
    n = getattr(x, "name", None)
    return str(n) if n is not None else type(x).__name__


def _psid(x):
    try:
        v = getattr(x, "per_scene_id", None)
        return int(v) if v is not None else None
    except Exception:  # a binding property may raise anything; treat it as "not an entity"
        return None


def _links(art):
    f = getattr(art, "get_links", None)
    if callable(f):
        try:
            return list(f())
        except Exception:
            return []
    return list(getattr(art, "links", None) or [])


def _link_entity(link):
    e = getattr(link, "entity", None)
    if e is None and callable(getattr(link, "get_entity", None)):
        e = link.get_entity()
    return e if e is not None else link


def entities_of(obj):
    """[(per_scene_id, link name or None)] of an Actor / ArticulationActor, an Entity or an articulation."""
    if hasattr(obj, "actor") and hasattr(obj, "config"):
        obj = obj.actor
    i = _psid(obj)
    if i is not None:
        return [(i, None)]
    out = []
    for link in _links(obj):
        e = _link_entity(link)
        li = _psid(e)
        if li is not None:
            out.append((li, _name(link)))
    return out


def _is_object(v):
    if isinstance(v, (str, bytes, int, float, bool, type(None))):
        return False
    try:
        if hasattr(v, "actor") and hasattr(v, "config"):
            return True
        return _psid(v) is not None or (
            callable(getattr(v, "get_links", None)) and callable(getattr(v, "get_qpos", None))
        )
    except Exception:
        return False


def discover_task_objects(env):
    """[(slot, object)] of the task's attributes holding actors (lists/tuples/dicts one level deep too)."""
    out = []
    for k in sorted(vars(env)):
        if (
            k.startswith("_")
            or k in EXCLUDED_ATTRS
            or k.startswith("cluttered")
            or k.startswith("record_cluttered")
        ):
            continue
        v = vars(env)[k]
        if _is_object(v):
            out.append((k, v))
        elif isinstance(v, (list, tuple)) and len(v) <= 64:
            out += [(f"{k}[{i}]", x) for i, x in enumerate(v) if _is_object(x)]
        elif isinstance(v, dict) and len(v) <= 64:
            out += [(f"{k}[{kk!r}]", x) for kk, x in v.items() if _is_object(x)]
    return out


def pose7(obj):
    """[x,y,z,qw,qx,qy,qz] of an actor wrapper, entity or articulation root (getters only)."""
    if hasattr(obj, "actor") and hasattr(obj, "config"):
        obj = obj.actor
    for g in ("get_root_pose", "get_pose"):
        f = getattr(obj, g, None)
        if callable(f):
            try:
                p = f()
                return [float(x) for x in list(p.p)[:3]] + [float(x) for x in list(p.q)[:4]]
            except Exception:
                continue
    return None


def task_object_rows(env, log):
    """Scene snapshot of the task objects: slot, modelname, model_id, pose, side, ids, creation order."""
    by = log.by_id() if log is not None else {}
    rows = []
    for slot, obj in discover_task_objects(env):
        ids = [i for i, _ in entities_of(obj)]
        src = next((by[i] for i in ids if i in by), None)
        p = pose7(obj)
        rows.append(
            dict(
                slot=slot,
                modelname=src["modelname"] if src else _name(getattr(obj, "actor", obj)),
                model_id=src["model_id"] if src else None,
                model_source=src["fn"] if src else "entity_name",
                seq=src["seq"] if src else None,
                pose=[round(x, 5) for x in p] if p else None,
                side=side_of_x(p[0]) if p else None,
                ids=ids,
            )
        )
    return rows


def primary_object(rows):
    """The task object created first by a recorded factory (the main object of most tasks), else slot 0."""
    made = sorted((r for r in rows if r.get("seq") is not None), key=lambda r: r["seq"])
    return (made or rows or [None])[0]


def scene_entities(scene):
    for attr in ("entities", "get_entities"):
        v = getattr(scene, attr, None)
        try:
            v = v() if callable(v) else v
            if v is not None:
                return list(v), attr
        except Exception:
            continue
    out = []
    try:
        out += list(scene.get_all_actors())
        for art in scene.get_all_articulations():
            out += [_link_entity(link) for link in _links(art)]
    except Exception:
        pass
    return out, "get_all_actors+get_all_articulations"


def _parent(link):
    p = getattr(link, "parent", None)
    if p is None and callable(getattr(link, "get_parent", None)):
        try:
            p = link.get_parent()
        except Exception:
            p = None
    return p


def robot_link_rows(robot):
    """{per_scene_id: row} of every robot link; side from the official arm / gripper joint objects."""
    rows = {}
    if robot is None:
        return rows
    single = robot.left_entity is robot.right_entity
    sides = {}
    if single:
        for side in ("left", "right"):
            joints = list(getattr(robot, f"{side}_arm_joints", []) or [])
            joints += [g[0] for g in getattr(robot, f"{side}_gripper", []) or [] if g and g[0] is not None]
            for j in joints:
                child = getattr(j, "child_link", None)
                if child is not None:
                    sides[_psid(_link_entity(child))] = side
    for ent, default in ((robot.left_entity, "left"), (robot.right_entity, "right")):
        for link in _links(ent):
            e = _link_entity(link)
            i = _psid(e)
            if i is None or i in rows:
                continue
            side = None if single else default
            cur, hops = link, 0
            while single and cur is not None and hops < 64:
                side = sides.get(_psid(_link_entity(cur)))
                if side:
                    break
                cur, hops = _parent(cur), hops + 1
            kind = f"robot_{side}" if side else "robot"
            rows[i] = dict(id=i, name=_name(e), kind=kind, link=_name(link))
    return rows


def _role(entity):
    names = []
    for attr in ("components", "get_components"):
        v = getattr(entity, attr, None)
        try:
            names = [type(c).__name__ for c in (v() if callable(v) else v or [])]
            break
        except Exception:
            continue
    if any("Camera" in n for n in names):
        return "camera"
    if any("Light" in n for n in names):
        return "light"
    return None


def build_id_table(env, log):
    """One row per scene entity: id (per_scene_id), name, kind; slot/modelname/model_id for task objects."""
    rows = robot_link_rows(getattr(env, "robot", None))
    by = log.by_id() if log is not None else {}
    for slot, obj in discover_task_objects(env):
        for i, link in entities_of(obj):
            if i in rows and rows[i]["kind"] != "task_object":
                continue
            src = by.get(i)
            r = rows.setdefault(
                i,
                dict(
                    id=i,
                    name=_name(getattr(obj, "actor", obj)),
                    kind="task_object",
                    slots=[],
                    modelname=src["modelname"] if src else _name(getattr(obj, "actor", obj)),
                    model_id=src["model_id"] if src else None,
                    model_source=src["fn"] if src else "entity_name",
                ),
            )
            if link:
                r["link"] = link
            r["slots"].append(slot)
    clutter = log.clutter_ids() if log is not None else {}
    scene_ids = {}
    for attr in SCENE_NAMES:
        obj = getattr(env, attr, None)
        for i, _ in entities_of(obj) if obj is not None else []:
            scene_ids[i] = attr
    ents, how = scene_entities(env.scene)
    clutter_names = {
        str(c.get("object_type"))
        for c in getattr(env, "record_cluttered_objects", None) or []
        if isinstance(c, dict)
    }
    for e in ents:
        i = _psid(e)
        if i is None:
            continue
        name = _name(e)
        if i in rows:
            rows[i].setdefault("name", name)
            continue
        if i in clutter:
            rows[i] = dict(
                id=i,
                name=name,
                kind="distractor",
                modelname=clutter[i]["modelname"],
                model_id=clutter[i]["model_id"],
            )
        elif i in scene_ids or name in SCENE_NAMES:
            rows[i] = dict(id=i, name=name, kind="scene", role=scene_ids.get(i, name))
        elif _role(e):
            rows[i] = dict(id=i, name=name, kind="scene", role=_role(e))
        elif name in clutter_names:
            rows[i] = dict(
                id=i, name=name, kind="distractor", modelname=name, model_id=None, source="name_match"
            )
        else:
            rows[i] = dict(id=i, name=name, kind="unknown")
    for r in rows.values():
        if "slots" in r:
            r["slot"] = r["slots"][0]
    return sorted(rows.values(), key=lambda r: r["id"]), how


# ---------------------------------------------------------------------------------- sidecar writer
class SidecarWriter:
    """Streams image frames into a temporary HDF5 (gzip + shuffle, one chunk per frame); small arrays last."""

    def __init__(self, path_tmp, level=4):
        import h5py

        os.makedirs(os.path.dirname(path_tmp), exist_ok=True)
        self.tmp = path_tmp
        self.f = h5py.File(path_tmp, "w")
        self.level = level
        self.n = {}

    def append(self, key, arr):
        import numpy as np

        a = np.ascontiguousarray(arr)
        if key not in self.n:
            self.f.create_dataset(
                key,
                shape=(0,) + a.shape,
                maxshape=(None,) + a.shape,
                dtype=a.dtype,
                chunks=(1,) + a.shape,
                compression="gzip",
                compression_opts=self.level,
                shuffle=True,
            )
            self.n[key] = 0
        ds = self.f[key]
        if ds.shape[1:] != a.shape or ds.dtype != a.dtype:
            raise SelfCheckError(
                f"{key}: frame {self.n[key]} has {a.shape}/{a.dtype}, dataset {ds.shape[1:]}/{ds.dtype}"
            )
        ds.resize(self.n[key] + 1, axis=0)
        ds[self.n[key]] = a
        self.n[key] += 1

    def put(self, key, arr, compress=True):
        import numpy as np

        a = np.asarray(arr)
        kw = (
            dict(compression="gzip", compression_opts=self.level, shuffle=True) if compress and a.ndim else {}
        )
        self.f.create_dataset(key, data=a, **kw)

    def put_text(self, key, text):
        import h5py

        self.f.create_dataset(key, data=text, dtype=h5py.string_dtype("utf-8"))

    def attr(self, key, value):
        if isinstance(value, (dict, list, tuple)):
            value = dumps(value)
        if isinstance(value, str) and len(value) > 30000:
            self.put_text(f"meta/{key}", value)
            value = f"see dataset meta/{key}"
        self.f.attrs[key] = "null" if value is None else value

    def close(self, final_path=None):
        if self.f is not None:
            self.f.close()
            self.f = None
        if final_path:
            os.replace(self.tmp, final_path)


# ------------------------------------------------------------------------------ per-frame recorder
class Recorder:
    """Reads after each official _take_picture that saved a frame (phase 2): getters and texture downloads."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.active = False
        self.writer = None
        self.error = None
        self.id_table = None
        self.thumbs = None

    def attach(self, env):
        if getattr(env, "_mp_collect_hooked", False):
            return
        orig = env._take_picture  # bound official method
        rec = self

        def _take_picture_hook():
            before = getattr(env, "FRAME_IDX", None)
            out = orig()
            if (
                rec.active
                and getattr(env, "save_data", False)
                and before is not None
                and env.FRAME_IDX == before + 1
            ):
                rec.on_frame(env)
            return out

        env._take_picture = _take_picture_hook
        env._mp_collect_hooked = True

    # ---- episode lifecycle
    def begin(self, env, seed, tmp_path, want_preview):
        self.active = True
        self.seed = seed
        self.env = env
        self.tmp = tmp_path
        self.error = None
        self.writer = None
        self.cams = None
        self.frame_idx_at_begin = int(getattr(env, "FRAME_IDX", 0))
        self.timestep = _timestep(env)
        self.step0 = STEP["n"]
        self.steps, self.fidx = [], []
        self.joints = {}
        self.valid_frac = {}
        self.seen = {}
        self.rgb_mismatch = {}
        self.rgb_checked = {}
        self.id_max = {}
        self.thumbs = [] if want_preview else None
        self.preview_cam = None
        self.id_table = None
        self.table_how = None
        self.obj_slots = None
        self.obj_pose = []
        self.diag = {}
        self.texture_dtypes = {}

    def end(self):
        self.active = False

    def fail(self, msg):
        if self.error is None:
            self.error = msg[:600]
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass

    # ---- cameras
    def _resolve_cameras(self, env):
        cams = []
        live_map = self.ctx.get("camera_map") or OFFICIAL_CAMERA_MAP
        obs = getattr(env, "now_obs", None) or {}
        observed = list((obs.get("observation") or {}).keys())
        c = env.cameras
        objs = {}
        if getattr(c, "collect_wrist_camera", False):
            objs["left_camera"] = c.left_camera
            objs["right_camera"] = c.right_camera
        for cam, name in zip(c.static_camera_list, c.static_camera_name):
            objs[name] = cam
        for name in observed:  # the cameras get_obs rendered and recorded in this frame (camera.py:295-321)
            if name in objs:
                cams.append((name, live_map.get(name, name), objs[name], name in live_map))
        if (getattr(env, "data_type", None) or {}).get("third_view", False):
            cams.append(("observer_camera", OBSERVER_NAME, c.observer_camera, False))
        if not cams:
            raise SelfCheckError(f"no camera to record (now_obs observation keys {observed})")
        self.cams = cams
        names = [o for _, o, _, _ in cams]
        self.preview_cam = "cam_head" if "cam_head" in names else names[0]

    # ---- one saved frame
    def on_frame(self, env):
        if self.error is not None:
            return
        try:
            self._frame(env)
        except SelfCheckError as e:
            self.fail(f"{type(e).__name__}: {e}")
        except Exception as e:  # never reaches the collection
            self.fail(f"{type(e).__name__}: {str(e)[:300]} | {traceback.format_exc()[-600:]}")

    def _frame(self, env):
        import numpy as np

        k = len(self.steps)
        if self.cams is None:
            self._resolve_cameras(env)
            self.writer = SidecarWriter(self.tmp)
        obs = env.now_obs
        w = self.writer
        for src, out, cam, _ in self.cams:
            color = cam.get_picture("Color")
            position = cam.get_picture("Position")
            seg = cam.get_picture("Segmentation")
            if k == 0:
                self._first_frame_checks(out, color, position, seg)
            a8 = alpha8(color)
            depth, valid = depth_mm_u16(position, a8)
            ids, hi = ids_u16(seg, 1)
            self.id_max[out] = max(self.id_max.get(out, 0), hi)
            w.append(f"cameras/{out}/depth_mm_u16", depth)
            w.append(f"cameras/{out}/actor_id_u16", ids)
            if self.ctx["mesh_ids"]:
                w.append(f"cameras/{out}/mesh_id_u16", ids_u16(seg, 0)[0])
            self.valid_frac.setdefault(out, []).append(float(valid.mean()))
            self.seen.setdefault(out, set()).update(int(x) for x in np.unique(ids))
            if src == "observer_camera":
                official = obs.get("third_view_rgb")
                cfg = dict(
                    intrinsic_cv=cam.get_intrinsic_matrix(),
                    extrinsic_cv=cam.get_extrinsic_matrix(),
                    cam2world_gl=cam.get_model_matrix(),
                )
            else:
                o = obs["observation"][src]
                official = o.get("rgb")
                cfg = o
            if official is not None:  # same render: the official RGB of this frame equals the Color picture
                self.rgb_checked[out] = self.rgb_checked.get(out, 0) + 1
                if not np.array_equal(np.asarray(official), rgb8(color)):
                    self.rgb_mismatch[out] = self.rgb_mismatch.get(out, 0) + 1
            for key in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl"):
                w.append(f"cameras/{out}/{key}", np.asarray(cfg[key], dtype=np.float64))
            if self.thumbs is not None and out == self.preview_cam:
                self.thumbs.append(resize_nearest(rgb8(color), *PREVIEW_CELL))
        self._joints(env, obs)
        if self.id_table is None:
            self.id_table, self.table_how = build_id_table(env, self.ctx.get("factory_log"))
            self.obj_slots = discover_task_objects(env)
        poses = []
        for _, obj in self.obj_slots:
            p = pose7(obj)
            poses.append(p if p is not None else [float("nan")] * 7)
        self.obj_pose.append(poses)
        self.steps.append(STEP["n"] - self.step0 if self.ctx.get("step_mode") else -1)
        self.fidx.append(int(env.FRAME_IDX) - 1)

    def _first_frame_checks(self, out, color, position, seg):
        import numpy as np

        c, p, s = np.asarray(color), np.asarray(position), np.asarray(seg)
        self.texture_dtypes[out] = dict(
            color=str(c.dtype), position=str(p.dtype), segmentation=str(s.dtype), shape=list(c.shape)
        )
        if c.shape[:2] != p.shape[:2] or c.shape[:2] != s.shape[:2] or p.ndim != 3 or s.ndim != 3:
            raise SelfCheckError(
                f"{out}: picture shapes Color {c.shape} Position {p.shape} Segmentation {s.shape}"
            )
        if p.dtype.kind != "f":
            raise SelfCheckError(f"{out}: Position dtype {p.dtype} is not floating point")
        a = alpha8(c)
        with np.errstate(invalid="ignore"):
            geom_w = (p[..., 3] < 1) if p.shape[2] >= 4 else None
        self.diag[out] = dict(
            alpha0=int((a == 0).sum()),
            alpha_partial=int(((a > 0) & (a < 255)).sum()),
            pos_w_lt1=int(geom_w.sum()) if geom_w is not None else None,
            disagree_alpha_vs_pos_w=int(((a > 0) != geom_w).sum()) if geom_w is not None else None,
            pixels=int(a.size),
        )

    def _joints(self, env, obs):
        import numpy as np

        r = env.robot
        j = {}
        ja = obs.get("joint_action") or {}
        if "vector" in ja:
            j["official_vector"] = np.asarray(ja["vector"], dtype=np.float64)
        for side in ("left", "right"):
            # drive targets + commanded gripper (robot.py:494-506); measured qpos + gripper command (:508)
            tgt = getattr(r, f"get_{side}_arm_jointState")()
            real = getattr(r, f"get_{side}_arm_real_jointState")()
            j[f"{side}/drive_target_arm"] = np.asarray(tgt[:-1], dtype=np.float64)
            j[f"{side}/measured_arm"] = np.asarray(real[:-1], dtype=np.float64)
            j[f"{side}/gripper_command"] = np.asarray([getattr(r, f"{side}_gripper_val")], dtype=np.float64)
            ent = getattr(r, f"{side}_entity")
            qpos = np.asarray(ent.get_qpos(), dtype=np.float64)
            active = ent.get_active_joints()
            grip = [g for g in getattr(r, f"{side}_gripper") if g and g[0] is not None]
            raw = np.asarray([qpos[active.index(g[0])] for g in grip], dtype=np.float64)
            scale = getattr(r, f"{side}_gripper_scale")
            j[f"{side}/gripper_measured_raw"] = raw
            # base joint: drive target = scale0 + val * (scale1 - scale0) (robot.py:652-656; mult 1, offset 0)
            j[f"{side}/gripper_measured_norm"] = np.asarray(
                [(raw[0] - scale[0]) / (scale[1] - scale[0])] if raw.size else [np.nan], dtype=np.float64
            )
        dt = r.get_normal_real_gripper_val()  # official normalised gripper drive targets (robot.py:619-626)
        j["left/gripper_drive_target_norm"] = np.asarray([dt[0]], dtype=np.float64)
        j["right/gripper_drive_target_norm"] = np.asarray([dt[1]], dtype=np.float64)
        for key, v in j.items():
            self.joints.setdefault(key, []).append(v)

    # ---- after the official merge: checks, small arrays, attributes, atomic rename
    def finalize(self, env, final_path, meta, pkl_frames, hdf5_frames):
        """Returns (ok, stats). On failure the temporary file is left for move_aside and no sidecar exists."""
        import numpy as np

        st = dict(error=self.error)
        T = len(self.steps)
        sf = meta.get("save_freq")
        st["frames"] = T
        st["frame_idx_at_begin"] = self.frame_idx_at_begin
        st["step"] = step_stats(self.steps, sf)
        st["valid_frac"] = {c: frac_stats(v) for c, v in self.valid_frac.items()}
        st["ids_seen"] = {c: len([i for i in s if i]) for c, s in self.seen.items()}
        st["id_max"] = self.id_max
        all_seen = set().union(*self.seen.values()) if self.seen else set()
        st["unknown_ids"] = unknown_ids(all_seen, self.id_table or [])
        st["rgb_same_render"] = {
            c: dict(checked=self.rgb_checked.get(c, 0), mismatched=self.rgb_mismatch.get(c, 0))
            for c in self.valid_frac
        }
        st["texture_diag"] = self.diag
        st["texture_dtypes"] = self.texture_dtypes
        st["id_table_source"] = self.table_how
        diffs = {}
        if self.joints:
            for side in ("left", "right"):
                m = np.asarray(self.joints[f"{side}/measured_arm"])
                t = np.asarray(self.joints[f"{side}/drive_target_arm"])
                g = np.asarray(self.joints[f"{side}/gripper_measured_norm"])
                c = np.asarray(self.joints[f"{side}/gripper_command"])
                d = np.asarray(self.joints[f"{side}/gripper_drive_target_norm"])
                diffs[side] = dict(
                    arm_measured_vs_target=float(np.nanmax(np.abs(m - t))) if m.size else None,
                    gripper_measured_vs_command=float(np.nanmax(np.abs(g - c))) if g.size else None,
                    gripper_measured_vs_drive_target=float(np.nanmax(np.abs(g - d))) if g.size else None,
                )
        st["max_abs_diff"] = diffs
        checks = []
        if self.error is None:
            if T == 0:
                checks.append(("frame_count", "no frame was recorded"))
            elif T != pkl_frames or T != int(env.FRAME_IDX) or self.frame_idx_at_begin != 0:
                checks.append(
                    (
                        "frame_count",
                        f"sidecar {T}, FRAME_IDX {env.FRAME_IDX}, pkl {pkl_frames}, "
                        f"FRAME_IDX at begin {self.frame_idx_at_begin}",
                    )
                )
            if hdf5_frames is not None and hdf5_frames != T - 1:
                checks.append(
                    ("frame_count", f"official HDF5 has {hdf5_frames} state rows, expected {T - 1}")
                )
            if not st["step"]["ok"]:
                checks.append(
                    (
                        "sim_step",
                        "; ".join(st["step"]["problems"]) + f" (counter {self.ctx.get('step_mode')})",
                    )
                )
            bad = {c: v for c, v in st["rgb_same_render"].items() if v["mismatched"]}
            if bad:
                checks.append(
                    ("same_render", f"RGB from the Color picture differs from the official RGB: {bad}")
                )
        for name, detail in checks:
            selfcheck(name, False, detail, self.seed)
        if self.error is not None:
            selfcheck("sidecar_frame", False, self.error, self.seed)
        st["selfcheck_failed"] = [c for c, _ in checks] + (["sidecar_frame"] if self.error else [])
        if st["selfcheck_failed"]:
            st["error"] = self.error or "; ".join(f"{c}: {d}" for c, d in checks)
            self.fail(st["error"])
            return False, st
        w = self.writer
        w.put("sim_step", np.asarray(self.steps, dtype=np.int64), compress=False)
        w.put("frame_index", np.asarray(self.fidx, dtype=np.int64), compress=False)
        for key, rows in self.joints.items():
            w.put(f"joint/{key}", np.stack(rows))
        w.put(
            "task_objects/pose7",
            np.asarray(self.obj_pose, dtype=np.float64).reshape(T, len(self.obj_slots), 7),
        )
        w.put_text("id_table_json", dumps(self.id_table))
        w.put_text("task_objects/slots_json", dumps([s for s, _ in self.obj_slots]))
        attrs = dict(meta)
        attrs.update(
            frames=T,
            hdf5_state_frames=T - 1,
            cameras=[dict(name=o, source=s, in_official_hdf5=h) for s, o, _, h in self.cams],
            texture_dtypes=self.texture_dtypes,
            step_counter=self.ctx.get("step_mode"),
            id_table_source=self.table_how,
        )
        for k2, v in attrs.items():
            w.attr(k2, v)
        w.close(final_path)
        st["bytes"] = os.path.getsize(final_path)
        st["sha256"] = sha256(final_path)
        return True, st


# --------------------------------------------------------------------------------- source identity
def robotwin_identity(rt):
    out = dict(head=None, tree=None, dirty=None)
    try:
        h = subprocess.run(
            ["git", "-C", rt, "rev-parse", "HEAD", "HEAD^{tree}"], capture_output=True, text=True, timeout=60
        )
        if h.returncode == 0:
            out["head"], out["tree"] = h.stdout.split()[:2]
        s = subprocess.run(
            ["git", "-C", rt, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if s.returncode == 0:
            out["dirty"] = len([x for x in s.stdout.splitlines() if x.strip()])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return out


def fix_identity():
    path = os.environ.get("MP_ROBOTWIN_FIX_PROFILE") or None
    out = dict(profile_env=path, profile_sha256=None, module="absent", record=None)
    if path:
        out["profile_sha256"] = sha256(path) if os.path.isfile(path) else "missing"
    try:
        import importlib.util

        if importlib.util.find_spec("envs._mp_fixes") is None:
            return out
        import importlib

        m = importlib.import_module("envs._mp_fixes")
        out["module"] = "present"
        out["record"] = m.record() if callable(getattr(m, "record", None)) else "no record()"
    except Exception as e:
        out["module"] = f"error {type(e).__name__}: {str(e)[:200]}"
    return out


def load_fix_module():
    """envs._mp_fixes if the RoboTwin tree has it (patched tree), else None (clean upstream tree)."""
    try:
        import importlib
        import importlib.util

        if importlib.util.find_spec("envs._mp_fixes") is None:
            return None
        return importlib.import_module("envs._mp_fixes")
    except Exception:
        return None


def curobo_state(mod):
    """_mp_fixes.curobo_state() (which cuRobo this process uses), or None if the tree has none."""
    f = getattr(mod, "curobo_state", None) if mod is not None else None
    if not callable(f):
        return None
    try:
        return f()
    except Exception as e:
        return {"error": f"curobo_state {type(e).__name__}: {str(e)[:200]}"}


def fix_reset(mod):
    """Forget the asset overrides logged so far (a Python list in _mp_fixes; no RNG, physics or render)."""
    f = getattr(mod, "reset_asset_record", None) if mod is not None else None
    if not callable(f):
        return None if mod is None else "no reset_asset_record()"
    try:
        f()
        return None
    except Exception as e:
        return f"reset_asset_record {type(e).__name__}: {str(e)[:200]}"


def fix_record(mod, reset_error=None):
    """_mp_fixes.record() of this episode, or None when the module is absent."""
    if mod is None:
        return None
    f = getattr(mod, "record", None)
    if not callable(f):
        return {"error": "no record()"}
    try:
        rec = f()
    except Exception as e:
        return {"error": f"record {type(e).__name__}: {str(e)[:200]}"}
    if reset_error and isinstance(rec, dict):
        rec = dict(rec, reset_error=reset_error)
    return rec


def asset_override_counts(record):
    """(applied, skipped) asset overrides in a record() result; (None, None) without a record."""
    if not isinstance(record, dict):
        return None, None
    log = record.get("asset_overrides_applied") or []
    skipped = sum(1 for e in log if isinstance(e, dict) and "skipped" in e)
    return len([e for e in log if isinstance(e, dict)]) - skipped, skipped


def applied_fix_ids(record):
    """Fix IDs with at least one applied (not skipped) asset override in a record() result."""
    if not isinstance(record, dict):
        return set()
    return {
        str(e.get("fix"))
        for e in record.get("asset_overrides_applied") or []
        if isinstance(e, dict) and "skipped" not in e
    }


def live_camera_map():
    try:
        mod = sys.modules.get("envs.utils.pkl2hdf5")
        if mod is None:
            import importlib

            mod = importlib.import_module("envs.utils.pkl2hdf5")
        m = getattr(mod, "CAMERA_MAP", None)
        if isinstance(m, dict) and m:
            return dict(m), "envs.utils.pkl2hdf5.CAMERA_MAP"
    except Exception:
        pass
    return dict(OFFICIAL_CAMERA_MAP), "built-in copy of pkl2hdf5.py:19-24"


# ----------------------------------------------------------------------------------- the seed loop
def make_run(opts):
    def run(TASK_ENV, args):
        return seed_loop(TASK_ENV, args, opts)

    return run


def seed_loop(env, args, opts):
    cd = opts["cd"]
    ident = Carry(opts["carry"]).identity()
    carry = Carry(opts["carry"], ident.get("embodiment_dir"))
    task = args["task_name"]
    emb = os.path.basename(os.path.normpath(args["save_path"]))
    if emb != carry.emb:
        say(
            f"COLLECT_FATAL embodiment directory {emb!r} of the official args differs from the carry's "
            f"{carry.emb!r}"
        )
        raise SystemExit(2)
    if ident.get("sidecar") and ident.get("sidecar_format") != SIDECAR_FORMAT:
        say(
            f"COLLECT_FATAL carry sidecar_format {ident.get('sidecar_format')!r} != this script's "
            f"{SIDECAR_FORMAT!r}"
        )
        raise SystemExit(2)
    save_path = carry.raw(task)
    os.makedirs(save_path, exist_ok=True)
    base_args = dict(args)
    base_args["save_path"] = save_path  # replaces ./data/<task_config>/<task>/<embodiment>; layout unchanged
    for k in ("left_joint_path", "right_joint_path"):
        base_args.pop(k, None)
    flog = FactoryLog()
    hooked = install_factory_hooks(env, flog)
    cmap, cmap_src = live_camera_map()
    ctx = dict(
        mesh_ids=bool(ident.get("mesh_ids")),
        factory_log=flog,
        camera_map=cmap,
        step_mode=None,
        robotwin=robotwin_identity(opts["rt"]),
        fix=fix_identity(),
        fix_module=load_fix_module(),
        sidecar=bool(ident.get("sidecar")),
    )
    ctx["curobo"] = curobo_state(ctx["fix_module"])  # per-seed record only, not in IDENTITY_KEYS
    say(f"COLLECT_CUROBO w={opts['worker']} job={opts['job']} state={dumps(ctx['curobo'])}")
    rec = Recorder(ctx)
    if ctx["sidecar"]:
        rec.attach(env)
    selfcheck(
        "fix_record",
        not str(ctx["fix"]["module"]).startswith("error"),
        dumps(ctx["fix"])[:600],
        level=None if not str(ctx["fix"]["module"]).startswith("error") else "WARN",
    )
    clear_every = int(base_args.get("clear_cache_freq") or 5)
    done_here = 0
    setup_errors = []  # consecutive setup_error seeds of this worker: (seed, error)
    opts.update(
        phase1_only=bool(ident.get("phase1_only")),
        ctx=ctx,
        sidecars_done=0,
        camera_map_source=cmap_src,
        save_freq=base_args.get("save_freq"),
    )
    shard = opts.get("shard")  # fixed-shard mode: this process runs exactly these seeds, in this order
    say(
        f"COLLECT_WORKER w={opts['worker']} job={opts['job']} pid={os.getpid()} save_path={save_path} "
        f"mode={ident['mode']} target={ident.get('target')} base={ident.get('base')} "
        f"sidecar={ctx['sidecar']} "
        f"mesh_ids={ctx['mesh_ids']} preview={opts['preview']} robotwin={dumps(ctx['robotwin'])} "
        f"factories={','.join(hooked)} camera_map={cmap_src}"
        + (
            f" shard={shard['index']} shard_seeds={shard['seeds'][0]}..{shard['seeds'][-1]} "
            f"shard_size={shard['size']} shard_base={shard['base']} attempt={shard['attempt']}"
            if shard
            else ""
        )
    )
    queue = list(shard["seeds"]) if shard else None
    statuses = {}
    while True:
        if shard is not None:
            if not queue:
                break
            seed = queue.pop(0)
        else:
            seed = next_seed(carry, ident, opts)
            if seed is None:
                break
            if seed == "wait":
                time.sleep(opts["wait_s"])
                continue
        row = one_seed(
            cd, env, base_args, seed, carry, task, rec, opts, clear=((done_here + 1) % clear_every == 0)
        )
        done_here += 1
        if shard is not None:
            row.update(
                shard_index=shard["index"],
                shard_pos=shard["seeds"].index(seed),
                shard_size=shard["size"],
                shard_base=shard["base"],
                shard_attempt=shard["attempt"],
            )
            statuses[seed] = row["status"]
        write_json(carry.p("seeds", f"{seed}.json"), row)
        line = summary_line(row)
        say(line)
        with open(carry.p("events", f"{opts['job']}-w{opts['worker']}.txt"), "a") as f:
            f.write(line + "\n")
        setup_errors = setup_errors + [(seed, row.get("error"))] if row["status"] == "setup_error" else []
        if len(setup_errors) >= 2:
            if shard is not None:
                texts = "; ".join(" ".join(str(e).split())[:200] for _, e in setup_errors[-2:])
                say(
                    f"COLLECT_FATAL worker unhealthy: 2 consecutive setup errors ({texts}) "
                    f"shard={shard['index']} (the shard is rolled back and redone from its first seed)"
                )
                shard_give_back(carry, ident, opts, "unhealthy")
                raise SystemExit(3)
            unhealthy_exit(carry, setup_errors[-2:], opts)
        if row.get("fatal"):
            say(
                f"COLLECT_FATAL seed={seed} the first sidecar episode of this worker failed a self-check "
                f"({row['fatal']}); stopping instead of spending more seeds"
            )
            if shard is not None:
                shard_give_back(carry, ident, opts, "fatal")
            raise SystemExit(3)
    if shard is not None:
        kept = sorted(s for s, st in statuses.items() if st == "kept")
        marker = dict(
            index=shard["index"],
            seeds=shard["seeds"],
            statuses={str(s): st for s, st in sorted(statuses.items())},
            kept=kept,
            shard_size=shard["size"],
            shard_base=shard["base"],
            attempt=shard["attempt"],
            job=opts["job"],
            worker=opts["worker"],
            pid=os.getpid(),
            host=socket.gethostname(),
            utc_claimed=shard.get("utc"),
            utc_committed=now(),
            version=VERSION,
        )
        carry.commit_shard(shard["index"], marker)
        shard["committed"] = True
        say(
            f"COLLECT_SHARD_COMMIT w={opts['worker']} job={opts['job']} shard={shard['index']} "
            f"seeds={shard['seeds'][0]}..{shard['seeds'][-1]} n={len(shard['seeds'])} kept={len(kept)} "
            f"by_status={json.dumps(dict(sorted(Counter(statuses.values()).items())))} "
            f"attempt={shard['attempt']}"
        )
    say(
        f"COLLECT_WORKER_DONE w={opts['worker']} seeds_this_worker={done_here}"
        + (f" shard={shard['index']} committed=1" if shard else "")
    )


def shard_give_back(carry, ident, opts, reason):
    """Fixed shards: this process stops before its shard is complete; everything the shard wrote goes to
    stale/ and the shard is redone from its first seed by a new process."""
    shard = opts["shard"]
    entry = carry.rollback_shard(
        shard["index"], shard["seeds"], ident["task"], reason, opts["job"], dict(worker=opts["worker"])
    )
    shard["committed"] = False
    shard["rolled_back"] = True
    say(
        f"COLLECT_SHARD_ROLLBACK w={opts['worker']} job={opts['job']} shard={shard['index']} reason={reason} "
        f"records_moved={(entry or {}).get('records_moved')} stale={(entry or {}).get('stale')}"
    )


def unhealthy_exit(carry, bad, opts):
    """Worker health rule: two consecutive setup errors mean this process is broken (e.g. a failed GPU kernel
    build left the robot without its planner), not the seeds. Give both seeds back; exit code 3."""
    tag = f"{opts['job']}-w{opts['worker']}-unhealthy"
    done = [(s, carry.release(s, tag, dict(job=opts["job"], worker=opts["worker"], error=e))) for s, e in bad]
    texts = "; ".join(" ".join(str(e).split())[:200] for _, e in bad)
    say(
        f"COLLECT_FATAL worker unhealthy: 2 consecutive setup errors ({texts}) "
        + " ".join(f"seed{s}={how}" for s, how in done)
        + " (released seeds are redone by a healthy worker or the next job; kept = released once before)"
    )
    raise SystemExit(3)


def _tag(opts):
    """stale/ tag prefix of this worker: <job>-w<W>, plus -shard<i>a<attempt> in fixed-shard mode (a shard
    may be redone by the same job and worker number)."""
    tag = f"{opts['job']}-w{opts['worker']}"
    sh = opts.get("shard")
    return f"{tag}-shard{sh['index']}a{sh['attempt']}" if sh else tag


def _close(env, a):
    try:
        env.close_env()
        if a.get("render_freq"):
            env.viewer.close()
    except Exception:
        pass


def one_seed(cd, env, base_args, seed, carry, task, rec, opts, clear):
    ctx = opts["ctx"]
    flog = ctx["factory_log"]
    row = dict(
        seed=seed,
        worker=opts["worker"],
        job=opts["job"],
        host=socket.gethostname(),
        version=VERSION,
        t_start=now(),
        status=None,
        robotwin=ctx["robotwin"],
        fix=dict(profile_sha256=ctx["fix"]["profile_sha256"], record=None, curobo=ctx.get("curobo")),
    )
    t0 = time.time()
    # ---- phase 1: the official seed loop body (collect_data.py:174-224), for one seed
    a1 = dict(base_args)
    a1["need_plan"] = True
    a1.pop("save_data", None)
    phase1_only = bool(opts.get("phase1_only"))
    stage = "setup"
    try:
        flog.reset()
        reset_error = fix_reset(ctx["fix_module"])
        env.setup_demo(now_ep_num=seed, seed=seed, **a1)
        stage = "run"
        row["fix"]["record"] = fix_record(ctx["fix_module"], reset_error)  # replaced by phase 2's if replayed
        objs = task_object_rows(env, flog)
        row["scene0"] = objs
        prim = primary_object(objs)
        row["primary"] = {k: prim[k] for k in ("slot", "modelname", "model_id", "side")} if prim else None
        info1 = env.play_once()
        row["expert_info"] = (info1 or {}).get("info") if isinstance(info1, dict) else None
        if env.plan_success and env.check_success():
            ok, excess = env.planned_joints_legal()
            row["joint_excess_rad"] = float(excess)
            if ok and phase1_only:
                row["status"] = "kept"  # census: the expert passed; nothing is replayed or saved
            elif ok:
                env.save_traj_data(seed)
                row["status"] = "expert_ok"
            else:
                row["status"] = "illegal_joints"
        else:
            row["status"] = "expert_fail"
            row["plan_success"] = bool(env.plan_success)
        _close(env, a1)
    except cd.UnStableError as e:
        row.update(status="unstable", error=str(e)[:300])
        _close(env, a1)
    except Exception as e:  # setup_demo raising (not UnStableError) is a setup error: see the health rule
        row.update(
            status="setup_error" if stage == "setup" else "error",
            error_stage=f"phase1_{stage}",
            error=f"{type(e).__name__}: {str(e)[:300]}",
            trace=traceback.format_exc()[-1500:],
        )
        _close(env, a1)
    if row["fix"]["record"] is None and ctx["fix_module"] is not None:  # setup_demo raised (e.g. unstable)
        row["fix"]["record"] = fix_record(ctx["fix_module"])
    row["plan_s"] = round(time.time() - t0, 2)
    if row["status"] != "expert_ok":
        row["total_s"] = row["plan_s"]
        row["t_end"] = now()
        moved = carry.move_aside(task, seed, f"{_tag(opts)}-phase1")
        if moved:
            row["moved_aside"] = moved
        return row
    # ---- phase 2: the official data loop body (collect_data.py:259-292), for one seed
    t1 = time.time()
    a2 = dict(base_args)
    a2["need_plan"] = False
    a2["render_freq"] = 0
    a2["save_data"] = True
    want_preview = (
        ctx["sidecar"]
        and opts["preview"] > 0
        and len([x for x in os.listdir(carry.p("preview")) if x.endswith(".jpg")]) < opts["preview"]
    )
    pkl_frames = hdf5_frames = None
    stage = "setup"
    try:
        flog.reset()
        reset_error = fix_reset(ctx["fix_module"])
        env.setup_demo(now_ep_num=seed, seed=seed, **a2)
        stage = "run"
        record1, record2 = row["fix"]["record"], fix_record(ctx["fix_module"], reset_error)
        row["fix"]["record"] = record2
        if dumps(record1) != dumps(record2):
            row["fix"]["record_phase1"] = record1
            selfcheck(
                "fix_record_phases",
                False,
                f"phase 1 applied/skipped {asset_override_counts(record1)}, "
                f"phase 2 {asset_override_counts(record2)}",
                seed,
                level="WARN",
            )
        objs2 = task_object_rows(env, flog)
        row["scene_match_phase1"] = _scene_match(row.get("scene0"), objs2)
        if ctx["sidecar"]:
            mode = install_step_counter(env.scene)
            if ctx["step_mode"] != mode:
                selfcheck(
                    "step_counter_install",
                    mode is not None,
                    f"mode={mode} scene_type={type(env.scene)!r}",
                    seed,
                )
            ctx["step_mode"] = mode
        traj_data = env.load_tran_data(seed)
        a2["left_joint_path"] = traj_data["left_joint_path"]
        a2["right_joint_path"] = traj_data["right_joint_path"]
        env.set_path_lst(a2)
        if ctx["sidecar"]:
            rec.begin(env, seed, carry.sidecar_tmp(task, seed), want_preview)
        info = env.play_once()
        rec.end()
        cache = os.path.join(carry.raw(task), ".cache", f"episode{seed}")
        pkl_frames = len([x for x in os.listdir(cache) if x.endswith(".pkl")]) if os.path.isdir(cache) else 0
        row["info"] = info
        row["replay_s"] = round(time.time() - t1, 2)
        t2 = time.time()
        desc = cd.build_episode_instructions(a2, info, seed, seed)
        env.close_env(clear_cache=clear)
        env.merge_pkl_to_hdf5_video(instructions=desc["seen"])
        env.remove_data_cache()
        ok_after = bool(env.check_success())
        row["save_s"] = round(time.time() - t2, 2)
        row["frames_saved"] = int(env.FRAME_IDX)
        row["pkl_frames"] = pkl_frames
        row["instructions"] = {
            "n_seen": len(desc["seen"]),
            "n_seen_distinct": len(set(desc["seen"])),
            "first": desc["seen"][0] if desc["seen"] else None,
        }
        row["status"] = "kept" if ok_after else "replay_fail"
    except Exception as e:
        rec.end()
        unstable = isinstance(e, cd.UnStableError)  # phase 1 was stable: kept as a replay error, as before
        row.update(
            status="setup_error" if stage == "setup" and not unstable else "replay_error",
            error_stage=f"phase2_{stage}",
            error=f"{type(e).__name__}: {str(e)[:300]}",
            trace=traceback.format_exc()[-1500:],
        )
        _close(env, a2)
    if row["status"] == "kept":
        r = carry.raw(task)
        h5 = os.path.join(r, "data", f"episode_{seed:07d}.hdf5")
        mp4 = os.path.join(r, "video", f"episode_{seed:07d}.mp4")
        row["hdf5"] = os.path.relpath(h5, carry.root)
        row["hdf5_bytes"] = os.path.getsize(h5)
        row["hdf5_sha256"] = sha256(h5)
        row["mp4_bytes"] = os.path.getsize(mp4) if os.path.exists(mp4) else None
        if ctx["sidecar"]:
            hdf5_frames = official_hdf5_frames(h5)
            try:
                sidecar_step(env, row, rec, carry, task, seed, opts, pkl_frames, hdf5_frames)
            except Exception as e:  # a bug of ours must not stop the worker silently or keep a half sidecar
                rec.fail(f"{type(e).__name__}: {e}")
                selfcheck("sidecar_finalize", False, f"{type(e).__name__}: {str(e)[:300]}", seed)
                row.update(
                    status="sidecar_error",
                    error=f"finalize {type(e).__name__}: {str(e)[:300]}",
                    trace=traceback.format_exc()[-1500:],
                )
                if opts["sidecars_done"] == 0:
                    row["fatal"] = ["sidecar_finalize"]
    if row["status"] != "kept":
        if ctx["sidecar"] and rec.writer is not None:
            rec.fail(row.get("error") or row["status"])
        row["moved_aside"] = carry.move_aside(task, seed, f"{_tag(opts)}-phase2")
    row["total_s"] = round(time.time() - t0, 2)
    row["t_end"] = now()
    return row


def _scene_match(a, b):
    """Largest position difference of the task objects between the phase-1 and phase-2 scenes (same seed)."""
    try:
        pa = {r["slot"]: r["pose"][:3] for r in a or [] if r.get("pose")}
        pb = {r["slot"]: r["pose"][:3] for r in b or [] if r.get("pose")}
        common = sorted(set(pa) & set(pb))
        if not common:
            return None
        return round(max(abs(x - y) for s in common for x, y in zip(pa[s], pb[s])), 6)
    except Exception:
        return None


def official_hdf5_frames(path):
    try:
        import h5py

        with h5py.File(path, "r") as f:
            for key in (
                "state/left_arm_joint_states",
                "state/right_arm_joint_states",
                "vision/cam_head/colors",
            ):
                if key in f:
                    return int(f[key].shape[0])
    except Exception:
        return None
    return None


def sidecar_step(env, row, rec, carry, task, seed, opts, pkl_frames, hdf5_frames):
    ctx = opts["ctx"]
    final = carry.sidecar(task, seed)
    meta = dict(
        format=SIDECAR_FORMAT,
        collect_version=VERSION,
        task=task,
        task_config=opts["task_config"],
        seed=seed,
        embodiment_dir=carry.emb,
        robotwin_head=ctx["robotwin"]["head"],
        robotwin_tree=ctx["robotwin"]["tree"],
        robotwin_dirty_files=ctx["robotwin"]["dirty"],
        fix_profile_env=ctx["fix"]["profile_env"],
        fix_profile_sha256=ctx["fix"]["profile_sha256"],
        mp_fixes_module=ctx["fix"]["module"],
        mp_fixes_record=row["fix"]["record"],
        sim_timestep=rec.timestep,
        save_freq=opts["save_freq"],
        depth_unit="millimeter",
        depth_dtype="uint16",
        depth_invalid_value=0,
        depth_rule=(
            "rint(-Position.z * 1000); 0 where Color alpha (uint8, official get_rgba) == 0, "
            "non-finite, or outside 1..65535"
        ),
        actor_id_source="Segmentation channel 1 (actor level, entity per_scene_id); 0 = no entity",
        mesh_ids=bool(ctx["mesh_ids"]),
        camera_map_source=opts["camera_map_source"],
        frame_correspondence=(
            "sidecar frame k = pkl frame k = official HDF5 state row k (k < T-1) and "
            "action row k-1 (k >= 1); the official HDF5 has T-1 rows"
        ),
        sim_step_origin="Scene.step() calls since the end of setup_demo of the replay (phase 2)",
        camera_params=(
            "intrinsic_cv [3,3], extrinsic_cv [3,4] world->camera (OpenCV), cam2world_gl [4,4] "
            "(OpenGL; the official HDF5 extrinsics_matrix) from Camera.get_config per frame"
        ),
    )
    ok, st = rec.finalize(env, final, meta, pkl_frames, hdf5_frames)
    if st.get("unknown_ids"):  # recorded and reported, not a failure
        selfcheck(
            "id_table",
            False,
            f"ids in the ID images missing from the table: {st['unknown_ids'][:40]}",
            seed,
            level="WARN",
        )
    row["sidecar"] = {k: v for k, v in st.items() if k not in ("texture_dtypes",)}
    row["id_table_rows"] = len(rec.id_table or [])
    row["id_table_kinds"] = dict(Counter(r["kind"] for r in rec.id_table or []))
    if ok:
        row["sidecar_path"] = os.path.relpath(final, carry.root)
        if opts["sidecars_done"] == 0:
            _first_episode_report(st, seed)
        opts["sidecars_done"] += 1
        if rec.thumbs is not None:
            make_preview(rec, final, carry, seed, row)
        return
    row["status"] = "sidecar_error"
    row["error"] = st.get("error")
    # Before this worker wrote any good sidecar, every failure except an id overflow (a property of the scene)
    # points at the hooks or the API (a wrong picture name, an unwrapped step, missed frames): stop.
    if opts["sidecars_done"] == 0 and "IdOverflow" not in str(st.get("error")):
        row["fatal"] = st.get("selfcheck_failed") or ["unknown"]


def _first_episode_report(st, seed):
    selfcheck("sim_step", True, dumps(st["step"]), seed)
    selfcheck("same_render", True, dumps(st["rgb_same_render"]), seed)
    selfcheck("textures", True, dumps(st["texture_dtypes"]), seed)
    selfcheck("alpha_vs_position_w", True, dumps(st["texture_diag"]), seed, level="INFO")
    head = st["valid_frac"].get("cam_head") or next(iter(st["valid_frac"].values()), {})
    good = head.get("median") is not None and head["median"] >= 0.5
    selfcheck("depth_valid", good, dumps(st["valid_frac"]), seed, level=None if good else "WARN")


def _timestep(env):
    s = getattr(env, "scene", None)
    for g in ("get_timestep", "timestep"):
        v = getattr(s, g, None)
        try:
            v = v() if callable(v) else v
            if v is not None:
                return float(v)
        except Exception:
            continue
    return None


def make_preview(rec, sidecar_path, carry, seed, row):
    try:
        import h5py

        n = len(rec.thumbs)
        picks = sorted({0, n // 2, n - 1})
        cam = rec.preview_cam
        with h5py.File(sidecar_path, "r") as f:
            rows = [
                (rec.thumbs[i], f[f"cameras/{cam}/depth_mm_u16"][i], f[f"cameras/{cam}/actor_id_u16"][i])
                for i in picks
            ]
        data, lib = encode_jpeg(preview_image(rows), 60)
        path = carry.p("preview", f"episode_{seed:07d}.jpg")
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
        row["preview"] = dict(
            path=os.path.relpath(path, carry.root), bytes=len(data), frames=picks, camera=cam, lib=lib
        )
        say(f"COLLECT_PREVIEW seed={seed} path={path} bytes={len(data)} frames={picks} camera={cam}")
    except Exception as e:
        row["preview_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        rec.thumbs = None


def summary_line(r):
    info = (r.get("info") or {}).get("info") or r.get("expert_info") or {}
    arms = (
        ",".join(f"{k.strip('{}')}={str(v).rsplit('/', 1)[-1]}" for k, v in sorted(info.items()))
        if info
        else "-"
    )
    objs = (
        ",".join(
            f"{o['slot']}:{o.get('modelname')}/{o.get('model_id')}"
            for o in (r.get("scene0") or [])
            if o.get("modelname") is not None
        )[:300]
        or "-"
    )
    p = r.get("primary") or {}
    sc = r.get("sidecar") or {}
    failed = sc.get("selfcheck_failed")
    check = ("fail:" + ",".join(failed)) if failed else ("ok" if sc else "-")
    applied, skipped = asset_override_counts((r.get("fix") or {}).get("record"))
    s = (
        f"COLLECT_EP seed={r['seed']} w={r['worker']} status={r['status']} "
        f"frames={r.get('frames_saved', '-')} "
        f"side={p.get('side', '-')} primary={p.get('modelname', '-')}/{p.get('model_id', '-')} objs={objs} "
        f"plan_s={r.get('plan_s', '-')} replay_s={r.get('replay_s', '-')} save_s={r.get('save_s', '-')} "
        f"total_s={r.get('total_s', '-')} info={arms} "
        f"hdf5_mb={round(r['hdf5_bytes'] / 1e6, 1) if r.get('hdf5_bytes') else '-'} "
        f"sidecar_mb={round(sc['bytes'] / 1e6, 1) if sc.get('bytes') else '-'} "
        f"selfcheck={check} fix_applied={'-' if applied is None else applied} "
        f"fix_skipped={'-' if skipped is None else skipped}"
    )
    if r.get("error"):
        s += f" err={str(r['error'])[:160]!r}"
    return s[:1500]


# ----------------------------------------------------------------------------- prepare / summarize
IDENTITY_KEYS = (
    "task",
    "task_config",
    "mode",
    "base",
    "seeds",
    "purpose",
    "phase1_only",
    "robotwin_commit",
    "xpolicylab_commit",
    "embodiment_dir",
    "sidecar",
    "sidecar_format",
    "mesh_ids",
    "shard_size",  # absent (None) with dynamic claims
    "shard_base",
)
GROWABLE = ("target", "max_tries")  # a later request may ask for more (or fewer) episodes from the same range


def normalize_identity(identity):
    ident = dict(identity)
    ident.setdefault("embodiment_dir", DEFAULT_EMBODIMENT_DIR)
    ident.setdefault("sidecar", True)
    ident.setdefault("mesh_ids", False)
    ident.setdefault("phase1_only", False)
    ident["sidecar"] = bool(ident["sidecar"]) and not ident["phase1_only"]
    ident["mesh_ids"] = bool(ident["mesh_ids"]) and ident["sidecar"]
    ident["sidecar_format"] = SIDECAR_FORMAT if ident["sidecar"] else None
    if ident.get("shard_size") is None:  # dynamic claims: the identity keeps its earlier form
        ident.pop("shard_size", None)
        if ident.get("shard_base") is not None:
            raise ValueError("shard_base without shard_size")
        ident.pop("shard_base", None)
        return ident
    k = ident["shard_size"]
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"shard_size must be a positive integer, not {k!r}")
    if ident.get("shard_base") is None:
        ident["shard_base"] = ident.get("base", 0) if ident.get("mode") == "range" else 0
    b = ident["shard_base"]
    if not isinstance(b, int) or isinstance(b, bool) or b < 0:
        raise ValueError(f"shard_base must be a non-negative integer, not {b!r}")
    low = ident.get("base") if ident.get("mode") == "range" else min(ident.get("seeds") or [b])
    if low is None or low < b:
        raise ValueError(f"seeds start at {low}, below shard_base {b}")
    return ident


def prepare(carry_dir, identity, job):
    try:
        identity = normalize_identity(identity)
    except ValueError as e:
        say(f"COLLECT_FATAL identity: {e}")
        return 2
    c = Carry(carry_dir, identity["embodiment_dir"])
    path = c.p("identity.json")
    if os.path.exists(path):
        have = c.identity()
        diff = {k: (have.get(k), identity.get(k)) for k in IDENTITY_KEYS if have.get(k) != identity.get(k)}
        if diff:
            say(f"COLLECT_FATAL identity differs from the carry: {dumps(diff)[:600]}")
            return 2
        changed = {k: (have.get(k), identity.get(k)) for k in GROWABLE if have.get(k) != identity.get(k)}
        if changed:
            hist = have.get("history", []) + [{"utc": now(), "job": job, "changed": changed}]
            write_json(path, {**have, **{k: identity.get(k) for k in GROWABLE}, "history": hist})
            say(f"COLLECT_IDENTITY_UPDATE {dumps(changed)} (same seed range; kept episodes stay)")
    else:
        write_json(path, {**identity, "created_utc": now(), "created_job": job, "created_version": VERSION})
    recs = c.records()
    stale = sorted(c.claimed() - set(recs))
    task = identity["task"]
    for s in stale:
        moved = c.move_aside(task, s, f"{job}-prepare")
        os.replace(c.p("claims", str(s)), os.path.join(c.p("stale"), f"{job}-prepare-claim-{s}"))
        say(f"COLLECT_STALE seed={s} moved={moved} (claimed by an earlier job, no record: redone)")
    shard_txt = ""
    if identity.get("shard_size"):
        ident = c.identity()
        rolled = prepare_shards(c, ident, job)
        recs = c.records()
        commits = c.shard_commits()
        failures = {i: c.shard_failures(i) for i in shard_indices(ident)}
        blocked = sorted(i for i, n in failures.items() if n >= MAX_SHARD_FAILURES and i not in commits)
        shard_txt = (
            f" shard_size={ident['shard_size']} shard_base={ident['shard_base']} committed={len(commits)} "
            f"rolled_back={rolled} blocked={blocked}"
        )
    kept = sum(1 for r in recs.values() if r["status"] == "kept")
    say(
        f"COLLECT_RESUME records={len(recs)} kept={kept} stale_claims={len(stale)} "
        f"target={identity.get('target')} "
        f"mode={identity['mode']} sidecar={identity['sidecar']} mesh_ids={identity['mesh_ids']}" + shard_txt
    )
    return 0


def prepare_shards(c, ident, job):
    """Roll back every shard that is claimed but not committed (its process is gone: `prepare` runs before
    the workers) and every record of a seed whose shard is neither committed nor claimed."""
    commits, claims = c.shard_commits(), c.shard_claims()
    rolled = []
    for i in sorted(set(claims) - set(commits)):
        e = c.rollback_shard(i, shard_seeds(ident, i), ident["task"], "prepare", job, dict(worker=None))
        say(
            f"COLLECT_SHARD_ROLLBACK shard={i} reason=prepare records_moved={e['records_moved']} "
            f"stale={e['stale']}"
        )
        rolled.append(i)
    k, b = ident["shard_size"], ident["shard_base"]
    orphans = {}
    for s in c.records():
        i = (s - b) // k
        if s >= b and i not in commits and i not in rolled:
            orphans.setdefault(i, []).append(s)
    for i, seeds in sorted(orphans.items()):
        e = c.rollback_shard(
            i, seeds, ident["task"], "prepare", job, dict(worker=None, note="records without claim")
        )
        say(
            f"COLLECT_SHARD_ROLLBACK shard={i} reason=prepare records_moved={e['records_moved']} "
            f"stale={e['stale']}"
        )
        rolled.append(i)
    return rolled


def release(carry_dir, job, worker, rc):
    """Roll back the uncommitted shards claimed by (job, worker): the slot's process exited with code rc
    without doing it itself (crash, kill, timeout, SIGTERM)."""
    c = Carry(carry_dir)
    ident = c.identity()
    reason = {143: "sigterm", 130: "sigint", 124: "timeout", 3: "unhealthy", 2: "fatal"}.get(rc, "crash")
    got = []
    if ident.get("shard_size"):
        commits = c.shard_commits()
        for i, cl in sorted(c.shard_claims().items()):
            if i not in commits and cl.get("job") == job and cl.get("worker") == worker:
                c.rollback_shard(
                    i, shard_seeds(ident, i), ident["task"], reason, job, dict(worker=worker, rc=rc)
                )
                got.append(i)
    say(f"COLLECT_SHARD_RELEASE job={job} w={worker} rc={rc} reason={reason} shards={got}")
    return 0


def group_kept(recs, kept):
    """Kept episodes by primary-object side and by (modelname, model_id) of every task object (once each)."""
    by_side, by_variant = Counter(), Counter()
    for s in kept:
        r = recs[s]
        by_side[str((r.get("primary") or {}).get("side"))] += 1
        pairs = {
            (o.get("modelname"), o.get("model_id"))
            for o in r.get("scene0") or []
            if o.get("modelname") is not None
        }
        for mn, mid in pairs:
            by_variant[f"{mn}/{mid}"] += 1
    return dict(sorted(by_side.items())), dict(sorted(by_variant.items()))


SURPLUS_RULE = (
    "dataset = the first `target` kept seeds in ascending seed order over the contiguous committed prefix of "
    "shards from the one holding base; other kept seeds of committed shards are surplus once that is decided"
)


def restore_surplus(c, task, seed, r):
    """Move a surplus episode's files back from stale/ (the target grew); [] or the names that could not."""
    sp = r.get("surplus") or {}
    src_dir = c.p("stale", str(sp.get("tag")), f"seed{seed}")
    targets = {os.path.basename(x.rstrip("/")): x for x in c.seed_files(task, seed)}
    clash = []
    for name in sp.get("moved") or []:
        src, dst = os.path.join(src_dir, name), targets.get(name)
        if dst is None or os.path.lexists(dst) or not os.path.lexists(src):
            clash.append(name)
    if clash:
        return clash
    for name in sp.get("moved") or []:
        os.makedirs(os.path.dirname(targets[name]), exist_ok=True)
        os.replace(os.path.join(src_dir, name), targets[name])
    r["status"] = sp.get("was", "kept")
    r.setdefault("surplus_history", []).append(dict(sp, restored_utc=now()))
    r.pop("surplus", None)
    write_json(c.p("seeds", f"{seed}.json"), r)
    return []


def reconcile_shards(c, ident, recs):
    """Fixed shards: keep only committed shards' records, apply the surplus rule (move files of surplus
    episodes aside, move them back if the dataset grew), return (records, shard summary)."""
    task = ident["task"]
    commits = c.shard_commits()
    committed = {s for m in commits.values() for s in (m.get("seeds") or [])}
    crecs = {s: r for s, r in recs.items() if s in committed}
    view = shard_view(ident, commits, {s: r["status"] for s, r in crecs.items()})
    dataset, surplus = set(view["dataset"]), set(view["surplus"])
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_, back, clashes = [], [], {}
    for s in sorted(crecs):
        r = crecs[s]
        if s in surplus and r["status"] == "kept":
            tag = f"surplus-{stamp}"
            r["status"] = "surplus"
            r["surplus"] = dict(
                was="kept",
                tag=tag,
                moved=c.move_aside(task, s, tag),
                utc=now(),
                target=ident.get("target"),
                deciding_shard=view["deciding_shard"],
                rule=SURPLUS_RULE,
            )
            write_json(c.p("seeds", f"{s}.json"), r)
            out_.append(s)
        elif s in dataset and r["status"] == "surplus":
            clash = restore_surplus(c, task, s, r)
            if clash:
                clashes[s] = clash
            else:
                back.append(s)
    idx = shard_indices(ident)
    blocked = sorted(i for i in idx if i not in commits and c.shard_failures(i) >= MAX_SHARD_FAILURES)
    info = dict(
        shard_size=ident["shard_size"],
        shard_base=ident["shard_base"],
        committed=sorted(commits),
        planned_shards=[idx[0], idx[-1]] if idx else None,
        prefix=view["prefix"],
        decided=view["decided"],
        deciding_shard=view["deciding_shard"],
        dataset_seeds=view["dataset"],
        surplus_seeds=view["surplus"],
        pending_seeds=view["pending"],
        uncommitted_seeds=sorted(s for s in recs if s not in committed),
        inflight_shards=sorted(set(c.shard_claims()) - set(commits)),
        blocked_shards=blocked,
        moved_aside_now=out_,
        moved_back_now=back,
        restore_conflicts=clashes,
        rule=SURPLUS_RULE,
    )
    if clashes:
        say(f"COLLECT_SURPLUS_CONFLICT {dumps(clashes)[:600]} (files left in stale/; status stays surplus)")
    return crecs, info


def summarize(carry_dir, final=False):
    c = Carry(carry_dir)
    ident = c.identity()
    recs = c.records()
    task = ident["task"]
    shards = None
    if ident.get("shard_size"):
        recs, shards = reconcile_shards(c, ident, recs)
    by = {s: 0 for s in STATUSES}
    for r in recs.values():
        by[r["status"]] = by.get(r["status"], 0) + 1
    if shards is not None:
        kept = list(shards["dataset_seeds"])
    else:
        kept = sorted(s for s, r in recs.items() if r["status"] == "kept")
    tried = sorted(recs)
    proc_s = sum(r.get("total_s") or 0 for r in recs.values())
    jobs = []
    for x in sorted(os.listdir(c.p("jobs"))):
        if x.endswith(".json"):
            with open(c.p("jobs", x)) as f:
                jobs.append(json.load(f))
    wall = sum(j.get("wall_s") or 0 for j in jobs)
    frames = [recs[s].get("frames_saved") for s in kept if recs[s].get("frames_saved")]
    contiguous = None
    if ident["mode"] == "range" and tried:
        contiguous = tried == list(range(ident["base"], ident["base"] + len(tried)))
    by_side, by_variant = group_kept(recs, kept)
    by_fix = Counter(f for s in kept for f in applied_fix_ids((recs[s].get("fix") or {}).get("record")))
    by_fix = dict(sorted(by_fix.items()))
    sidecar_bytes = sum((recs[s].get("sidecar") or {}).get("bytes") or 0 for s in kept)
    trees = sorted({str((r.get("robotwin") or {}).get("tree")) for r in recs.values()})
    fixes = sorted({str((r.get("fix") or {}).get("profile_sha256")) for r in recs.values()})
    m = dict(
        identity=ident,
        utc=now(),
        tried=len(tried),
        kept=len(kept),
        by_status=by,
        kept_seeds=kept,
        tried_first=tried[0] if tried else None,
        tried_last=tried[-1] if tried else None,
        tried_contiguous=contiguous,
        process_seconds_all=round(proc_s, 1),
        job_wall_seconds=round(wall, 1),
        gpu_hours_job_wall=round(wall / 3600, 3),
        jobs=jobs,
        frames_saved_min_median_max=[min(frames), median(frames), max(frames)] if frames else None,
        hdf5_bytes=sum(recs[s].get("hdf5_bytes") or 0 for s in kept),
        sidecar_bytes=sidecar_bytes,
        kept_by_side=by_side,
        kept_by_variant=by_variant,
        kept_with_asset_override=by_fix,
        robotwin_trees=trees,
        fix_profile_sha256s=fixes,
        note=(
            "frames_saved counts pkl frames (T); the official HDF5 has T-1 rows and the sidecar T frames. "
            "kept_by_side uses the primary task object (first created by a recorded factory); "
            "kept_by_variant counts each (modelname, model_id) once per kept episode."
        ),
    )
    if shards is not None:
        m["shards"] = shards
    write_json(c.p("manifest.json"), m)
    raw = c.raw(task)
    if os.path.isdir(raw):
        write_json(os.path.join(raw, "scene_info.json"), {f"episode_{s}": recs[s].get("info") for s in kept})
        with open(os.path.join(raw, "seed.txt.tmp"), "w") as f:
            f.write("".join(f"{s} " for s in kept))
        os.replace(os.path.join(raw, "seed.txt.tmp"), os.path.join(raw, "seed.txt"))
    want = ident.get("target", len(ident.get("seeds") or []))
    nz = {k: v for k, v in by.items() if v}
    say(
        f"COLLECT_TOTAL kept={len(kept)}/{want} tried={len(tried)} by_status={json.dumps(nz)} "
        f"seeds={m['tried_first']}..{m['tried_last']} "
        f"contiguous={contiguous} proc_h={proc_s / 3600:.3f} job_gpu_h={wall / 3600:.3f} "
        f"frames={m['frames_saved_min_median_max']} hdf5_gb={m['hdf5_bytes'] / 1e9:.2f} "
        f"sidecar_gb={sidecar_bytes / 1e9:.2f} trees={len(trees)} fix_profiles={len(fixes)} final={final}"
        + (
            f" shard_size={shards['shard_size']} shard_base={shards['shard_base']} "
            f"shards_committed={len(shards['committed'])} decided={shards['decided']} "
            f"deciding_shard={shards['deciding_shard']} surplus={len(shards['surplus_seeds'])} "
            f"pending={len(shards['pending_seeds'])} uncommitted={len(shards['uncommitted_seeds'])} "
            f"inflight={shards['inflight_shards']} blocked={shards['blocked_shards']} "
            f"moved_aside_now={len(shards['moved_aside_now'])} moved_back_now={len(shards['moved_back_now'])}"
            if shards is not None
            else ""
        )
    )
    say(f"COLLECT_GROUP by=side {json.dumps(by_side)}")
    say(f"COLLECT_GROUP by=variant {json.dumps(by_variant)[:1400]}")
    say(f"COLLECT_GROUP by=fix {json.dumps(by_fix)}")
    return 0


# ------------------------------------------------------------------------------------ entry points
def _on_term(signum, frame):
    say(
        f"COLLECT_SIGTERM pid={os.getpid()} signal={signum} (the seed in flight is redone after `prepare`)"
        + (
            f" shard={SHARD['index']} (uncommitted: rolled back by `prepare` or `release`)"
            if SHARD["index"] is not None
            else ""
        )
    )
    sys.stdout.flush()
    os._exit(143)


def claim_next_shard(carry_dir, job, worker, wait_s, speculate=0):
    """Fixed shards: claim the next shard (waiting while shards in flight may decide), before any simulator
    import. Returns the shard dict or None when there is nothing left to claim."""
    c = Carry(carry_dir)
    waited = 0
    while True:
        ident = c.identity()
        commits, claims = c.shard_commits(), c.shard_claims()
        failures = {i: c.shard_failures(i) for i in shard_indices(ident)}
        what, arg = next_shard(ident, commits, claims, failures, speculate)
        if what == "none":
            say(
                f"COLLECT_SHARD_NONE w={worker} job={job} why={arg} committed={len(commits)} "
                f"waited_s={round(waited)}"
            )
            return None
        if what == "wait":
            if not waited:
                say(
                    f"COLLECT_SHARD_WAIT w={worker} job={job} why={arg} "
                    f"inflight={sorted(set(claims) - set(commits))}"
                )
            time.sleep(wait_s)
            waited += wait_s
            continue
        seeds = shard_seeds(ident, arg)
        attempt = len(c.shard_rollbacks(arg)) + 1
        info = dict(
            job=job, worker=worker, pid=os.getpid(), host=socket.gethostname(), utc=now(), seeds=seeds
        )
        info["attempt"] = attempt
        if c.claim_shard(arg, info):
            return dict(
                index=arg,
                seeds=seeds,
                size=ident["shard_size"],
                base=ident["shard_base"],
                attempt=attempt,
                utc=info["utc"],
                committed=False,
            )


def worker(a):
    carry_dir = os.path.abspath(a.carry)
    ident = Carry(carry_dir).identity()
    for key in ("task", "task_config"):
        requested = getattr(a, key)
        if ident.get(key) != requested:
            say(f"COLLECT_FATAL worker {key}={requested!r} differs from the carry {ident.get(key)!r}")
            return 2
    shard = None
    if ident.get("shard_size"):  # one shard per process, claimed before the simulator is imported
        shard = claim_next_shard(carry_dir, a.job, a.worker, a.wait_s, getattr(a, "speculate", 0))
        if shard is None:
            return EXIT_NO_SHARD
        SHARD["index"] = shard["index"]
        say(
            f"COLLECT_SHARD_START w={a.worker} job={a.job} pid={os.getpid()} shard={shard['index']} "
            f"seeds={shard['seeds'][0]}..{shard['seeds'][-1]} n={len(shard['seeds'])} "
            f"attempt={shard['attempt']}"
        )
    os.chdir(a.rt)  # official paths are relative to the RoboTwin root (./assets, ./env_cfg embodiment files)
    sys.path[:0] = [a.rt, os.path.join(a.rt, "scripts")]
    signal.signal(signal.SIGTERM, _on_term)
    opts = dict(
        cd=None,
        carry=carry_dir,
        worker=a.worker,
        job=a.job,
        wait_s=a.wait_s,
        preview=max(0, a.preview),
        rt=os.path.abspath(a.rt),
        task_config=a.task_config,
        shard=shard,
    )
    try:
        import collect_data as cd  # scripts/collect_data.py; its __main__ block does not run on import

        if os.environ.get("COLLECT_SKIP_RENDER_TEST") != "1":
            from test_render import Sapien_TEST  # as the official __main__ (collect_data.py:296-297)

            Sapien_TEST()
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        opts["cd"] = cd
        cd.run = make_run(opts)  # the only replacement: the seed loop
        cd.main(task_name=a.task, task_config=a.task_config)
    except BaseException as e:
        if shard is not None and not shard.get("committed") and not shard.get("rolled_back"):
            code = e.code if isinstance(e, SystemExit) else None
            shard_give_back(Carry(carry_dir), ident, opts, "fatal" if code in (2, 3) else "crash")
        raise
    if shard is not None and not shard.get("committed"):  # main() returned without running the seed loop
        shard_give_back(Carry(carry_dir), ident, opts, "crash")
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--carry", required=True)
    w.add_argument("--rt", required=True)
    w.add_argument("--task", required=True)
    w.add_argument("--task-config", required=True)
    w.add_argument("--worker", type=int, required=True)
    w.add_argument("--job", required=True)
    w.add_argument("--wait-s", type=float, default=20.0)
    w.add_argument(
        "--preview", type=int, default=0, help="JPEG previews for the first N kept episodes of the carry"
    )
    w.add_argument(
        "--speculate",
        type=int,
        default=0,
        help="fixed shards: start up to N shards beyond the point where those in flight may reach the target",
    )
    p = sub.add_parser("prepare")
    p.add_argument("--carry", required=True)
    p.add_argument("--identity", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--shard-size", type=int, default=None, help="fixed shards (same as identity shard_size)")
    p.add_argument("--shard-base", type=int, default=None, help="identity shard_base (default: base)")
    s = sub.add_parser("summarize")
    s.add_argument("--carry", required=True)
    s.add_argument("--final", action="store_true")
    r = sub.add_parser("release")
    r.add_argument("--carry", required=True)
    r.add_argument("--job", required=True)
    r.add_argument("--worker", type=int, required=True)
    r.add_argument("--rc", type=int, required=True, help="exit code of the slot's worker process")
    a = ap.parse_args(argv)
    if a.cmd == "worker":
        return worker(a)
    if a.cmd == "prepare":
        ident = json.loads(a.identity)
        for key, v in (("shard_size", a.shard_size), ("shard_base", a.shard_base)):
            if v is not None:
                if ident.get(key) not in (None, v):
                    ap.error(f"--{key.replace('_', '-')} {v} differs from the identity's {key} {ident[key]}")
                ident[key] = v
        return prepare(a.carry, ident, a.job)
    if a.cmd == "release":
        return release(a.carry, a.job, a.worker, a.rc)
    return summarize(a.carry, a.final)


if __name__ == "__main__":
    sys.exit(main())
