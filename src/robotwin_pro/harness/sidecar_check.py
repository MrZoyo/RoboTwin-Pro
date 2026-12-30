#!/usr/bin/env python3
"""sidecar_check.py <carry dir> [--max-episodes N]: independent read-back of the RGB-D-ID sidecars of a collect.py carry.

Written separately from collect.py (it shares no code with it) and run after a collection. Needs numpy and h5py.
For every kept episode (seeds/<seed>.json with status kept and a sidecar_path), on frames 0, T//2 and T-1:
  structure   datasets, shapes [T,H,W], dtypes, T against the official HDF5 (T-1 rows) and the seed record
  geometry    pixels of the table (id-table row kind=scene role=table) with valid depth are unprojected with
              intrinsic_cv and extrinsic_cv (OpenCV: x right, y down, z forward; extrinsic = world -> camera) and
              their world z is compared with the table top of the episode's task (see "table top" below); the same
              points through cam2world_gl (OpenGL: x right, y up, z back) must agree
  objects     pixels of each task object, unprojected, against the recorded task_objects/pose7 of its slot
  ids         ids in the images that the id table does not list; pixel share by kind
Lines: SCHECK_EP (one per episode), SCHECK_CAM (one per camera of the first episode), SCHECK_SUMMARY ... ok=1|0.
ok=0 when a structure check fails, the table z is off by more than 10 mm, or the two camera conventions disagree by
more than 1 mm. Object distances are reported (the object origin is not its visible centroid), not judged.

table top (2026-12-11; before, 0.74 m was fixed for every task and all 50 place_dual_shoes episodes were flagged):
  upstream _base_task.py: top = table_height (create_table_and_wall call, 0.74) + table_z_bias, table_z_bias =
  uniform(-random_table_height, 0) + table_height_bias; table_height_bias comes from the task's
  `super()._init_task_env_(table_height_bias=..)` call (ea8b2112: only place_dual_shoes, -0.1, among the 50 tasks; the
  18 patches of patch set v1 do not touch it), random_table_height from env_cfg/task_config/<task_config>.yml
  (demo_clean 0, demo_randomized 0.03). Task and task_config are read from the sidecar attributes.
  Source of the three numbers, per episode: the RoboTwin tree the episode was collected on when it is found
  (--robotwin-root, or --trees-dir: the clean checkout under that dir whose HEAD^{tree} equals the sidecar attribute
  robotwin_tree), else the built-in values above (only for task configs listed in BUILTIN_RANDOM). With a tree the
  built-in values are compared too and a difference is printed (table_builtin_diff), not judged.
  Check: dz = median world z of the table pixels - (table_height + table_height_bias); with random_table_height r > 0
  the top lies in [-r, 0] of that, so -r*1000-10 <= dz <= 10 mm passes; with r = 0 |dz| <= 10 mm (as before).
  New fields, appended at the end of SCHECK_EP (the fields before them are unchanged): table_top_m, table_rand_m,
  table_src, table_builtin_diff; SCHECK_CAM gets table_top_m at the end.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import h5py
import numpy as np

TABLE_Z = 0.74                                  # upstream create_table_and_wall(table_height=0.74)
BUILTIN_BIAS = {"place_dual_shoes": -0.1}       # ea8b2112 envs/<task>.py table_height_bias != 0 (50 tasks)
BUILTIN_RANDOM = {"demo_clean": 0.0}            # env_cfg/task_config/<cfg>.yml random_table_height
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
_TREE_CACHE = {}


def _attr_str(f, k):
    v = f.attrs.get(k)
    if v is None:
        return None
    if isinstance(v, bytes):
        v = v.decode()
    return str(v)


def find_tree(trees_dir, tree_hash):
    """Clean checkout under trees_dir whose HEAD^{tree} is tree_hash (cached); None when there is none."""
    if not trees_dir or not tree_hash:
        return None
    key = (trees_dir, tree_hash)
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]
    found = None
    for name in sorted(os.listdir(trees_dir)):
        d = os.path.join(trees_dir, name)
        if name.startswith(".") or not os.path.isdir(os.path.join(d, ".git")):
            continue
        g = ["git", "-c", "safe.directory=*", "-C", d]
        try:
            t = subprocess.run(g + ["rev-parse", "HEAD^{tree}"], capture_output=True, text=True, timeout=60)
            if t.returncode != 0 or t.stdout.strip() != tree_hash:
                continue
            s = subprocess.run(g + ["status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                               timeout=120)
            if s.returncode == 0 and not s.stdout.strip():
                found = d
                break
        except (OSError, subprocess.SubprocessError):
            continue
    _TREE_CACHE[key] = found
    return found


def table_setting(task, task_config, root):
    """(base, bias, rand, src, builtin_diff) of the table top; base/bias/rand None when unknown."""
    bb, br = BUILTIN_BIAS.get(task, 0.0), BUILTIN_RANDOM.get(task_config)
    if not root:
        return TABLE_Z, bb, br, "builtin" if br is not None else "builtin:no_task_config_%s" % task_config, None
    base = bias = rand = None
    notes = []
    try:
        src = open(os.path.join(root, "envs", "_base_task.py")).read()
        m = re.search(r"self\.create_table_and_wall\(([^)]*)\)", src)
        k = re.search(r"table_height\s*=\s*" + NUM, m.group(1)) if m else None
        if k is None:
            k = re.search(r"def\s+create_table_and_wall\([^)]*table_height\s*=\s*" + NUM, src)
        base = float(k.group(1)) if k else None
        if not re.search(r"table_height\s*\+=\s*self\.table_z_bias", src):
            notes.append("base_task_no_z_bias_add")
    except OSError as e:
        notes.append("base_task_unreadable:%s" % type(e).__name__)
    try:
        src = open(os.path.join(root, "envs", "%s.py" % task)).read()
        m = re.search(r"_init_task_env_\(([^)]*)\)", src)
        if m is None:
            notes.append("no_init_task_env_call")
        else:
            k = re.search(r"table_height_bias\s*=\s*" + NUM, m.group(1))
            bias = float(k.group(1)) if k else 0.0
    except OSError as e:
        notes.append("task_unreadable:%s" % type(e).__name__)
    for p in (os.path.join(root, "env_cfg", "task_config", "%s.yml" % task_config),
              os.path.join(root, "task_config", "%s.yml" % task_config)):
        if os.path.isfile(p):
            k = re.search(r"^\s*random_table_height\s*:\s*" + NUM, open(p).read(), re.M)
            rand = float(k.group(1)) if k else 0.0     # _base_task.py: random_setting.get("random_table_height", 0)
            break
    else:
        notes.append("task_config_not_found:%s" % task_config)
    diff = [n for n, v, w in (("base", base, TABLE_Z), ("bias", bias, bb), ("rand", rand, br)) if v is not None and w is not None and v != w]
    return base, bias, rand, "tree:%s%s" % (os.path.basename(root.rstrip("/")), "|" + ",".join(notes) if notes else ""), diff


def unproject(depth_mm, mask, K, E):
    v, u = np.nonzero(mask)
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    cam = np.stack([x, y, z], axis=1)
    R, t = E[:3, :3], E[:3, 3]
    return cam, (cam - t) @ R  # world = R^T (cam - t)


def via_gl(cam_cv, M):
    gl = cam_cv * np.array([1.0, -1.0, -1.0])
    return gl @ M[:3, :3].T + M[:3, 3]


def check_episode(carry, rec, first, root=None, trees_dir=None):
    out = dict(seed=rec["seed"], problems=[], table_dz_mm=[], gl_diff_mm=[], obj=[], unknown_ids=set())
    spath = os.path.join(carry, rec["sidecar_path"])
    with h5py.File(spath, "r") as f:
        task, task_config = _attr_str(f, "task") or rec.get("task"), _attr_str(f, "task_config") or rec.get("task_config")
        tree = root or find_tree(trees_dir, _attr_str(f, "robotwin_tree"))
        base, bias, rand, src, bdiff = table_setting(task, task_config, tree)
        if trees_dir and not root and tree is None:
            src += "|no_tree_for_%s" % (_attr_str(f, "robotwin_tree") or "none")[:12]
        top = base + bias if base is not None and bias is not None else None
        out["table"] = dict(top=top, rand=rand, src=src, builtin_diff=bdiff, task=task, task_config=task_config)
        if top is None or rand is None:
            out["problems"].append("table top unknown (task %s, task_config %s, %s)" % (task, task_config, src))
        table = json.loads(f["id_table_json"][()].decode() if isinstance(f["id_table_json"][()], bytes) else f["id_table_json"][()])
        slots = json.loads(f["task_objects/slots_json"][()].decode() if isinstance(f["task_objects/slots_json"][()], bytes) else f["task_objects/slots_json"][()])
        by_id = {int(r["id"]): r for r in table}
        table_ids = [i for i, r in by_id.items() if r.get("kind") == "scene" and r.get("role") == "table"]
        if not table_ids:
            out["problems"].append("no table row in id table")
        steps = f["sim_step"][:]
        T = int(steps.shape[0])
        out["frames"] = T
        if int(f.attrs.get("frames", -1)) != T or rec.get("frames_saved") != T:
            out["problems"].append(f"T {T} vs attr {f.attrs.get('frames')} vs record {rec.get('frames_saved')}")
        pose7 = f["task_objects/pose7"][:]
        if pose7.shape != (T, len(slots), 7):
            out["problems"].append(f"pose7 shape {pose7.shape} vs T {T} slots {len(slots)}")
        cams = sorted(f["cameras"].keys())
        out["cameras"] = cams
        kinds = {}
        for cam in cams:
            g = f["cameras"][cam]
            d, a = g["depth_mm_u16"], g["actor_id_u16"]
            if d.shape != a.shape or d.shape[0] != T or d.dtype != np.uint16 or a.dtype != np.uint16:
                out["problems"].append(f"{cam}: depth {d.shape}/{d.dtype} ids {a.shape}/{a.dtype} T {T}")
                continue
            for name, shape in (("intrinsic_cv", (T, 3, 3)), ("extrinsic_cv", (T, 3, 4)), ("cam2world_gl", (T, 4, 4))):
                if g[name].shape != shape:
                    out["problems"].append(f"{cam}/{name} shape {g[name].shape} != {shape}")
            cam_stat = dict(valid=[], depth=[], table_dz=[], table_px=0)
            for k in sorted({0, T // 2, T - 1}):
                depth, ids = d[k], a[k]
                valid = depth > 0
                K, E, M = g["intrinsic_cv"][k], g["extrinsic_cv"][k], g["cam2world_gl"][k]
                cam_stat["valid"].append(float(valid.mean()))
                if valid.any():
                    cam_stat["depth"].append([int(depth[valid].min()), int(np.median(depth[valid])), int(depth[valid].max())])
                seen = set(int(x) for x in np.unique(ids))
                out["unknown_ids"] |= {i for i in seen if i and i not in by_id}
                for i in seen:
                    kind = by_id.get(i, {}).get("kind", "none" if i == 0 else "unknown")
                    kinds[kind] = kinds.get(kind, 0) + int((ids == i).sum())
                m = np.isin(ids, table_ids) & valid
                if m.sum() >= 50:
                    c, w = unproject(depth, m, K, E)
                    if top is not None:
                        dz = (np.median(w[:, 2]) - top) * 1000
                        near = float((np.abs(w[:, 2] - top) < 0.005).mean())
                        cam_stat["table_dz"].append([round(float(dz), 2), round(near, 3)])
                        out["table_dz_mm"].append(float(dz))
                    cam_stat["table_px"] += int(m.sum())
                    out["gl_diff_mm"].append(float(np.abs(via_gl(c, M) - w).max() * 1000))
                for si, slot in enumerate(slots):
                    oid = [i for i, r in by_id.items() if r.get("kind") == "task_object" and slot in (r.get("slots") or [])]
                    m = np.isin(ids, oid) & valid
                    if oid and m.sum() >= 20 and np.all(np.isfinite(pose7[k, si, :3])):
                        _, w = unproject(depth, m, K, E)
                        out["obj"].append(dict(cam=cam, frame=k, slot=slot, px=int(m.sum()),
                                               dist_mm=round(float(np.linalg.norm(np.median(w, axis=0) - pose7[k, si, :3]) * 1000), 1)))
            if first:
                print(f"SCHECK_CAM seed={rec['seed']} cam={cam} shape={list(d.shape)} valid_frac={[round(x, 3) for x in cam_stat['valid']]} "
                      f"depth_mm_min_med_max={cam_stat['depth']} table_dz_mm_and_share_within_5mm={cam_stat['table_dz']} table_px={cam_stat['table_px']} table_top_m={top}", flush=True)
        out["kinds"] = kinds
        out["step"] = [int(steps[0]), int(steps[-1]), sorted(set(int(x) for x in np.diff(steps)))[:6]] if T > 1 else None
        out["joint_keys"] = sorted(k for k in f["joint"].keys()) + [f"{s}/{k}" for s in ("left", "right") if s in f["joint"] for k in f["joint"][s].keys()]
        out["attrs"] = {k: (str(f.attrs[k])[:80]) for k in ("format", "robotwin_tree", "fix_profile_sha256", "save_freq", "sim_timestep") if k in f.attrs}
        rec_fix = f.attrs.get("mp_fixes_record")
        out["fix_record"] = str(rec_fix)[:300] if rec_fix is not None else None
    hp = os.path.join(carry, rec["hdf5"])
    try:
        with h5py.File(hp, "r") as h:
            top = sorted(h.keys())
            n = None
            for grp in ("state", "action", "joint_action"):
                if grp in h and isinstance(h[grp], h5py.Group):
                    ds = [h[grp][k] for k in sorted(h[grp].keys()) if isinstance(h[grp][k], h5py.Dataset)]
                    if ds:
                        n = int(ds[0].shape[0]); break
            out["official"] = dict(top=top, rows=n)
            if n is not None and n != T - 1:
                out["problems"].append(f"official HDF5 rows {n} != T-1 {T - 1}")
    except OSError as e:
        out["problems"].append(f"official HDF5 unreadable: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carry")
    ap.add_argument("--max-episodes", type=int, default=6)
    ap.add_argument("--robotwin-root", help="RoboTwin tree to read the table settings from (all episodes)")
    ap.add_argument("--trees-dir", help="dir of RoboTwin checkouts; per episode the one whose HEAD^{tree} is the sidecar's robotwin_tree")
    a = ap.parse_args()
    recs = []
    sd = os.path.join(a.carry, "seeds")
    for x in sorted(os.listdir(sd), key=lambda s: int(s[:-5]) if s[:-5].isdigit() else 0):
        if x.endswith(".json"):
            r = json.load(open(os.path.join(sd, x)))
            if r.get("status") == "kept" and r.get("sidecar_path"):
                recs.append(r)
    eps, bad = [], 0
    for n, r in enumerate(recs[: a.max_episodes]):
        try:
            e = check_episode(a.carry, r, first=(n == 0), root=a.robotwin_root, trees_dir=a.trees_dir)
        except Exception as ex:  # report and go on
            print(f"SCHECK_EP seed={r['seed']} ok=0 error={type(ex).__name__}: {str(ex)[:300]}", flush=True)
            bad += 1
            continue
        tz = e["table_dz_mm"]; gd = e["gl_diff_mm"]; tb = e["table"]
        if tz and not tb["rand"] and max(abs(x) for x in tz) > 10:
            e["problems"].append(f"table z off by up to {max(abs(x) for x in tz):.1f} mm")
        elif tz and tb["rand"] and (max(tz) > 10 or min(tz) < -tb["rand"] * 1000 - 10):
            e["problems"].append(f"table z outside [-{tb['rand'] * 1000:.0f}-10, 10] mm: {min(tz):.1f}..{max(tz):.1f}")
        if gd and max(gd) > 1:
            e["problems"].append(f"extrinsic_cv and cam2world_gl disagree by up to {max(gd):.2f} mm")
        if not tz:
            e["problems"].append("no table pixels to check")
        od = sorted(e["obj"], key=lambda o: -o["dist_mm"])
        ok = not e["problems"]
        bad += 0 if ok else 1
        print(f"SCHECK_EP seed={e['seed']} ok={int(ok)} frames={e['frames']} cameras={','.join(e['cameras'])} "
              f"table_dz_mm_min_max={[round(min(tz), 2), round(max(tz), 2)] if tz else None} gl_vs_cv_max_mm={round(max(gd), 4) if gd else None} "
              f"obj_dist_mm_max={od[0] if od else None} obj_checks={len(od)} obj_dist_mm_median={round(float(np.median([o['dist_mm'] for o in od])), 1) if od else None} "
              f"unknown_ids={sorted(e['unknown_ids'])[:20]} px_by_kind={json.dumps(e['kinds'], sort_keys=True)} sim_step_first_last_gaps={e['step']} "
              f"official={json.dumps(e.get('official'))} attrs={json.dumps(e['attrs'])} problems={e['problems']} "
              f"table_top_m={tb['top']} table_rand_m={tb['rand']} table_src={tb['src']} table_builtin_diff={tb['builtin_diff']}", flush=True)
        if n == 0:
            print(f"SCHECK_FIRST seed={e['seed']} joint_keys={e['joint_keys']} fix_record={e['fix_record']}", flush=True)
        eps.append(e)
    print(f"SCHECK_SUMMARY carry={a.carry} kept_with_sidecar={len(recs)} checked={len(eps)} failed={bad} ok={int(bad == 0 and len(eps) > 0)}", flush=True)
    return 0 if bad == 0 and eps else 1


if __name__ == "__main__":
    sys.exit(main())
