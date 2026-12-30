"""Verify LeRobot rows, prompts and videos against the collected HDF5 episodes."""

import argparse
import glob
import hashlib
import json
import os
import sys
import time

STATE_KEYS = (
    "left_arm_joint_states",
    "left_ee_joint_states",
    "right_arm_joint_states",
    "right_ee_joint_states",
)
CAMS = {
    "observation.images.cam_high": "cam_head",
    "observation.images.cam_left_wrist": "cam_left_wrist",
    "observation.images.cam_right_wrist": "cam_right_wrist",
}


def say(line):
    print(line[:3000], flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- pure logic (standard library; selftest covers it)


def check_receipt_order(episodes):
    """Errors of the receipt itself: indices 0..N-1, tasks by name, seeds ascending within a task, equal counts."""
    errs = []
    if [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        errs.append("receipt episode_index is not 0..N-1")
    keys = [(e["task"], e["seed"]) for e in episodes]
    if keys != sorted(keys):
        errs.append("receipt is not ordered by (task, seed)")
    if len(set(keys)) != len(keys):
        errs.append("receipt has duplicate (task, seed)")
    counts = {}
    for t, _ in keys:
        counts[t] = counts.get(t, 0) + 1
    if len(set(counts.values())) > 1:
        errs.append(f"unequal episodes per task: {counts}")
    return errs, counts


def frame_layout_errors(ts_list, fps, tol=None):
    """Errors of one decoded video file: frame k must sit at k / fps (no gap, duplicate or reordering)."""
    tol = 0.25 / fps if tol is None else tol
    errs = []
    for k, ts in enumerate(ts_list):
        if abs(ts - k / fps) > tol:
            errs.append(f"frame {k} at t={ts:.4f}s, expected {k / fps:.4f}s")
            break
    return errs


def frames_in_window(ts_list, t_from, t_to, fps):
    """Number of decoded frames whose timestamp lies in [t_from, t_to) (half-frame tolerance at both ends)."""
    lo, hi = t_from - 0.5 / fps, t_to - 0.5 / fps
    return sum(1 for t in ts_list if lo <= t < hi)


def sample_rows(length):
    return sorted({0, length // 2, length - 1}) if length > 0 else []


def psnr(a, b):
    import numpy as np

    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if m == 0 else float(10 * np.log10(255.0**2 / m))


def hdf5_episode(path, rows_for_images=None):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        s = np.concatenate(
            [
                np.asarray(f["state/" + k][()], dtype=np.float32).reshape(len(f["state/" + k]), -1)
                for k in STATE_KEYS
            ],
            1,
        )
        a = np.concatenate(
            [
                np.asarray(f["action/" + k][()], dtype=np.float32).reshape(len(f["action/" + k]), -1)
                for k in STATE_KEYS
            ],
            1,
        )
        raw = f["instructions"][()]
        ins = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        imgs = {}
        if rows_for_images:
            for cam, src in CAMS.items():
                imgs[cam] = {r: f[f"vision/{src}/colors"][r] for r in rows_for_images}
    return s, a, ins, imgs


def meta_episodes(root):
    import pandas as pd

    files = sorted(glob.glob(os.path.join(root, "meta/episodes/*/*.parquet")))
    return pd.concat([pd.read_parquet(p) for p in files]).sort_values("episode_index").reset_index(drop=True)


def data_frames(root, columns):
    import pandas as pd

    files = sorted(glob.glob(os.path.join(root, "data/*/*.parquet")))
    return pd.concat([pd.read_parquet(p, columns=columns) for p in files]).reset_index(drop=True)


def tasks_table(root):
    import pandas as pd

    t = pd.read_parquet(os.path.join(root, "meta/tasks.parquet"))
    if "task" in t.columns:
        return {int(i): str(s) for i, s in zip(t["task_index"], t["task"])}
    return {int(i): str(s) for s, i in zip(t.index, t["task_index"])}


def decode_file(job):
    """(cam, path, [ts...], {global frame index: rgb} for the wanted indices, torchcodec num_frames or error)."""
    import av

    cam, path, want = job
    ts, keep = [], {}
    with av.open(path) as c:
        st = c.streams.video[0]
        for fr in c.decode(st):
            k = len(ts)
            ts.append(float(fr.pts * st.time_base))
            if k in want:
                keep[k] = fr.to_ndarray(format="rgb24")
    try:
        from torchcodec.decoders import VideoDecoder

        tc = int(VideoDecoder(path).metadata.num_frames)
    except Exception as e:
        tc = f"unavailable ({type(e).__name__}: {str(e)[:80]})"
    return cam, path, ts, keep, tc


def tail_class(pos, nf):
    return "inside" if pos < nf else "clamped" if pos == nf else "beyond"


def video_jobs(root, meta, fps, want_samples):
    """[(cam, path, wanted global frame indices)] and {(cam, path): [episode indices]} of one dataset."""
    per_file, jobs = {}, []
    for cam in CAMS:
        for i in range(len(meta)):
            m = meta.iloc[i]
            p = os.path.join(
                root,
                f"videos/{cam}/chunk-{int(m[f'videos/{cam}/chunk_index']):03d}/file-{int(m[f'videos/{cam}/file_index']):03d}.mp4",
            )
            per_file.setdefault((cam, p), []).append(i)
    for (cam, p), idxs in per_file.items():
        want = set()
        if want_samples:
            for i in idxs:
                start = round(float(meta.iloc[i][f"videos/{cam}/from_timestamp"]) * fps)
                want |= {start + r for r in sample_rows(int(meta.iloc[i].length))}
        jobs.append((cam, p, want))
    return jobs, per_file


def main():
    from pathlib import Path
    from convert import REPO, dataset_snapshot, check_xpl, media_snapshot

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--rt", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--psnr-warn", type=float, default=30)
    a = ap.parse_args()
    a.rt = str(a.rt.resolve())
    check_xpl(a.rt)
    a.dataset = str(a.build / "datasets" / REPO)
    a.episodes = a.build / "receipts" / "episodes.json"
    a.out = str(a.build / "receipts" / "verification.json")
    if not json.loads((a.build / "receipts" / "build.json").read_text())["ok"]:
        ap.error("Build did not pass")
    import numpy as np

    t0 = time.time()
    res, req, warn = {}, [], []
    root = a.dataset
    eps = json.loads(a.episodes.read_text())["episodes"]
    info = json.loads((Path(root) / "meta/info.json").read_text())
    rows_total = sum(e["rows"] for e in eps)
    f = info
    features = info["features"]
    if (
        not eps
        or info["codebase_version"] != "v3.0"
        or info["robot_type"] != "unified_robot"
        or info["fps"] != 15
        or info["total_episodes"] != len(eps)
        or any(
            features[k]["shape"] != [14] or features[k]["dtype"] != "float32"
            for k in ("observation.state", "action")
        )
        or any(features[k]["dtype"] != "video" or features[k]["shape"] != [3, 240, 320] for k in CAMS)
    ):
        req.append("features")
    fps = info.get("fps") or 15

    # ---- order
    errs, counts = check_receipt_order(eps)
    meta = meta_episodes(root)
    if len(meta) != len(eps):
        errs.append(f"meta has {len(meta)} episodes, receipt {len(eps)}")
    for i, e in enumerate(eps[: len(meta)]):
        m = meta.iloc[i]
        if (
            int(m.episode_index) != i
            or int(m.length) != e["rows"]
            or [str(x) for x in m.tasks] != [e["prompt"]]
        ):
            errs.append(
                f"meta episode {i} (length {int(m.length)}, tasks {list(m.tasks)}) != receipt ({e['rows']}, {e['prompt']!r})"
            )
            if len(errs) > 10:
                break
    res["order"] = dict(per_task=counts, errors=errs[:20])
    if errs:
        req.append("order")
    say(f"FTCHECK order per_task={json.dumps(counts)} errors={len(errs)} first={errs[:3]}")

    # ---- data: parquet vs HDF5, prompts, source unchanged
    df = data_frames(
        root,
        ["observation.state", "action", "episode_index", "frame_index", "timestamp", "task_index", "index"],
    )
    oerr = []
    if list(df["index"]) != list(range(len(df))):
        oerr.append("data index column is not 0..N-1 in file order")
    if list(df["episode_index"]) != sorted(df["episode_index"]):
        oerr.append("data rows are not in episode order")
    fr_, to_ = [int(x) for x in meta["dataset_from_index"]], [int(x) for x in meta["dataset_to_index"]]
    if (
        not fr_
        or fr_[0] != 0
        or to_[-1] != len(df)
        or any(fr_[k + 1] != to_[k] for k in range(len(fr_) - 1))
        or any(int(meta.iloc[k].length) != to_[k] - fr_[k] for k in range(len(fr_)))
    ):
        oerr.append("meta dataset_from_index/to_index not contiguous 0..N or != length")
    res["order"]["index_errors"] = oerr
    if oerr:
        req.append("order_index")
    say(f"FTCHECK order_index errors={oerr}")
    tasks = tasks_table(root)
    groups = {int(k): g.sort_values("frame_index") for k, g in df.groupby("episode_index")}
    if f["total_frames"] != rows_total or len(df) != rows_total:
        req.append("frames_total")
        say(f"FTCHECK frames_total info={f['total_frames']} parquet_rows={len(df)} receipt_rows={rows_total}")
    derr, twarn, samples, epdata = [], 0, {}, {}
    for e in eps:
        i = e["episode_index"]
        g = groups.get(i)
        if g is None:
            derr.append(f"episode {i}: no rows")
            continue
        if sha256(e["hdf5"]) != e["hdf5_sha256"]:
            derr.append(f"episode {i}: {e['hdf5']} changed since the build")
        L = len(g)
        rows = sample_rows(L)
        s, act, ins, imgs = hdf5_episode(e["hdf5"], rows)
        samples[i] = imgs
        if list(g.frame_index) != list(range(L)):
            derr.append(f"episode {i}: frame_index not 0..{L - 1}")
        ti = sorted(set(int(x) for x in g.task_index))
        text = tasks.get(ti[0]) if len(ti) == 1 else None
        if text != e["prompt"]:
            derr.append(f"episode {i}: task_index {ti} -> {text!r} != receipt prompt {e['prompt']!r}")
        if e["prompt"] not in ins:
            derr.append(f"episode {i}: prompt not among the HDF5 instructions")
        ps = np.stack(g["observation.state"].values).astype(np.float32)
        pa = np.stack(g["action"].values).astype(np.float32)
        if ps.shape != s.shape or ps.tobytes() != s.tobytes():
            derr.append(f"episode {i}: observation.state != HDF5 state ({ps.shape} vs {s.shape})")
        if pa.shape != act.shape or pa.tobytes() != act.tobytes():
            derr.append(f"episode {i}: action != HDF5 action ({pa.shape} vs {act.shape})")
        if not np.allclose(np.asarray(g.timestamp, dtype=np.float64), np.arange(L) / fps, atol=1e-4):
            twarn += 1
        epdata[i] = dict(last_ts=float(g.timestamp.iloc[-1]))
    res["data"] = dict(episodes_checked=len(eps), errors=derr[:30], timestamp_mismatch_episodes=twarn)
    if derr:
        req.append("data")
    if twarn:
        req.append("timestamp")
    say(
        f"FTCHECK data episodes={len(eps)} errors={len(derr)} first={derr[:3]} timestamp_mismatch_episodes={twarn}"
    )

    # ---- video: every file decoded completely
    jobs, per_file = video_jobs(root, meta, fps, True)
    from concurrent.futures import ProcessPoolExecutor

    verr, vfiles, psn, nframes = [], [], {cam: [] for cam in CAMS}, {}
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for cam, p, ts, keep, tc in ex.map(decode_file, jobs):
            nframes[p] = tc if isinstance(tc, int) else len(ts)
            idxs = per_file[(cam, p)]
            lay = frame_layout_errors(ts, fps)
            span = sum(int(meta.iloc[i].length) for i in idxs)
            vfiles.append(
                dict(cam=cam, file=os.path.relpath(p, root), decoded=len(ts), rows=span, torchcodec=tc)
            )
            if lay:
                verr.append(f"{os.path.relpath(p, root)}: {lay[0]}")
            if len(ts) != span:
                verr.append(
                    f"{os.path.relpath(p, root)}: decoded {len(ts)} frames, its episodes have {span} rows"
                )
            if isinstance(tc, int) and tc != len(ts):
                verr.append(f"{os.path.relpath(p, root)}: torchcodec num_frames {tc} != decoded {len(ts)}")
            for i in idxs:
                m = meta.iloc[i]
                L = int(m.length)
                t_from, t_to = (
                    float(m[f"videos/{cam}/from_timestamp"]),
                    float(m[f"videos/{cam}/to_timestamp"]),
                )
                n = frames_in_window(ts, t_from, t_to, fps)
                if i in epdata:
                    epdata[i].setdefault("vfile", {})[cam] = (p, t_from)
                if n != L:
                    verr.append(f"episode {i} {cam}: {n} frames in [{t_from:.3f}, {t_to:.3f}), rows {L}")
                start = round(t_from * fps)
                for r in sample_rows(L):
                    got = keep.get(start + r)
                    src = samples.get(i, {}).get(cam, {}).get(r)
                    if got is None or src is None:
                        verr.append(f"episode {i} {cam}: frame {r} not decoded")
                        continue
                    psn[cam].append(psnr(got, decode_source(a.rt, src, got.shape)))
    tc_avail = any(isinstance(x["torchcodec"], int) for x in vfiles)
    res["video"] = dict(files=vfiles, errors=verr[:30], torchcodec_available=tc_avail)
    if verr:
        req.append("video")
    if not tc_avail:
        warn.append("torchcodec_unavailable")
    say(
        f"FTCHECK video files={len(vfiles)} decoded={sum(x['decoded'] for x in vfiles)} rows={sum(x['rows'] for x in vfiles)} "
        f"torchcodec={tc_avail} errors={len(verr)} first={verr[:3]}"
    )

    # ---- tail: the last row's video query of every episode and camera (nearest video frame)
    tcounts, tlist = {"inside": 0, "clamped": 0, "beyond": 0}, []
    for i, o in sorted(epdata.items()):
        for cam in CAMS:
            p, t_from = o.get("vfile", {}).get(cam, (None, None))
            if p is None:
                tcounts["beyond"] += 1
                tlist.append([i, cam.rsplit(".", 1)[-1], "no video file"])
                continue
            pos, nf = round((t_from + o["last_ts"]) * fps), nframes[p]
            k = tail_class(pos, nf)
            tcounts[k] += 1
            if k != "inside":
                tlist.append([i, cam.rsplit(".", 1)[-1], k, pos, nf])
    res["tail"] = dict(queries=sum(tcounts.values()), counts=tcounts, not_inside=tlist[:50])
    if tcounts["beyond"]:
        req.append("tail")
    if tcounts["clamped"]:
        req.append("tail_out_of_bounds")
    say(f"FTCHECK tail queries={sum(tcounts.values())} counts={json.dumps(tcounts)} not_inside={tlist[:10]}")

    # ---- images
    im = {}
    for cam, v in psn.items():
        if v:
            im[cam] = dict(
                n=len(v), min=round(min(v), 2), median=round(float(np.median(v)), 2), max=round(max(v), 2)
            )
            if min(v) < a.psnr_warn:
                warn.append(f"psnr_low:{cam}:{min(v):.1f}")
    res["images"] = im
    say(f"FTCHECK images psnr_db {json.dumps(im)}")

    res["snapshot"] = dataset_snapshot(root)
    res["media_snapshot"] = media_snapshot(root)
    res["episodes_sha256"] = sha256(a.episodes)
    res["verdict"] = dict(required_failed=req, warnings=warn, ok=not req, seconds=round(time.time() - t0, 1))
    with open(a.out + ".tmp", "w") as fo:
        json.dump(res, fo, indent=1, default=str, ensure_ascii=False)
    os.replace(a.out + ".tmp", a.out)
    say(
        f"FTCHECK_SUMMARY ok={not req} required_failed={req} warnings={warn} seconds={res['verdict']['seconds']} out={a.out}"
    )
    return 0 if not req else 1


_DECODE = {}


def decode_source(rt, bits, shape):
    """The source frame as the converter sees it: decode_image_bit, then cv2 INTER_LINEAR if the size differs."""
    if "f" not in _DECODE:
        if rt not in sys.path:
            sys.path.insert(0, rt)
        from XPolicyLab.utils.process_data import decode_image_bit

        _DECODE["f"] = decode_image_bit
    import numpy as np

    img = np.asarray(_DECODE["f"](np.asarray([bits])))[0].astype(np.uint8)
    if img.shape[:2] != shape[:2]:
        import cv2

        img = cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return img


if __name__ == "__main__":
    sys.exit(main())
