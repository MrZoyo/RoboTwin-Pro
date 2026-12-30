"""Small tests of the demonstration export and training input checks."""

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "training" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c = script("convert")
check = script("check")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fixture_carry(root, name, seeds=(9, 1)):
    parent = root / name
    ident = {"task": name, "task_config": "demo_clean", "shard_size": 10, "shard_base": 0}
    save(parent / "identity.json", ident)
    manifest = {
        "identity": ident,
        "kept_seeds": sorted(seeds),
        "kept": len(seeds),
        "shards": {"decided": True, "dataset_seeds": sorted(seeds)},
        "robotwin_trees": [c.TREE],
        "fix_profile_sha256s": [c.PROFILE],
    }
    save(parent / "manifest.json", manifest)
    for seed in seeds:
        path = parent / "raw" / name / c.ENV_DIR / "data" / c.episode_name(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        record = {
            "seed": seed,
            "status": "kept",
            "frames_saved": 3,
            "hdf5": path.relative_to(parent).as_posix(),
            "hdf5_bytes": path.stat().st_size,
            "hdf5_sha256": c.sha256(path),
        }
        save(parent / "seeds" / f"{seed}.json", record)
    return parent


def test_order_and_stage(tmp_path):
    a = fixture_carry(tmp_path, "lift_pot")
    b = fixture_carry(tmp_path, "place_shoe")
    rows = c.make_plan([b, a], 2)["episodes"]
    assert [(r["task"], r["seed"], r["rows_expected"]) for r in rows] == [
        ("lift_pot", 1, 2),
        ("lift_pot", 9, 2),
        ("place_shoe", 1, 2),
        ("place_shoe", 9, 2),
    ]
    stage = c.make_stage(rows, tmp_path / "stage")
    files = c.official_discovery(stage, "demo_clean.*.aloha_agilex")
    assert [str(Path(p).resolve()) for p in files] == [r["hdf5"] for r in rows]
    assert check.check_receipt_order(rows)[0] == []
    with pytest.raises(c.Refused, match="exists"):
        c.make_stage(rows, tmp_path / "stage")
    with pytest.raises(c.Refused, match="duplicate"):
        c.make_plan([a, a], 2)
    Path(files[0]).write_bytes(b"changed")
    with pytest.raises(c.Refused, match="sha256"):
        c.make_plan([a], 2)


@pytest.mark.parametrize(
    "key, value",
    [
        ("shards", {"decided": False}),
        ("robotwin_trees", ["old"]),
        ("fix_profile_sha256s", ["old"]),
        ("kept_seeds", [9, 9]),
        ("kept", 1),
    ],
)
def test_bad_identity_or_selection(tmp_path, key, value):
    path = fixture_carry(tmp_path, "lift_pot")
    m = path / "manifest.json"
    save(m, {**c.read_json(m), key: value})
    with pytest.raises(c.Refused):
        c.make_plan([path], 2)


def test_train_eval_separation(tmp_path):
    path = fixture_carry(tmp_path, "lift_pot", (100000, 100001))
    with pytest.raises(c.Refused, match="evaluation range"):
        c.make_plan([path], 2)


def test_prompt_and_build_receipt(tmp_path):
    prompt = c.choose_prompt(["a", "b", "c"], "lift_pot", 0, 0)
    assert c.choose_prompt(["a", "b", "c"], "lift_pot", 0, 0) == prompt
    with pytest.raises(ValueError):
        c.choose_prompt([], "lift_pot", 0, 0)
    path = fixture_carry(tmp_path, "lift_pot", (0,))
    rows = c.make_plan([path], 1)["episodes"]
    source = rows[0]["hdf5"]
    log = [{"path": source, "ok": True}]
    chosen = {source: {"prompt": prompt}}
    meta = [{"episode_index": 0, "length": 2, "tasks": [prompt]}]
    assert not c.verify_build(rows, log, chosen, meta, 1, 2)[1]
    meta[0]["length"] = 1
    assert c.verify_build(rows, log, chosen, meta, 1, 2)[1]


def test_media_and_recipe(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "training"))
    train = script("train_pi05")
    cfg = train.recipe(0)
    assert cfg["batch_size"] == 256 and cfg["fsdp_devices"] == 8
    assert cfg["num_train_steps"] == 30_000 and not cfg["overwrite"]
    root = tmp_path / "datasets" / c.REPO
    for folder in ("meta", "data", "videos"):
        save(root / folder / "file", {"key": 1})
    receipt = tmp_path / "receipts" / "episodes.json"
    save(receipt, {})
    rec = dict(
        snapshot=c.dataset_snapshot(root),
        media_snapshot=c.media_snapshot(root),
        episodes_sha256=c.sha256(receipt),
        verdict={"ok": True},
    )
    save(receipt.parent / "verification.json", rec)
    assert train.verified_dataset(tmp_path) == rec
    save(root / "videos" / "file", {"key": 2})
    with pytest.raises(train.Refused, match="changed"):
        train.verified_dataset(tmp_path)


def test_timestamp_integrity():
    assert not check.frame_layout_errors([0, 1 / 15, 2 / 15], 15)
    assert check.frame_layout_errors([0, 1 / 15, 1 / 15], 15)
    assert check.frames_in_window([0, 1 / 15, 2 / 15], 0, 2 / 15, 15) == 2
    assert check.tail_class(9, 10) == "inside"
    assert check.tail_class(10, 10) != "inside"


def test_training_reader_checks_both_ends(monkeypatch):
    from types import SimpleNamespace as NS

    monkeypatch.syspath_prepend(str(ROOT / "training"))
    train = script("train_pi05")
    cfg = NS(
        data=NS(create=lambda *_: NS(repo_id=c.REPO, norm_stats={}, video_backend="pyav")),
        assets_dirs="assets",
        model=NS(action_horizon=50),
    )

    def row():
        return {
            **{
                "observation.images." + k: NS(shape=(3, 240, 320))
                for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
            "prompt": "Lift the pot",
            "action": NS(shape=(50, 14)),
        }

    rows = [row(), row()]
    assert train.check_reader(cfg, lambda *_: rows)["frames_checked"] == 6
    rows[-1]["observation.images.cam_right_wrist"].shape = (3, 20, 20)
    with pytest.raises(train.Refused, match="row 1"):
        train.check_reader(cfg, lambda *_: rows)
