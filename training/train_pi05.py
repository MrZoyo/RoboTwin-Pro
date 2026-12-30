"""Validate the public training inputs. Only --run starts the upstream trainer."""

import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys

from convert import REPO, XPL, Refused, check_xpl, dataset_snapshot, media_snapshot, sha256


# Reuse the pinned model and three-camera mapping. Replace the dataset, assets,
# initial weights, checkpoint path and schedule for the ALOHA task suite.
BASE = "pi05_base_aloha_full_sim_arx-x5_seed_0"
TOKENIZER_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def verified_dataset(build):
    root = build / "datasets" / REPO
    receipts = build / "receipts"
    record = json.loads((receipts / "verification.json").read_text())
    if record["verdict"]["ok"] is not True:
        raise Refused("Dataset verification failed")
    episodes = receipts / "episodes.json"
    if record["episodes_sha256"] != sha256(episodes):
        raise Refused("Episode receipt changed")
    if record["snapshot"] != dataset_snapshot(root) or record["media_snapshot"] != media_snapshot(root):
        raise Refused("Dataset changed after verification")
    return record


def recipe(seed):
    return dict(
        seed=seed,
        batch_size=256,
        fsdp_devices=8,
        num_train_steps=30_000,
        ema_decay=0.99,
        save_interval=1000,
        keep_period=10_000,
        overwrite=False,
        resume=False,
        wandb_enabled=False,
    )


def configure(a, upstream):
    from openpi.training import config, optimizer, weight_loaders
    from lerobot.utils.constants import HF_LEROBOT_HOME

    if not Path(config.__file__).resolve().is_relative_to(upstream / "src"):
        raise Refused("Load the openpi checkout bundled with XPolicyLab")
    if Path(HF_LEROBOT_HOME).resolve() != a.build / "datasets":
        raise Refused("LeRobot dataset root mismatch")
    base = config.get_config(BASE)
    if (
        not base.model.pi05
        or base.model.action_horizon != 50
        or base.model.action_dim != 32
        or not base.data.base_config.prompt_from_task
    ):
        raise Refused("Unexpected upstream model or prompt mapping")
    data = dataclasses.replace(
        base.data,
        repo_id=REPO,
        adapt_to_pi=False,
        use_delta_joint_actions=True,
        assets=config.AssetsConfig(assets_dir=str(a.assets), asset_id=REPO),
    )
    return dataclasses.replace(
        base,
        data=data,
        name="robotwin_pro_pi05",
        exp_name=f"seed-{a.seed}",
        weight_loader=weight_loaders.CheckpointWeightLoader(str(a.params)),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30_000, decay_lr=2.5e-6
        ),
        optimizer=optimizer.AdamW(),
        checkpoint_dir_override=str(a.out / "checkpoints"),
        **recipe(a.seed),
    )


def check_reader(cfg, create_dataset):
    """Read both ends of a real dataset using the same API and video backend as training."""
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data.repo_id != REPO or data.norm_stats is None:
        raise Refused("Missing training normalization or unexpected dataset")
    dataset = create_dataset(data, cfg.model.action_horizon, cfg.model)
    if not len(dataset):
        raise Refused("Training dataset is empty")
    for index in (0, len(dataset) - 1):
        sample = dataset[index]
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            image = sample[f"observation.images.{camera}"]
            if tuple(image.shape) != (3, 240, 320):
                raise Refused(f"Invalid frame at row {index} for {camera}: {image.shape}")
        if tuple(sample["action"].shape) != (50, 14) or not str(sample["prompt"]).strip():
            raise Refused(f"Invalid action window or prompt at row {index}")
    return {"video_backend": data.video_backend, "rows": len(dataset), "frames_checked": 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rt", "build", "params", "assets", "cache", "out"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-reader", action="store_true", help="Decode the first and last samples with openpi"
    )
    mode.add_argument("--run", action="store_true", help="Invoke XPolicyLab on eight GPUs")
    a = parser.parse_args()
    check_xpl(a.rt)
    if a.out.exists():
        raise Refused("Choose a fresh training directory")
    record = verified_dataset(a.build)
    norm = a.assets / REPO / "norm_stats.json"
    tokenizer = a.cache / "big_vision" / "paligemma_tokenizer.model"
    if sha256(tokenizer) != TOKENIZER_SHA:
        raise Refused("Unexpected tokenizer")
    norm_stats = json.loads(norm.read_text())["norm_stats"]
    for field in ("state", "actions"):
        if any(len(norm_stats[field][k]) != 14 for k in ("mean", "std", "q01", "q99")):
            raise Refused(f"Expected 14-dimensional {field} statistics")
    upstream = a.rt / "XPolicyLab/policy/Pi_05/openpi"
    entry = upstream / "scripts/train.py"
    if not entry.is_file():
        raise Refused("Missing XPolicyLab openpi trainer")
    provenance = {
        "dataset": record["snapshot"],
        "media": record["media_snapshot"],
        "xpolicylab": XPL,
        "dataset_id": REPO,
        "recipe": recipe(a.seed),
        "norm_sha256": sha256(norm),
        "tokenizer_sha256": TOKENIZER_SHA,
        "params_metadata_sha256": sha256(a.params / "_METADATA"),
        "trainer_sha256": sha256(entry),
        "adapter_sha256": sha256(Path(__file__)),
    }
    print(json.dumps(provenance, indent=2))
    if not a.run and not a.check_reader:
        print("Static inputs checked. No training started.")
        return
    os.environ.update(
        HF_LEROBOT_HOME=str(a.build / "datasets"),
        OPENPI_DATA_HOME=str(a.cache),
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
    )
    sys.path[:0] = [str(upstream / "src"), str(upstream / "packages/openpi-client/src")]
    cfg = configure(a, upstream)
    from openpi.training.data_loader import create_torch_dataset

    provenance["reader"] = check_reader(cfg, create_torch_dataset)
    print(json.dumps(provenance["reader"], indent=2))
    if a.check_reader:
        return
    import jax

    devices = jax.devices()
    if len(devices) != 8 or any(d.platform != "gpu" for d in devices):
        raise Refused("Expected exactly eight GPUs")
    spec = importlib.util.spec_from_file_location("robotwin_pro_train", entry)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    trainer.main(cfg)
    last = cfg.checkpoint_dir / "29999"
    if (
        not (last / "params/_METADATA").is_file()
        or not (last / "assets" / REPO / "norm_stats.json").is_file()
    ):
        raise Refused("Missing final checkpoint or normalization assets")


if __name__ == "__main__":
    main()
