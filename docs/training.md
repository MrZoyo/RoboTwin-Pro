# Collect demonstrations and train π0.5

For evaluation alone, use the [frozen cases and an existing policy](runtime.md).
For new training, prepare the simulator, cuRobo overlay, XPolicyLab policy environment
and tokenizer from that guide. Keep the same shell and paths. Use the source checkout,
as the training tools live outside the Python package.

## What data do I need?

Start with the [upstream simulator assets](runtime.md#fetch-and-verify-the-simulator-inputs).
The repository includes the [evaluation lists](../src/robotwin_pro/precheck).
Use the collection script below to generate training trajectories with separate seeds.

| Data | Contents | Use |
| --- | --- | --- |
| [Bundled evaluation cases](protocol.md#which-trials-count) | 50 fixed cases per task, with seeds, prompts and scene metadata | Evaluate a policy. Keep these seeds out of training. |
| Demonstrations you collect below | Target of 50 successful `demo_clean` episodes per task, 2,500 across all 50 tasks | Train a policy on the three RGB views, states, actions and prompts after conversion. |

This recipe uses `corrected.v6` on the 42-patch tree for all tasks.
The [seven Plus perturbations](protocol.md#how-to-compare-two-runs) are evaluation conditions.

The public training adapter uses XPolicyLab's bundled openpi and still needs an end-to-end GPU run.
A new dataset, checkpoint or renderer needs its own evaluation.

## Collect on NVIDIA

Training starts at seed 0. Evaluation starts at 100000. Each group of ten consecutive
seeds runs in a fresh process, since a previous planning attempt can affect the next one.
Only demonstrations that pass both planning and replay qualify.

```bash
cd "$PRO"
PACKAGE="$PRO/src/robotwin_pro"
export MP_ROBOTWIN_FIX_PROFILE="$PACKAGE/profiles/corrected.v6.json"
DATA="$WORK/demonstrations"
bash training/collect.sh "$DATA" stamp_seal
```

The [collection wrapper](../training/collect.sh) targets 50 retained demonstrations with
a budget of 200 seeds per task. It runs one worker at a time and checks all 50 depth and
object ID sidecars. Keep the task directory, including failures, for provenance.
After an interruption rerun the same command with the same inputs once all previous
workers have exited. Uncommitted shards move to the task's `stale/` directory.
A short collection fails the checks. Investigate it before increasing the seed budget.

To complete all 50 tasks, run the following loop in an allocated GPU environment.
The first command above already collected `stamp_seal`.

```bash
for file in "$PACKAGE"/precheck/*/list.json; do
    task=$(basename "$(dirname "$file")")
    [[ "$task" == stamp_seal ]] && continue
    bash training/collect.sh "$DATA" "$task"
done
```

## Convert to LeRobot v3

Use the Python 3.11 policy environment with LeRobot 0.4.4, pandas, pyarrow, h5py,
OpenCV, PyYAML and PyAV built with libsvtav1. Conversion runs locally on CPU.
Use a fresh output directory and keep it separate from the simulator.
The [converter](../training/convert.py) checks the selected seed sets, shard completion,
source file sizes and SHA-256 digests before invoking the pinned
[XPolicyLab converter](https://github.com/XPolicyLab/XPolicyLab/blob/fa431ecd893ee706883e64fe5fe1464ec8cd928d/scripts/transform_lerobot_v30_format.py).
It stages symlinks, sets a dedicated LeRobot home and increases the streaming queue
to prevent dropped frames. Each episode's prompt is a deterministic selection from its
own instructions using the task name, collection seed and prompt seed 0.

```bash
BUILD="$WORK/lerobot-build"
"$POLICY_PYTHON" -c 'import av, h5py, cv2, pandas, pyarrow, yaml; assert "libsvtav1" in av.codecs_available'
"$POLICY_PYTHON" training/convert.py plan --out "$WORK/plan.json" "$DATA"/*
"$POLICY_PYTHON" training/convert.py build --plan "$WORK/plan.json" --rt "$TREE" --out "$BUILD"
"$POLICY_PYTHON" training/check.py --build "$BUILD" --rt "$TREE"
```

For the full suite expect **2,500 episodes across 50 tasks**. Check the printed counts.
A smaller demonstration set produces a separate experiment. The [verifier](../training/check.py)
compares state and action arrays against source HDF5, verifies prompts and timestamps,
decodes the three AV1 streams, and checks that every episode ends within its video.
The resulting dataset contains head and wrist RGB at 240 × 320, a 15 fps metadata rate and
14-dimensional vectors ordered as six left joints, left gripper, six right joints and right
gripper. The training input excludes depth and IDs. Keep `receipts/verification.json`
with the dataset. The training script rechecks hashes before loading it.

## Fine-tune from local base weights

Stage the π0.5 base parameters
locally at `$WORK/weights/pi05_base/params`. The public source is
`gs://openpi-assets/checkpoints/pi05_base/params`. Verify every shard against your
download manifest. For matching normalization use the upstream joint-action checkpoint
from [the policy setup](runtime.md#prepare-the-π05-policy). Only its statistics are read.

```bash
ASSETS="$WORK/weights/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999/assets"
TRAIN="$WORK/pi05-seed0"
args=(--rt "$TREE" --build "$BUILD" --params "$WORK/weights/pi05_base/params"
      --assets "$ASSETS" --cache "$OPENPI_DATA_HOME" --out "$TRAIN" --seed 0)
"$POLICY_PYTHON" training/train_pi05.py "${args[@]}"
```

This checks local inputs and prints the recipe. It does not initialize JAX or train.
For a second preflight, decode the first and last samples through the pinned openpi training reader.
This checks all three cameras, prompts, normalization and action windows without starting the trainer.
The upstream configuration defaults to PyAV. When using TorchCodec, verify that its matching FFmpeg
shared libraries are installed. A successful PyAV read alone cannot validate a different backend.

```bash
JAX_PLATFORMS=cpu "$POLICY_PYTHON" training/train_pi05.py "${args[@]}" --check-reader
```

Use a fresh output directory for each seed. To start training on **eight NVIDIA GPUs**
in a single allocation, explicitly add `--run`.

```bash
"$POLICY_PYTHON" training/train_pi05.py "${args[@]}" --run
export CKPT="$TRAIN/checkpoints" CKPT_KIND=own STEP=29999
bash examples/run_task.sh smoke stamp_seal baseline
```

The [adapter](../training/train_pi05.py) reuses the pinned three-camera input mapping and
[openpi trainer](https://github.com/XPolicyLab/XPolicyLab/blob/fa431ecd893ee706883e64fe5fe1464ec8cd928d/policy/Pi_05/openpi/scripts/train.py).
It uses 50-step chunks, joint deltas and absolute gripper targets, global batch 256
(32 per GPU), AdamW, 1,000 warm-up steps, a cosine schedule from 2.5e−5 to 2.5e−6,
30,000 updates and EMA 0.99. It writes training provenance to `inputs.json`.
Record the software lock and hardware alongside it. The parameter metadata digest
identifies structure only. Preserve the weight file digests separately.

## Inspect expert solvability independently

The following example screens one evaluation task on the GPU. Use a fresh directory.
It leaves the packaged case list untouched.

```bash
TASK=stamp_seal
SURVEY="$PACKAGE/native/survey.py"
OUT=$(mktemp -d "$WORK/survey-XXXXXXXX")
(
    cd "$TREE"
    common=(--task "$TASK" --out "$OUT" --config demo_clean --shard-size 10 --shard-base 100000 --job trial1)
    "$SIM_PYTHON" "$SURVEY" prepare --kind expert "${common[@]}"
    for shard in {0..9}; do
        "$SIM_PYTHON" "$SURVEY" expert "${common[@]}" --seeds 100000:100100 \
            --shard "$shard" --worker 0 --seed-timeout 400 --max-seconds 5000
    done
    "$SIM_PYTHON" "$SURVEY" report --task "$TASK" --out "$OUT"
)
python -I "$PACKAGE/harness/evlist_freeze.py" --survey-out "$OUT" --tasks "$TASK" --n 50 --out "$OUT/screen"
python -I "$PACKAGE/harness/evlist_assemble.py" --evaldet "$OUT" --out custom --source "screen=$TASK" --expect 1
```

If fewer than 50 valid demonstrations with instructions are available, extend the survey
by whole shards before freezing. Use `survey.py census` for scene inventory without planning.
A fresh screening has a distinct identity. Keep the bundled cases for comparisons across
all seven perturbations.
