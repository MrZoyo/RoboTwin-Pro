# Run one task on NVIDIA

Try the [synthetic report demo](../reports/README.md) without a simulator.
The following steps run a new experiment with native SAPIEN rendering and a local XPolicyLab π0.5 policy.
The public package includes the frozen cases. Obtain assets and a compatible checkpoint separately.
A different renderer, checkpoint or asset revision can change the outcome.

## Prepare a fresh workspace

Use Linux, Bash, Git, curl, GNU coreutils, uv, a C++ toolchain, CUDA with nvcc and NVIDIA graphics
libraries. The allocated GPU must support hardware ray tracing through Vulkan. Check `vulkaninfo --summary`
inside the actual runtime. If several drivers are installed, select the NVIDIA ICD with
`VK_ICD_FILENAMES`. Allow at least 30 GiB for simulator assets and additional space for the
checkpoint, builds, Python environments and logs.

Start at the **RoboTwin Pro source root** and keep the same Bash session throughout. Use three
isolated environments so that installing the policy cannot replace simulator libraries.

```bash
set -euo pipefail
PRO=$(pwd -P)
WORK=$(mktemp -d "$HOME/robotwin-run-XXXXXXXX")
export TREE="$WORK/RoboTwin" RUNS="$WORK/runs"
export SIM_PYTHON="$WORK/sim/bin/python" POLICY_PYTHON="$WORK/policy/bin/python"
export MP_CUROBO_OVERLAY="$WORK/overlay" OPENPI_DATA_HOME="$WORK/cache"
XPL="$TREE/XPolicyLab"
mkdir "$RUNS" "$WORK/downloads" "$WORK/assets" "$WORK/weights"
uv venv --python 3.11 "$WORK/control"
source "$WORK/control/bin/activate"
uv pip install --python "$WORK/control/bin/python" "$PRO"
robotwin-pro check
robotwin-pro cases stamp_seal
```

[Apply the RoboTwin patches](patches.md#apply-the-robotwin-patches) once to a fresh checkout at
`$TREE`. The base revision is `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`. Initialize the XPolicyLab
submodule at the committed revision. Avoid any install script that updates it to a branch tip.

```bash
git -C "$TREE" submodule update --init --recursive -- XPolicyLab
test "$(git -C "$XPL" rev-parse HEAD)" = fa431ecd893ee706883e64fe5fe1464ec8cd928d
test "$(git -C "$TREE" rev-parse 'HEAD^{tree}')" = e5607fc35615aa9bc5ccc02df0e52445025303e6
```

## Build the simulator environment

These steps follow the [pinned installer](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/scripts/_install.sh).
They target Python 3.10, SAPIEN 3.0.0b1, mplib 0.2.1, NumPy 1.26.4 and CUDA-enabled PyTorch 2.4.1.
Save the generated lock and compiler versions with the results. Adjust CUDA paths and GPU
architectures to the build host. Use a fresh environment for each build.

```bash
uv venv --python 3.10 "$WORK/sim"
cat > "$WORK/sim-extra.in" <<'DEPS'
torchvision==0.19.1
warp-lang==1.12.0
setuptools==69.5.1
setuptools_scm>=6.2
pybind11
networkx
numpy-quaternion
yourdfpy>=0.0.53
tqdm
wheel
importlib_resources
scikit-image
iopath
websockets>=14
pip
ninja
DEPS
uv pip compile --python "$SIM_PYTHON" --generate-hashes \
    "$TREE/scripts/requirements.txt" "$WORK/sim-extra.in" -o "$WORK/sim.lock"
uv pip sync --python "$SIM_PYTHON" --require-hashes "$WORK/sim.lock"
"$SIM_PYTHON" -c 'import torch; assert torch.version.cuda, "CUDA-enabled torch required"'
git clone --no-checkout https://github.com/facebookresearch/pytorch3d.git "$WORK/pytorch3d"
git -C "$WORK/pytorch3d" checkout --detach 75ebeeaea0908c5527e7b1e305fbc7681382db47
git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$WORK/curobo"
test "$(git -C "$WORK/curobo" rev-parse HEAD)" = d64c4b005459db10c5dd867d8b30a87d5bda9bdb
(
    export PATH="$WORK/sim/bin:$PATH" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST='8.0;8.6;8.9;9.0+PTX' MAX_JOBS=8
    "$SIM_PYTHON" -m pip install --no-deps --no-build-isolation -e "$XPL"
    "$SIM_PYTHON" -m pip install --no-deps --no-build-isolation "$WORK/pytorch3d"
    "$SIM_PYTHON" -m pip install --no-deps --no-build-isolation -e "$WORK/curobo"
)
```

Apply the two upstream loader and planner edits only in the new simulator environment. These are
simulation-specific changes. The planner edit removes one collision check from screw planning.

```bash
"$SIM_PYTHON" -I - <<'PY'
from pathlib import Path
import sys
import sysconfig

site = Path(sysconfig.get_path("purelib"))
if sys.prefix == sys.base_prefix or not site.resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("Expected an isolated virtual environment")
edits = [
    ("sapien/wrapper/urdf_loader.py", '"r") as', '"r", encoding="utf-8") as'),
    ("mplib/planner.py", "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
                        "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"),
]
for filename, before, after in edits:
    path = site / filename
    data = path.read_text()
    if before not in data:
        raise SystemExit(f"Unexpected or already changed file: {path}")
    # Replace the directory entry so a hard-linked package cache stays untouched.
    tmp = path.with_suffix(".py.new")
    with tmp.open("x") as stream:
        stream.write(data.replace(before, after))
    tmp.replace(path)
PY
```

[Build and verify the cuRobo overlay](patches.md#build-the-curobo-overlay) at `$MP_CUROBO_OVERLAY`
for the corrected profile. The base install and the overlay must use the same simulator interpreter.

## Fetch and verify the simulator inputs

Use [RoboTwin 2.0 revision 3dc3b798](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186).
Download once and transfer these files if the GPU machine is offline. Generate embodiment
configuration at the final paths. The upstream script writes YAML next to the templates.

```bash
REV=3dc3b798668feb99ac61cc9086d84cbcc3d79186
BASE="https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/$REV"
(
    cd "$WORK/downloads"
    for name in objects embodiments background_texture; do
        curl -fL --retry 3 -o "$name.zip" "$BASE/$name.zip"
    done
    sha256sum --check <<'HASHES'
6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27  objects.zip
85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789  embodiments.zip
54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070  background_texture.zip
HASHES
    for name in objects embodiments background_texture; do
        python3 -I -m zipfile -e "$name.zip" "$WORK/assets"
        test -d "$WORK/assets/$name"
        ln -sT "$WORK/assets/$name" "$TREE/assets/$name"
    done
)
(cd "$TREE" && "$SIM_PYTHON" scripts/update_embodiment_config_path.py)
test -f "$TREE/assets/objects/objaverse/list.json"
test -f "$TREE/assets/background_texture/unseen/999.png"
```

## Prepare the π0.5 policy

Use the openpi lock shipped with the pinned XPolicyLab submodule. The policy runs in Python 3.11
with JAX 0.5.3, Flax 0.10.2 and LeRobot 0.4.4. Install the two extra transport and data dependencies
while constraining the packages already resolved by that lock.

```bash
OPENPI="$XPL/policy/Pi_05/openpi"
uv venv --python 3.11 "$WORK/policy"
(cd "$OPENPI" && uv export --frozen --group lerobot --no-emit-project --no-emit-workspace \
    --format requirements-txt -o "$WORK/policy.txt")
uv pip sync --python "$POLICY_PYTHON" --require-hashes "$WORK/policy.txt"
uv pip freeze --python "$POLICY_PYTHON" > "$WORK/policy-pins.txt"
uv pip install --python "$POLICY_PYTHON" -c "$WORK/policy-pins.txt" 'msgpack-numpy>=0.4.8' 'h5py>=3.8'
uv pip install --python "$POLICY_PYTHON" --no-deps -e "$OPENPI" -e "$OPENPI/packages/openpi-client" -e "$XPL"
test -z "$(git -C "$TREE" status --porcelain)"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
curl -fL --retry 3 -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model" \
    https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
```

Use a [compatible trained policy](training.md) or the upstream joint-action checkpoint below
for a smoke test. Record which training data and checkpoint you use.
Point `CKPT` at the directory **above** the numeric step. The example expects a JAX checkpoint with
`$STEP/params/_METADATA` and `$STEP/assets/RoboTwin_lerobot_v30/norm_stats.json`. For your own
checkpoint set `CKPT_KIND=own` and verify all shards and the matching normalization statistics against your own manifest.

```bash
name=RoboTwin-lerobot_v30-aloha_agilex-joint-0
(
    cd "$WORK/downloads"
    curl -fL --retry 3 -o "$name.tar.gz" "$BASE/cotrain_ckpt/Pi_05/$name.tar.gz"
    sha256sum --check <<HASHES
957b07d4319746c70ed5173c2b0ae11b96872410d139931de603d9b4c974ee1c  $name.tar.gz
HASHES
    tar -xzf "$name.tar.gz" -C "$WORK/weights"
)
export CKPT="$WORK/weights/$name" CKPT_KIND=official STEP=29999
```

## Check, smoke test and score

Run the [single-task launcher](../examples/run_task.sh) from the source checkout. It writes each
attempt under a fresh directory in `RUNS`. The controller verifies the tree, harness, device,
case list and selected perturbation. The launcher additionally checks the tokenizer, policy
entry points and server wrapper, then prints hashes of the checkpoint metadata and normalization.
The metadata hash alone cannot verify all parameter bytes.

```bash
cd "$PRO"
bash examples/run_task.sh check stamp_seal baseline
```

Inspect `PRO_PLAN` for `nvidia`, `sapien-native` and the expected seeds. This step queries the local
GPU driver. It does not import the simulator or load a checkpoint. To run the first two seeds,
then an entire task under one condition, execute the corresponding command.

```bash
bash examples/run_task.sh smoke stamp_seal baseline
bash examples/run_task.sh full stamp_seal robot
```

The launcher starts one policy server on loopback per invocation and shuts it down on exit.
It uses the Pi_05 ALOHA mapping, three RGB streams, explicit noise of shape `[50,32]` and
50 joint actions of width 14. It renders on demand at policy requests. Keep the same cadence,
checkpoint and ordered cases for the baseline and each of `noise`, `light`, `camera`, `robot`,
`background`, `layout` and `language`. The `robot` condition uses the corrected physical start (v2).

Check the exit code and `rollout/verified.json`. A valid receipt confirms the protocol ran correctly.
An unsuccessful policy trial counts as a failure. A setup instability with zero actions and zero
policy calls can be recorded separately in the layout and robot conditions. Preserve failed attempts
and logs. If a run fails, start a new one with the same cases. Only full runs qualify for
[collecting a paired 50-task report](../reports/README.md).
