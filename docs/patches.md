# Simulator patches

RoboTwin Pro applies 42 patches to a pinned RoboTwin 2.0 checkout. The first
patch registers switches, the next 25 cover corrections and experimental
alternatives, and the final 16 implement the seven perturbations and their
refinements. The default benchmark uses `corrected.v6.json`. Its 21 active
switches include P02, which selects a separate cuRobo build.

| Component | Upstream Git commit | Expected patched Git tree |
| --- | --- | --- |
| [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | `e5607fc35615aa9bc5ccc02df0e52445025303e6` |
| [cuRobo v0.7.8](https://github.com/NVlabs/curobo/tree/d64c4b005459db10c5dd867d8b30a87d5bda9bdb) | `d64c4b005459db10c5dd867d8b30a87d5bda9bdb` | `36e575a874d5ac0d12e030b36c10ed1e2b0cde30` |

## Apply the RoboTwin patches

Start from [a fresh workspace](runtime.md#prepare-a-fresh-workspace) with
the control environment active. This step only uses Git and Python. It needs
no GPU or simulator packages. Run it before unpacking assets or installing
dependencies into the tree.

```bash
export TREE="$WORK/RoboTwin"
PRO_PKG=$(python -c 'from pathlib import Path; import robotwin_pro; print(Path(robotwin_pro.__file__).parent)')
git clone --no-checkout https://github.com/RoboTwin-Platform/RoboTwin.git "$TREE"
git -C "$TREE" checkout --detach ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
robotwin-pro patch-apply --source "$TREE"
robotwin-pro patch-verify --source "$TREE"
robotwin-pro patch-fidelity --source "$TREE"
robotwin-pro patch-identity --source "$TREE" --profile "$PRO_PKG/profiles/corrected.v6.json"
test "$(git -C "$TREE" rev-parse 'HEAD^{tree}')" = e5607fc35615aa9bc5ccc02df0e52445025303e6
```

- `patch-apply` requires a clean checkout at the pinned base, checks each
  patch, creates a branch and applies the series in order. If a patch fails,
  keep that directory for diagnosis and restart with a fresh clone.
- `patch-verify` folds disabled switches out of the changed Python files and
  compares their syntax trees against upstream. It also checks the list of
  added files and the switch registry.
- `patch-fidelity` compares eight backports to the corresponding upstream
  revisions. It requires the Git objects from those revisions, so use a full
  clone. The check covers the listed backports only.
- `patch-identity` reports the Git tree, patch series and selected profile
  identity. Record those with your results. The patch bundle includes
  [upstream notices](../src/robotwin_pro/bundled/robotwin_patches_v1/NOTICE.md)
  and the [fix registry](../src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json).
  Registry measurements describe the revisions and conditions listed there.
  Static checks give no new simulation scores.

For an offline transfer, run `robotwin-pro patch-export --output "$WORK/patches"`
once. On the destination, pass `--patches "$WORK/patches"` to the four
commands above and use a local clone at the same commit.

Continue with [the pinned XPolicyLab submodule and simulator setup](runtime.md#build-the-simulator-environment).
Initialize the submodule as described immediately before that section.

## Build the cuRobo overlay

This step requires the Linux simulator environment, CUDA compiler, and the
editable cuRobo install described in [the runtime guide](runtime.md).
The [NVIDIA License](../src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo)
applies to cuRobo and its patch, with use limited to research or evaluation.
Read the [cuRobo notice](../src/robotwin_pro/bundled/curobo_patches_v1/NOTICE.md)
before redistribution.

P02 corrects two CUDA reductions in the planner. The overlay builder clones
the pinned cuRobo code into a temporary directory, applies the patch, checks
the resulting tree and compiles there. It compares compiled module names to
the editable installation and tests imports from the overlay. A successful
build leaves the source checkout unchanged. An existing output must pass the
checks to be reused. Choose a new output when changing compilers or GPU targets.

```bash
PRO_PKG=$(python -c 'from pathlib import Path; import robotwin_pro; print(Path(robotwin_pro.__file__).parent)')
TOOL="$PRO_PKG/native/curobo_overlay.py"
BUNDLE="$PRO_PKG/bundled/curobo_patches_v1"
REF="$WORK/curobo/src/curobo/curobolib"
export MP_CUROBO_OVERLAY="$WORK/overlay"
"$SIM_PYTHON" "$TOOL" build --source "$WORK/curobo" --bundle "$BUNDLE" \
    --output "$MP_CUROBO_OVERLAY" --python "$SIM_PYTHON" --reference-lib "$REF" \
    --cuda-home "${CUDA_HOME:-/usr/local/cuda}" --arch-list "${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0+PTX}"
"$SIM_PYTHON" "$TOOL" verify --overlay "$MP_CUROBO_OVERLAY" --bundle "$BUNDLE" --reference-lib "$REF"
"$SIM_PYTHON" "$TOOL" identity --overlay "$MP_CUROBO_OVERLAY"
```

Leave `MP_CUROBO_OVERLAY` set for evaluation. P02 reads `MP_OVERLAY.json`
and loads the checked build. Keep the overlay off `PYTHONPATH` so switching
P02 off still selects the original planner. The marker contains local paths
and host information. Share its digest when reporting the build.

## Choose a profile

`pro-rollout` generates the profile for each run. Its baseline uses
[corrected.v6](../src/robotwin_pro/profiles/corrected.v6.json), SHA-256
`c030c9515ba334dd8dbdefc04dd9aba1d7b6597e9cb305812320afedbf21c1b0`.
Use a single `--perturbation` argument per run. Historical profiles,
including v7 and v8, remain available for controlled comparisons. For a
manual check with the patched simulator, set `MP_ROBOTWIN_FIX_PROFILE`
to an absolute profile filename. With the variable unset all switches are
off. Keep the seed order and process boundaries fixed across runs because
the planner can depend on previous episodes in the same process.
