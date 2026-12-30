# Evaluation protocol

## Which trials count?

The fixed set contains 50 tasks with 50 cases each. Each condition gets exactly the same ordered set. The unperturbed baseline and seven conditions make 400 task runs and 20,000 scheduled episodes. There are 17,500 baseline–perturbation pairs.

During screening, the expert processed consecutive seeds starting at 100000 in fresh groups of ten. It tried 3,071 seeds. Of those, 2,500 were selected, 543 failed, 27 had unstable setups and one encountered an error. Each [task file](../src/robotwin_pro/precheck/stamp_seal/list.json) records the trial outcomes, selected seeds, shard positions, prompts and scene fields. The 41, five and four tasks screened under corrected.v4, v5 and v6 respectively retain their own tree and profile hashes.

The portable [manifest](../src/robotwin_pro/precheck/manifest.json) removes host names, filesystem paths and diagnostic text. Its SHA-256 is `f56684717a9f7bb50418ba35da11613b3cc2cac2e72ca202668d84a393492a43`. Each entry also stores the original screening file hash. Changes to a list or manifest invalidate the portable identity.

## How to compare two runs

1. Hold the model, normalization, renderer, assets, capture cadence, action chunk size and process boundaries fixed. Run each task and condition in a new simulator and policy process. Evaluate all 50 seeds in order without rerunning the expert. Never substitute failed seeds.
2. Use three RGB inputs and the same 14-dimensional joint-action interface. The π0.5 server creates explicit noise of shape 50 × 32 from task, config, seed and inference index. It returns 50 × 14 actions. On-demand rendering assumes the policy reads only the latest observation.
3. Enable one condition at a time. Save the full trace and policy log. Checkpoint paths and metadata, camera and state digests, noise, prompts and actions are checked across the two processes.
4. Keep each attempt. A full run must pass verification before entering the [collector](../reports/README.md). A partial run with `--limit` cannot be scored as a full run. For retries, rerun the entire task and condition in the same order.

| Key | What changes |
| --- | --- |
| `baseline` | Use corrected.v6 with no perturbation |
| `noise` | Apply seeded image noise, accounting for skipped frames |
| `light` | Change light direction, color and shadows |
| `camera` | Move the head camera and keep the wrist cameras fixed |
| `robot` | Perturb initial arm positions and gripper openings with the v2 physical checks |
| `background` | Change surface appearance using the frozen texture set |
| `layout` | Change placement, yaw and distractors |
| `language` | Fill reviewed templates using frozen object and arm information |

For `robot`, the simulator samples arm offsets with standard deviation 0.1 rad, clipped at ±0.225 rad. The v2 checks adjust target values for contact and gripper travel, retain the original draws and verify the settled state. No action compensation or change to the success predicate is applied. These checks cover initialization only.

## Denominators and scope

Count every scheduled seed for the full-list score. For stable-scene comparisons, restrict both sides to the same successfully built scenes. A reported setup instability in `layout` or `robot` must have zero action steps and zero policy calls. Other execution errors invalidate the run. Report how many scenes changed outcome in each direction and keep the setup failures visible. Expert success on the baseline does not guarantee that each perturbed scene is solvable.

Use native NVIDIA SAPIEN and the same 42-patch tree for every condition. Compare scores within a single experiment. Results are specific to the tested policy, simulator, renderer and runtime.
