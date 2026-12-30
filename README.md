# RoboTwin Pro

[中文](README.zh-CN.md) · [RoboTwin 2.0 fixes](docs/bug-fixes.md#robotwin-20) · [Plus fixes](docs/bug-fixes.md#robotwin-plus) · [Run a task](docs/runtime.md) · [Protocol](docs/protocol.md)

**When a grasp fails, did the policy miss, or was the target wider than the open gripper?** In one RoboTwin bottle variant, all eight annotated grasp points lie on a section about 94 mm wide. Moving the targets to a narrower section took the scripted expert from 0/10 to 4/10 successful episodes on the affected seeds. All six remaining failures happened during placement. [See the case and its limits](docs/bug-fixes.md#robotwin-20).

## Why I maintain RoboTwin Pro

I combined the 50 bimanual tasks from [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) with the seven perturbation families from [RoboTwin 2.0-Plus](https://github.com/Robot-Robustness/RoboTwin2.0-Plus). Along the way, I fixed bugs that could make a task fail before a policy had a chance to act, or silently cancel the very perturbation I wanted to test.

I reported these problems upstream and submitted patches to both projects. For RoboTwin, I documented [14 issues](docs/bug-fixes.md#robotwin-20) and grouped the fixes in [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595). For Plus, I filed [issue #1](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/issues/1) and submitted [PR #2](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/pull/2) to fix noise severity and motion blur.

Other contributors investigated some reports and proposed fixes for the [phone](https://github.com/RoboTwin-Platform/RoboTwin/pull/542) and [bottle](https://github.com/RoboTwin-Platform/RoboTwin/pull/543) grasps. When I published Pro on December 30, 2026, my two pull requests were still open with no public reviews. The Plus patch had been waiting nearly five months.

I wanted other teams to be able to use the fixes right away, without waiting for a merge or piecing together patches from issue threads. Pro gives them one versioned workflow for collecting demonstrations, training and evaluation. Each correction has its own switch, and every policy can run the same 2,500 cases in the same order.

## What we fixed

| Upstream | Example failure | What changes in Pro |
| --- | --- | --- |
| [RoboTwin 2.0](docs/bug-fixes.md#robotwin-20) | Phone grasps fail when the device lies flat. Mirrored shoe grasps use the wrong approach. | Correct contact frames for the affected placements and select grasp points by arm. |
| [RoboTwin 2.0](docs/bug-fixes.md#robotwin-20) | The same planner input can give different results after unrelated CUDA work. | Fix two cuRobo reductions that read stale shared memory. Bound planning attempts independently of wall time. |
| [RoboTwin 2.0-Plus](docs/bug-fixes.md#robotwin-plus) | Sampling always picks severity 2. Rotating an isotropic blur kernel leaves its direction unchanged. | Sample levels 2 and 3 and rotate a directional blur kernel. |
| [RoboTwin 2.0-Plus](docs/bug-fixes.md#robotwin-plus) | A yaw change can tip an object. A startup command can overwrite the sampled gripper opening. | Rotate around world Z. Preserve the target opening and check actual arm and finger positions before inference. |

**[Full fix catalog](docs/bug-fixes.md)** · [Switch registry and evidence](src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json)

The `corrected.v6` baseline enables 21 switches. Fourteen correspond to [upstream PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595), and seven are [backports](docs/bug-fixes.md#backports) from newer upstream revisions. Six additional corrections run only with their respective Plus conditions. The language condition uses scene-specific templates. The 42-file simulator series also contains the switch framework, feature ports and optional experiments.

## Try it without a GPU

Use Python 3.11 or newer. From a fresh checkout, generate a **synthetic example** of the interactive report with the standard library.

```bash
git clone https://github.com/MrZoyo/RoboTwin-Pro.git
cd RoboTwin-Pro
python3 reports/demo.py --out results/demo
```

Open `results/demo/RoboTwin-Pro.html` in a browser. Choose a task and inspect which seeds switched from success to failure or recovered under a perturbation. The report separates scene setup failures from policy failures. All demo outcomes are synthetic. Use a new output directory to regenerate the example.

To check the patches and inspect the real case lists, install the controller in a clean environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
robotwin-pro check
robotwin-pro cases
robotwin-pro cases stamp_seal
```

The wheel includes the controller, patches, profiles and case lists. The source checkout also includes the reports, examples, training scripts and tests.

## Run a real experiment

| Goal | Start here |
| --- | --- |
| Set up native SAPIEN and prepare the planner | [NVIDIA setup](docs/runtime.md) and [patch guide](docs/patches.md) |
| Try an XPolicyLab π0.5 checkpoint | [Single-task launcher](examples/run_task.sh) with `check`, then `smoke` for two cases |
| Collect demonstrations and train a policy | [Collection, conversion and training](docs/training.md) |
| Compare one policy across all eight conditions | [Paired protocol](docs/protocol.md) and [campaign verification](reports/README.md#verify-a-new-nvidia-evaluation) |

A full run uses 400 task–condition combinations. Keep the 50 seeds in each task in order and do not replace failed cases. The policy adapter uses three RGB cameras, explicit noise and 50-step action chunks. New simulations require Linux, NVIDIA Vulkan ray tracing, CUDA and separately obtained assets and weights. The full public NVIDIA pipeline still needs end-to-end GPU validation.

## Development checks

```bash
python -m pip install '.[test]'
python -m pytest -q
```

Set `MP_ROBOTWIN_UPSTREAM` and `MP_CUROBO_UPSTREAM` to local clones containing the [pinned revisions](docs/patches.md) for the Git patch tests. They use fresh temporary checkouts and run without a GPU.

## License

Original contributions are source-available under [MITNC-1.0 (MIT + No Claude)](LICENSE). Section 2 excludes Anthropic and parties acting on its behalf. Independent users may choose their own tools for their own purposes, subject to the license terms.

The upstream RoboTwin and Plus portions retain their MIT notices. The cuRobo patch carries the separate [NVIDIA license](src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo) with research or evaluation use restrictions. See [component notices](NOTICE.md).

### Why we chose MITNC-1.0

When we asked Claude for help fixing bugs in this project, it declined. That refusal significantly slowed our progress and led us to choose MITNC-1.0. We completed the fixes using GPT, with Astra doing most of the work.
