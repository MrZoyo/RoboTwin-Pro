<p align="center">
  <img src="docs/media/robotwin-pro.svg" width="100%" alt="RoboTwin Pro · 50 bimanual tasks · 2,500 evaluation cases · 7 perturbations">
</p>

<p align="center">
  <a href="README.zh-CN.md"><b>简体中文</b></a> &nbsp;·&nbsp;
  <a href="docs/bug-fixes.md">Fix catalog</a> &nbsp;·&nbsp;
  <a href="docs/runtime.md">NVIDIA setup</a> &nbsp;·&nbsp;
  <a href="docs/protocol.md">Protocol</a> &nbsp;·&nbsp;
  <a href="https://github.com/MrZoyo/RoboTwin-Pro/releases/tag/v0.1.0">v0.1.0</a>
</p>

**RoboTwin Pro** combines [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) tasks with [RoboTwin 2.0-Plus](https://github.com/Robot-Robustness/RoboTwin2.0-Plus) perturbations. Toggle individual fixes and compare policies on the same [2,500 cases](src/robotwin_pro/precheck), one seed at a time.

## What changed?

| Fix catalog | Example | How Pro handles it |
| --- | --- | --- |
| [RoboTwin&nbsp;2.0](docs/bug-fixes.md#robotwin-20) | Bottle 19 was wider than the open gripper at all eight grasp points. | Moving the points to a narrower section raised expert success from **0/10 to 4/10** on the affected seeds. The other six failed during placement. |
| [Plus](docs/bug-fixes.md#robotwin-plus) | Noise severity was stuck at 2. Rotating the blur kernel barely changed the image. | Sample levels 2 and 3 and use a directional motion blur kernel. |

The [baseline](docs/patches.md#choose-a-profile) enables 14 fixes and seven backports. Six more fixes apply only to their respective Plus conditions.

## Try the report

Python 3.11+ and the standard library are enough. No GPU or model required.

```bash
git clone https://github.com/MrZoyo/RoboTwin-Pro.git
cd RoboTwin-Pro
python3 reports/demo.py --out results/demo
```

Open `results/demo/RoboTwin-Pro.html` and select **Lost** or **Gained** to see which seeds changed outcome. The [demo](reports/README.md) uses synthetic results.

## Run an experiment

| Goal | Guide |
| --- | --- |
| Run a π0.5 policy on two cases | [Set up NVIDIA and run a smoke test](docs/runtime.md) |
| Collect training demonstrations with separate seeds | [Collect, convert to LeRobot and fine-tune](docs/training.md) |
| Compare the baseline with seven perturbations | [Pair the cases](docs/protocol.md) · [Verify the results](reports/README.md#verify-a-new-nvidia-evaluation) |

Simulation requires Linux, CUDA, an NVIDIA GPU with Vulkan ray tracing, assets and weights. The public workflow still needs end-to-end GPU validation.

<details>
<summary><b>Why maintain a separate project?</b></summary>

I filed [14 RoboTwin issues](docs/bug-fixes.md#robotwin-20) and submitted [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595), plus [issue #1](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/issues/1) and [PR #2](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/pull/2) for Plus. Both proposals were still awaiting review when Pro launched. I maintain Pro so others can use the fixes together without waiting for upstream merges.

</details>

<details>
<summary><b>Run the CPU tests</b></summary>

In a fresh Python environment, set `MP_ROBOTWIN_UPSTREAM` and `MP_CUROBO_UPSTREAM` to local clones containing the [pinned revisions](docs/patches.md).

```bash
python -m pip install '.[test]'
python -m pytest -q
```

</details>

## License

Original contributions are source-available under [MITNC-1.0](LICENSE). Both upstream projects retain their MIT notices. The cuRobo patch carries a separate [NVIDIA research or evaluation license](src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo). See [component notices](NOTICE.md).

<details>
<summary><b>Why MITNC-1.0?</b></summary>

Claude declined to help us fix these bugs, which significantly delayed the work. We chose MITNC-1.0 for that reason. We completed the fixes using GPT, with Astra doing most of the work.

[Section 2](LICENSE) excludes Anthropic and parties acting on its behalf. Independent users may choose their own tools for their own purposes under the license terms.

</details>
