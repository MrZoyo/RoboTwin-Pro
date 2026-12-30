# RoboTwin Pro reports

## Try the synthetic demo

From the repository root, run the following command using Python 3.11 or newer. The demo needs only the Python standard library and the source tree.

```bash
python3 reports/demo.py --out results/demo
```

Open `results/demo/RoboTwin-Pro.html` in a browser. The page works offline. Select a perturbation in **Paired results**, filter the **Task matrix** by setup stability, then select a cell to compare its 50 seeds. Choose **Lost** or **Gained** to find cases whose outcome changed.

**All demo outcomes, action counts, policy calls and setup errors are synthetic.** The generator uses the task names and ordered seeds from the [bundled manifest](../src/robotwin_pro/precheck/manifest.json) and assigns outcomes with a deterministic hash. No model or simulator runs. The demo illustrates how to read the report and has no benchmark scores. Its tables and browser exports carry a `synthetic_demo` source column. The demo never produces evaluation receipts or a `recipe.json` file.

Choose a new directory for each invocation.

## Verify a new NVIDIA evaluation

Start with the [NVIDIA setup and launch guide](../docs/runtime.md) and [evaluation protocol](../docs/protocol.md). Use one checkpoint, runtime, renderer and capture cadence across all 400 runs. Run each of the 50 tasks for all 50 seeds in order under eight conditions. Each run needs a fresh output directory and policy log.

Prepare a CSV with a header and one row per completed run. The two example rows illustrate the format. Paths can be absolute or relative to the CSV file.

```csv
task,condition,rollout,server_log
stamp_seal,baseline,stamp_seal-baseline-full-example/rollout,stamp_seal-baseline-full-example/server-infer.jsonl
stamp_seal,robot,stamp_seal-robot-full-example/rollout,stamp_seal-robot-full-example/server-infer.jsonl
```

- Use `baseline` for the unperturbed run. The remaining conditions are `noise`, `light`, `camera`, `robot`, `background`, `layout` and `language`.
- `rollout` points to the full `pro-rollout --out` directory. Keep all traces, profiles and identity records.
- `server_log` points to the matching policy server's `EVALDET_INFER_LOG` JSONL file. If no calls occurred, keep the intended log path in the CSV.
- For a retry, include only the final verified run in the table and keep earlier attempts separately.

After all writers exit, run the verifier with the controller installed and a fresh output directory.

```bash
python reports/collect.py --routes runs/routes.csv --out results/new-run
```

The packaged manifest is the default. Use `--precheck` for an identical copy. The verifier checks the 42-patch tree, ordered cases, configuration, simulator and policy logs, matching noise, checkpoint metadata and normalization hashes. Mixed runtimes, duplicate or incomplete routes, inconsistent stream counts and altered records fail validation.

The output includes `RoboTwin-Pro.html`, six CSV tables and `recipe.json`. Check the recipe and any setup errors for local paths before sharing. Checkpoint metadata alone cannot verify all parameter bytes or establish policy quality.

## Read the denominators

| Table | Contents |
| --- | --- |
| `by_condition.csv`, `by_task.csv` | All scheduled cases, successes, policy failures, unstable setups and rates among stable scenes |
| `episodes.csv`, `pairs.csv` | One row per case and one transition per task–seed pair for each perturbation |
| `effects.csv`, `valid_effects.csv` | Task-level and overall score differences in percentage points, with both denominators |

Full-list scores retain each scheduled case. A documented unstable setup in layout or robot start contributes zero successes, zero steps and zero policy calls. Paired scores exclude both sides if either setup was unstable. When no pair is stable, the paired change is undefined. Runtime errors require investigation and a retry.
