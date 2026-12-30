# RoboTwin Pro bug fixes and backports

[中文](bug-fixes.zh-CN.md) · [RoboTwin 2.0](#robotwin-20) · [Backports](#backports) · [RoboTwin 2.0-Plus](#robotwin-plus) · [Optional changes](#optional)

The scripted expert can miss bottle 19 because the bottle is wider than the gripper opening at its annotated grasp points. A robustness test can also miss its target when the setup routine overwrites a sampled gripper position. This guide separates errors in the base environment from errors in how perturbations are applied.

The [reference profile](../src/robotwin_pro/profiles/corrected.v6.json) enables **21** switches for the base environment. Fourteen correspond to [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595) and seven bring later upstream changes to the pinned release. Selecting a [perturbation](../src/robotwin_pro/pro_plus.py) adds only the switches for that condition. With no profile loaded, the patched simulator leaves all switches off.

Each ID links to its patch. The **42 patch files** comprise one switch framework, 25 base changes and 16 perturbation changes. Several implement features or alternatives, and one patch may correct multiple symptoms.

<a id="robotwin-20"></a>

## RoboTwin 2.0 corrections

These 14 changes apply to [RoboTwin 2.0 at ea8b2112](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f). Each row links to an upstream issue. The upstream PR offers opt-in versions for a different revision. Here, all 14 are enabled in `corrected.v6`.

| ID | Issue | Failure mode | Change in Pro |
| --- | --- | --- | --- |
| [A01](../src/robotwin_pro/bundled/robotwin_patches_v1/0002-A01-bottle19-contact-raise-001_bottle-v19-contact-po.patch) | [#482](https://github.com/RoboTwin-Platform/RoboTwin/issues/482) | Bottle 19 is wider than the open gripper at the annotated contacts. | Move the eight contacts to a narrower section at a height of 150 mm. |
| [A02](../src/robotwin_pro/bundled/robotwin_patches_v1/0003-A02-phone4-contact-move-077_phone-v4-contact-points-.patch) | [#486](https://github.com/RoboTwin-Platform/RoboTwin/issues/486) | On phone 4, both contacts can fall below the phone and direct the approach through the table. | Only when local +Y faces up, set the contact height to 17.9 mm and rotate the frames 180° about local X. |
| [A05](../src/robotwin_pro/bundled/robotwin_patches_v1/0020-A05-kitchenpot1-contact-tilt-tilt-the-handle-contact.patch) | [#586](https://github.com/RoboTwin-Platform/RoboTwin/issues/586) | In `lift_pot`, a horizontal approach to pot 1 leaves little table clearance. | Tilt the two handle frames by +30° and −30° about their local X axes. |
| [A06](../src/robotwin_pro/bundled/robotwin_patches_v1/0021-A06-cup6-grasp-points-grasp-and-functional-points-fo.patch) | [#587](https://github.com/RoboTwin-Platform/RoboTwin/issues/587) | Cup 6 has no left-arm contact 2. The right arm tries to grasp the handle from the side. | Use four rim contacts, a bottom functional point and a target point as on cups 1–5. |
| [A07](../src/robotwin_pro/bundled/robotwin_patches_v1/0023-A07-cup7-scale-load-021_cup-variant-7-at-the-scale-o.patch) | [#588](https://github.com/RoboTwin-Platform/RoboTwin/issues/588) | Cup 7 is too wide for the gripper even after changing contact frames. | Change the scale from 0.08 to 0.04 and adapt the cup 6 grasp layout. This changes scene geometry. |
| [E01](../src/robotwin_pro/bundled/robotwin_patches_v1/0018-E01-scan-object-box-offset-box-target-5-cm-out-task-.patch) | [#591](https://github.com/RoboTwin-Platform/RoboTwin/issues/591) | In `scan_object`, the scanner arm can collide with itself when reaching for the box near the center. | Move the expert’s box target 5 cm toward the arm holding it. |
| [E03](../src/robotwin_pro/bundled/robotwin_patches_v1/0019-E03-dump-bin-regrasp-point-other-contact-point-for-t.patch) | [#592](https://github.com/RoboTwin-Platform/RoboTwin/issues/592) | In `dump_bin_bigbin`, the small bin can hit the table during the first pour after a handover. | Use contact 4 for the left regrasp after transfer. Keep contact 1 for a direct left grasp. |
| [E05](../src/robotwin_pro/bundled/robotwin_patches_v1/0022-E05-place-shoe-shoe2-grasp-one-contact-point-per-arm.patch) | [#589](https://github.com/RoboTwin-Platform/RoboTwin/issues/589) | In `place_shoe`, shoe 2 tips as the fingers close, leaving the placement pose difficult to reach. | Select contact 1 for the left arm and 0 for the right. Move both 16.5 mm toward the heel. |
| [E06](../src/robotwin_pro/bundled/robotwin_patches_v1/0024-E06-place-shoe-shoe4-grasp-one-contact-point-per-arm.patch) | [#590](https://github.com/RoboTwin-Platform/RoboTwin/issues/590) | In `place_shoe`, shifting both contacts toward the heel still leaves right-arm placement failures on shoe 4. | Keep the heel shift for the left arm. Place the right contact where the side faces are nearly parallel. |
| [S01](../src/robotwin_pro/bundled/robotwin_patches_v1/0015-S01-pr537-settle-damping-angular-damping-while-objec.patch) | [#575](https://github.com/RoboTwin-Platform/RoboTwin/issues/575) | Residual rotation can cause the stability check to reject scenes in four tasks. | Set angular damping to 5 during settling and checking. Restore it afterward. See [PR #537](https://github.com/RoboTwin-Platform/RoboTwin/pull/537). |
| [S03](../src/robotwin_pro/bundled/robotwin_patches_v1/0017-S03-dump-bin-ball-inertia-ball-inertia-from-mass-tas.patch) | [#574](https://github.com/RoboTwin-Platform/RoboTwin/issues/574) | Changing mass alone leaves the five balls in `dump_bin_bigbin` with excessive inertia. | Set inertia on each axis to `2mr²/5` for a solid sphere of the assigned mass and radius. |
| [U10](../src/robotwin_pro/bundled/robotwin_patches_v1/0016-U10-pr534-gripper-friction-finger-friction-1.0-task-.patch) | [#594](https://github.com/RoboTwin-Platform/RoboTwin/issues/594) | In `place_bread_skillet`, the skillet can twist in the fingers after pickup. | Set both static and dynamic finger friction to 1.0 in this task only. See [PR #534](https://github.com/RoboTwin-Platform/RoboTwin/pull/534). |
| [P01](../src/robotwin_pro/bundled/robotwin_patches_v1/0013-P01-planner-attempt-bound-bound-cuRobo-planning-by-a.patch) | [#593](https://github.com/RoboTwin-Platform/RoboTwin/issues/593) | Under load, cuRobo can hit its ten-second timeout before using its ten planning attempts. | Raise the timeout for single and batch plans so the attempt budget governs offline collection. A failed plan can take longer. |
| [P02](../src/robotwin_pro/bundled/robotwin_patches_v1/0014-P02-curobo-reduction-fix-import-cuRobo-from-the-patc.patch) | [#572](https://github.com/RoboTwin-Platform/RoboTwin/issues/572) | Two reduction kernels in cuRobo v0.7.8 can sum stale shared memory and change planning results across runs. | Load a [separately built overlay](patches.md#build-the-curobo-overlay) that fixes L-BFGS and line-search reductions. Keep seed order and process boundaries fixed. |

S01 is limited to `dump_bin_bigbin`, `pick_diverse_bottles`, `shake_bottle` and `shake_bottle_horizontally`. E05 and E06 leave `place_dual_shoes` unchanged. The asset overrides run at load time and leave downloaded files intact. Changes to scale, friction, inertia or settling can alter the physical scene. Keep these settings fixed when comparing policies.

### Three scripted-expert comparisons

Each row holds the task and seed selection fixed across the two runs. These are expert checks on specific cases. They do not measure the performance of a learned policy.

| Switch | Cases | Off → on | Remaining limitation |
| --- | --- | --- | --- |
| A01 | The ten seeds drawing bottle 19 in seeds 0–399 of `pick_diverse_bottles` | 0/10 → 4/10 | All six remaining failures occurred during placement. |
| A02 | Eight `place_a2b_left` seeds with phone 4 as the object to grasp | 0/8 → 8/8 | The correction depends on orientation. Applying it unconditionally breaks a phone-stand case. |
| S03 | `dump_bin_bigbin`, seeds 0–39, S01 enabled in both runs | 24/40 → 31/40 | Unstable starts fell from five to zero. Bin 8 on the right still scored 0/7. |

See the `verified` fields in the [registry](../src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json) for the corresponding revisions, switch combinations and caveats.

<a id="backports"></a>

## Changes backported from RoboTwin

The eight entries below come from seven commits. Two independent changes share commit `b7de34c`. The profile enables seven entries.

| ID | Upstream commit | v6 | Effect |
| --- | --- | --- | --- |
| [U01](../src/robotwin_pro/bundled/robotwin_patches_v1/0005-U01-up-4babee9-grasp-none-backport-4babee9-grasp-non.patch) | [4babee9](https://github.com/RoboTwin-Platform/RoboTwin/commit/4babee9f9ceb689dd683331e9f1e7b25e12ec541) | On | When no grasp is reachable, return a planning failure and stop processing grasp actions before an assertion can fire. |
| [U02](../src/robotwin_pro/bundled/robotwin_patches_v1/0006-U02-up-157059c-hanging-mug-retreat-backport-157059c-.patch) | [157059c](https://github.com/RoboTwin-Platform/RoboTwin/commit/157059cafe1c8170b6ce1a0006d5afab292a1560) | On | In `hanging_mug`, clear the hook by backing off 3 cm before lifting 10 cm instead of retreating along the gripper axis. |
| [U03](../src/robotwin_pro/bundled/robotwin_patches_v1/0007-U03-up-dd4d62b-cabinet-reach-backport-dd4d62b-put_ob.patch) | [dd4d62b](https://github.com/RoboTwin-Platform/RoboTwin/commit/dd4d62b0976b616195ed098a538c1c87a73d1774) | On | In `put_object_cabinet`, pull the drawer five times and shorten the placement approach so the arm can reach the target. |
| [U04](../src/robotwin_pro/bundled/robotwin_patches_v1/0008-U04-up-0381302-microwave-arc-backport-0381302-open_m.patch) | [0381302](https://github.com/RoboTwin-Platform/RoboTwin/commit/0381302fe87e1f2a25e8f3357d521a55ac07e708) | On | In `open_microwave`, follow the hinge arc in 0.15 rad increments and allow up to two regrasps if the handle slips. |
| [U05](../src/robotwin_pro/bundled/robotwin_patches_v1/0009-U05-up-7a0fef8-stamp-preplace-backport-7a0fef8-stamp.patch) | [7a0fef8](https://github.com/RoboTwin-Platform/RoboTwin/commit/7a0fef8ba674d6e01dd2bc0a2a2bedb2b8736e64) | On | In `stamp_seal`, shorten the pre-placement offset from 10 cm to 3 cm to keep far targets reachable. |
| [U06](../src/robotwin_pro/bundled/robotwin_patches_v1/0010-U06-up-991ac96-a2b-woodenblock-backport-991ac96-a2b-.patch) | [991ac96](https://github.com/RoboTwin-Platform/RoboTwin/commit/991ac96bea20ce98a1e70a76f3970dac2701ccf3) | On | In `place_a2b_left` and `place_a2b_right`, exclude `086_woodenblock` from grasped objects A but retain it as a reference B. This changes which scene a seed generates. |
| [U09](../src/robotwin_pro/bundled/robotwin_patches_v1/0012-U09-up-b7de34c-hanging-mug-instr-backport-b7de34c-ha.patch) | [b7de34c](https://github.com/RoboTwin-Platform/RoboTwin/commit/b7de34ca747f75825367dc53cf6dc05e3c531c05) | On | Correct `hanging_mug` templates that omit or misidentify the right arm used for hanging. |
| [U07](../src/robotwin_pro/bundled/robotwin_patches_v1/0011-U07-up-b7de34c-antiparallel-backport-b7de34c-opposit.patch) | [b7de34c](https://github.com/RoboTwin-Platform/RoboTwin/commit/b7de34ca747f75825367dc53cf6dc05e3c531c05) | Off | The alignment helper returns the identity for opposite vectors. The backport rotates by 180° and changes floating-point arithmetic. It stays off because the broader numerical change affected other tasks without a demonstrated benefit. |

<a id="robotwin-plus"></a>

## RoboTwin 2.0-Plus corrections

The comparison uses [RoboTwin 2.0-Plus at 8f07761](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/tree/8f077616e5c3c1cb29b88db2323212d51243438a), especially [the task setup and observation code](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/blob/8f077616e5c3c1cb29b88db2323212d51243438a/envs/_base_task.py). X01–X07 port the seven perturbation families. Six correction switches below run only in the specified conditions. X16 includes additional physical checks specific to the ALOHA-AgileX setup.

| ID | Condition and prerequisites | Failure mode | Change in Pro |
| --- | --- | --- | --- |
| [X08](../src/robotwin_pro/bundled/robotwin_patches_v1/0034-X08-plus-noise-fix-severity-2-or-3-and-a-directional.patch) | `noise` + X01 | `randint(2, 3)` always returns 2. Rotating an isotropic Gaussian barely changes the blur direction. | Draw severity 2 or 3. Rotate and normalize a one-dimensional blur kernel. [Source](https://github.com/MrZoyo/RoboTwin2.0-Plus/commit/e05a854c7850fcc787c2e1a5ab70f2730f1e4a3c) |
| [X09](../src/robotwin_pro/bundled/robotwin_patches_v1/0035-X09-plus-layout-yaw-fix-turn-X06-s-target-objects-ab.patch) | `layout` + X06 | Local-axis yaw can tip a model whose Z axis is horizontal. The stamp in `stamp_seal` is one example. | Compose `dq × q` instead of `q × dq` to turn about world Z while preserving the original draws. |
| [X10](../src/robotwin_pro/bundled/robotwin_patches_v1/0036-X10-plus-light-direction-fix-the-L2-light-travels-do.patch) | `light` + X02 | The sampled directional light points upward, opposite the convention used by the base scene. | Use `−cos(θ)` for the vertical component. The rendered brightness still depends on the scene and renderer. |
| [X12](../src/robotwin_pro/bundled/robotwin_patches_v1/0038-X12-plus-robot-gripper-fix-start-at-the-drawn-grippe.patch) | `robot` + X04 | The setup routine opens both grippers after sampling their initial openings, overwriting the perturbation. | Pass the selected 0.05 or 0.95 opening to each hand’s opening routine. |
| [X13](../src/robotwin_pro/bundled/robotwin_patches_v1/0039-X13-plus-background-ground-fix-colour-the-existing-g.patch) | `background` + X05 | Adding a second floor at the same height as the ground can cause flicker. | Recolor the existing ground material and remove the extra coplanar surface. |
| [X16](../src/robotwin_pro/bundled/robotwin_patches_v1/0042-X16-plus-robot-physical-validate-dual-arm-starts-and.patch) | `robot` + X04 + X12 | A commanded start can exceed finger travel or fold the arm into itself. Task setup can also reset the requested opening. | Respect reachable travel, correct shoulder and elbow targets, keep openings in `pick_dual_bottles` and let the bottle settle before perturbing `adjust_bottle`. Check the measured state before inference. |

**Language is a separate implementation.** For `language`, [X14](../src/robotwin_pro/bundled/robotwin_patches_v1/0040-X14-plus-language-templated-templated-instructions-f.patch) replaces the X07 text pool with scene-aware templates. Pro also corrects its own template set through a [revision file](../src/robotwin_pro/native/pro_language_pool.json). The [adapter](../src/robotwin_pro/native/pro_language.py) fills placeholders from the frozen scene and rejects missing fields or unchanged text. The `camera` condition uses X03 alone.

<a id="optional"></a>

## Experimental changes outside the reference runs

In addition to U07 above, these five switches stay off in the baseline and all seven standard conditions.

| ID | Candidate change |
| --- | --- |
| [A03](../src/robotwin_pro/bundled/robotwin_patches_v1/0004-A03-basket1-contact-raise-110_basket-v1-contact-poin.patch) | Move the grasp points on basket 1 to the rim. The evidence was too limited to adopt it. |
| [E07](../src/robotwin_pro/bundled/robotwin_patches_v1/0025-E07-open-microwave-no-slip-first-grasp-from-5-cm-8-m.patch) | With U04, approach the microwave handle from 5 cm and aim 8 mm toward the hinge to reduce first-grasp slips. |
| [E08](../src/robotwin_pro/bundled/robotwin_patches_v1/0026-E08-open-microwave-aligned-approach-enter-E07-s-firs.patch) | With U04 and E07, approach along the grasp axis to avoid hitting the door edge. Both expert variants remain experimental. |
| [X11](../src/robotwin_pro/bundled/robotwin_patches_v1/0037-X11-plus-light-specular-fix-apply-L3-to-the-built-sc.patch) | The L3 specular change can miss materials because it runs before objects exist. Apply it after scene construction using SAPIEN render components. Requires X02. |
| [X15](../src/robotwin_pro/bundled/robotwin_patches_v1/0041-X15-plus-background-wall-tint-fix-let-the-wall-colou.patch) | A textured wall ignores the original B1 color argument. Tint the resulting wall material after construction. Requires X05. |

## How to verify the changes

- [Patch guide](patches.md) and [switch registry](../src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json). Run `patch-verify` to compare the all-off code and `patch-fidelity` to check the eight backports.
- [Base tests](../tests/test_robotwin_patchset.py) cover asset overrides, grasp selection and switch boundaries. [Planner tests](../tests/test_curobo_overlay.py) cover the cuRobo patch and build checks.
- [Perturbation tests](../tests/test_robotwin_plus.py) exercise blur direction, world-axis rotation and template selection. [Physical checks](../tests/test_robotwin_physical.py) cover finger travel and contact handling. [Rollout tests](../tests/test_robotwin_pro_plus.py) reject invalid starts and mismatched prompts. These checks do not establish policy success rates.
