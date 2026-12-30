# RoboTwin patch set provenance

These patches apply to the public repository RoboTwin-Platform/RoboTwin
(https://github.com/RoboTwin-Platform/RoboTwin) at commit
`ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`. They are a `git format-patch`
series; `series` gives the order and `manifest.json` gives each file's
SHA-256 and the tree hash expected after all of them are applied.

The patches contain context lines and modified lines of upstream RoboTwin
source files, and new files written for this patch set. They contain no
simulation assets or weights. The optional X layer ports perturbations from
Robot-Robustness/RoboTwin2.0-Plus at 8f07761.

Each fix has a switch in the JSON file named by
`MP_ROBOTWIN_FIX_PROFILE`. Without that variable every switch is off and
the patched code is meant to behave as the base commit; `patch-verify`
checks this statically. The contact-point values of A01, A02 and A03 come
from the FastWAM RoboTwin grasp-recovery configurations. The source of
every fix (upstream commit or pull request, or this project) and what it
was checked with, in RoboTwin simulation or statically, are recorded per
fix in `fixes.v1.json`.

The 50 instruction files of the X14 language pool
(`description/task_instruction_plus_templated/<task>.json`, added by patch
0040, pool version `selfbuilt-610d43f-raw`) are byte copies of
`third_party/RoboTwin/description/task_instruction_plus/<task>.json` of
`MrZoyo/FastWAM`, branch `feature/robotwin-plus` at `610d43f`: the
self-built RoboTwin 2.0-Plus language pool, with its
text unedited. Their SHA-256 are listed in the pool's `_pool.json`; the
SHA-256 of that listing (`<sha256>  <task>.json` lines sorted by name) is
`fa72fb096a984e277b60f8d5231171e890e45fcb5b3ceefdfd5992dc2ef3e5d8`, also in
`manifest.json` (`x14_language_pool`). The X07 files
(`description/task_instruction_plus/`) are byte copies of
Robot-Robustness/RoboTwin2.0-Plus at `8f07761`. The Pro rollout adapter
applies a separate overlay in native/pro_language_pool.json, identified by
its own SHA-256. It does not modify the X14 source pool.

RoboTwin is distributed under the MIT License. Its license text at the base
commit is reproduced below and applies to the upstream portions of these
patches. This notice does not assign a new license to this repository.

---

MIT License

Copyright (c) 2025 Tianxing Chen (陈天行)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## RoboTwin 2.0-Plus at 8f077616e5c3c1cb29b88db2323212d51243438a

The following two files are reproduced from the pinned
[RoboTwin 2.0-Plus revision](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/tree/8f077616e5c3c1cb29b88db2323212d51243438a).
Their file and directory references describe that upstream project.
This bundle ports the X-layer changes, including the X07 instruction pool.
It contains no upstream policy directories.

### LICENSE

MIT License

Copyright (c) 2025 The RoboTwin 2.0-Plus authors (Huawei Technologies)
Copyright (c) 2025 Tianxing Chen (陈天行) and the RoboTwin authors

RoboTwin 2.0-Plus is a derivative work of RoboTwin 2.0. See the NOTICE file for
attribution and a summary of modifications.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### NOTICE

RoboTwin 2.0-Plus
=================

RoboTwin 2.0-Plus is a derivative work built on top of RoboTwin 2.0, extended with
LIBERO-Plus-style structured perturbation categories for evaluating the
robustness of Vision-Language-Action (VLA) policies.

This software is distributed under the MIT License (see LICENSE).

-------------------------------------------------------------------------------
Lineage / attribution
-------------------------------------------------------------------------------

This project builds on the following upstream work, layered in three stages:

1. Upstream: RoboTwin 2.0
   Copyright (c) 2025 Tianxing Chen and the RoboTwin authors.
   https://github.com/TianxingChen/RoboTwin
   https://robotwin-platform.github.io/
   Licensed under the MIT License.

   The great majority of this repository (the simulation environments in
   envs/, the task suite, the policy baselines in policy/, code generation in
   code_gen/, and the description pipeline in description/) originates from
   RoboTwin 2.0 and remains the work of its original authors.

2. Perturbation extensions
   Sensor noise (N1-N5), lighting (L1-L4), camera viewpoints (C1-C3),
   robot initial-state perturbation, and language distraction (R1).

3. RoboTwin 2.0-Plus additions
   Copyright (c) 2025 The RoboTwin 2.0-Plus authors (Huawei Technologies).
   Background B1+/B2, objects O1+/O2, and language R2/R3 perturbations, plus
   the config set and documentation in this repository.
   See CITATION.cff or the README for the full author list.

-------------------------------------------------------------------------------
Bundled third-party components
-------------------------------------------------------------------------------

The policy/ directory vendors third-party VLA / imitation-learning baselines
(ACT, Diffusion Policy, DP3, RDT, pi0, OpenVLA-OFT, TinyVLA, DexVLA, and
others). Each retains its own upstream license and copyright; this repository
redistributes them for convenience only. Refer to each subdirectory for the
applicable license.

-------------------------------------------------------------------------------
Summary of modifications vs. RoboTwin 2.0
-------------------------------------------------------------------------------

  envs/_base_task.py
      Sensor-noise / lighting / camera / robot-init perturbation dispatch,
      plus B1+/B2 background and O1+/O2 object perturbation parsing.
  envs/camera/camera.py
      Camera ablation support (C1/C2/C3).
  envs/utils/create_actor.py
      create_table() accepts surface_params for B2 material randomization.
  description/utils/generate_episode_instructions.py
      Language perturbation dispatch (R1 distraction + R2/R3).
  description/task_instruction_plus/*.json
      2,500 pre-generated R1/R2/R3 instruction variants (50 tasks x 50).
  task_config/demo_*.yml
      Perturbation configs for each dimension (see README.md).
