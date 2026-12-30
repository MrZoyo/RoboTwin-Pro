# cuRobo patch provenance

This directory holds one patch for the public repository NVlabs/curobo
(https://github.com/NVlabs/curobo) at commit
`d64c4b005459db10c5dd867d8b30a87d5bda9bdb` (release v0.7.8). It is a
`git format-patch` file; `series` gives the order and `manifest.json` gives
its SHA-256 and the tree hash expected after it is applied.

The patch changes the block reductions in two CUDA source files,
`src/curobo/curobolib/cpp/lbfgs_step_kernel.cu` and
`src/curobo/curobolib/cpp/line_search_kernel.cu`. It contains context lines
and modified lines of those two files and nothing else: no assets, weights,
robot descriptions or other cuRobo files.

cuRobo is distributed under the NVIDIA License. Under its section 3.1 the
work may be redistributed only under that license, with a complete copy of
it, and with the notices in the work left unchanged; the patch therefore
stays under the NVIDIA License, the complete license text at the base commit
is in `LICENSE.curobo`, and the patch does not touch the copyright headers
of the two files. Under section 3.3 cuRobo and works derived from it may be
used for research or evaluation purposes only. That limit applies to the
patched build in the same way as to the cuRobo build RoboTwin already uses.
This notice does not assign a new license to this repository.

The patch is not part of upstream cuRobo and has not been reported there.
