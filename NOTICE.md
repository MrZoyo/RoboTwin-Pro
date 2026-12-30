# Component notices

RoboTwin Pro is an independent downstream project. The [project license](LICENSE) applies to original contributions to RoboTwin Pro. Existing work keeps its original terms, including previously released code, upstream code in patch files, and separately licensed components.

## RoboTwin 2.0 and RoboTwin 2.0-Plus

The simulator patches target [RoboTwin 2.0 at ea8b2112](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f). The perturbation layer draws on [RoboTwin 2.0-Plus at 8f07761](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/tree/8f077616e5c3c1cb29b88db2323212d51243438a). The upstream portions retain their respective MIT licenses.

The [simulator bundle notice](src/robotwin_pro/bundled/robotwin_patches_v1/NOTICE.md) contains both license texts, upstream attributions and the provenance of the instruction templates. The [fix catalog](docs/bug-fixes.md) describes the modifications. The [case manifest](src/robotwin_pro/precheck/manifest.json) records original and portable file hashes for the cases selected by the simulator's expert.

## cuRobo

The [planner patch](src/robotwin_pro/bundled/curobo_patches_v1/) for [NVIDIA cuRobo v0.7.8](https://github.com/NVlabs/curobo/tree/v0.7.8) is separately covered by the [NVIDIA license](src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo). Its use is limited to research or evaluation under that license. Preserve its license and notices when redistributing it. See [the planner notice](src/robotwin_pro/bundled/curobo_patches_v1/NOTICE.md) for the affected CUDA files.

## External dependencies

[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/fa431ecd893ee706883e64fe5fe1464ec8cd928d), its bundled openpi, simulation assets, pretrained models and tokenizer must be obtained separately under their own terms. The report demo generates synthetic outcomes.
