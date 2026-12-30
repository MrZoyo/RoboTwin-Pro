# RoboTwin Pro 缺陷修复与上游回移

[English](bug-fixes.md) · [RoboTwin 2.0](#robotwin-20) · [上游回移](#backports) · [RoboTwin 2.0-Plus](#robotwin-plus) · [实验选项](#optional)

如果 19 号瓶在标注抓点处比夹爪开口还宽，脚本专家就难以按标注抓起它。如果初始化流程将夹爪完全打开，先前设定的随机开度就失去了作用。下面分别列出基础环境和扰动实现中的问题。

[基准配置](../src/robotwin_pro/profiles/corrected.v6.json)在基础环境中启用 **21** 个开关，其中 14 项对应 [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595)，7 项来自上游后续提交。选择[单项扰动](../src/robotwin_pro/pro_plus.py)时，只叠加该条件所需的开关。仿真器未加载配置时，所有开关均关闭。

点击编号可查看对应补丁。**42 个补丁文件**包括 1 个开关框架、25 个基础环境改动和 16 个扰动改动。其中包含功能移植和实验方案，单个补丁也可能同时修正多个问题。

<a id="robotwin-20"></a>

## RoboTwin 2.0 基础环境修复

以下 14 项针对 [RoboTwin 2.0 的 ea8b2112 版本](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f)，每行都链接到上游问题单。提交给上游的 PR 面向另一版本，修复需主动开启。Pro 的 `corrected.v6` 启用全部 14 项。

| 编号 | 问题单 | 触发条件与后果 | Pro 的改动 |
| --- | --- | --- | --- |
| [A01](../src/robotwin_pro/bundled/robotwin_patches_v1/0002-A01-bottle19-contact-raise-001_bottle-v19-contact-po.patch) | [#482](https://github.com/RoboTwin-Platform/RoboTwin/issues/482) | 19 号瓶在标注抓取位置比张开的夹爪还宽。 | 将 8 个抓点上移到高度 150 mm 的较窄处。 |
| [A02](../src/robotwin_pro/bundled/robotwin_patches_v1/0003-A02-phone4-contact-move-077_phone-v4-contact-points-.patch) | [#486](https://github.com/RoboTwin-Platform/RoboTwin/issues/486) | 4 号手机的两个抓点可能落在机身下方，手臂会沿穿过桌面的方向接近。 | 仅当局部 +Y 朝上时，将抓点高度设为 17.9 mm，抓取坐标系绕局部 X 轴转 180°。 |
| [A05](../src/robotwin_pro/bundled/robotwin_patches_v1/0020-A05-kitchenpot1-contact-tilt-tilt-the-handle-contact.patch) | [#586](https://github.com/RoboTwin-Platform/RoboTwin/issues/586) | `lift_pot` 中水平接近 1 号锅把手时，夹爪离桌面太近。 | 两个把手的抓取坐标系分别绕各自的 X 轴转 +30° 和 −30°。 |
| [A06](../src/robotwin_pro/bundled/robotwin_patches_v1/0021-A06-cup6-grasp-points-grasp-and-functional-points-fo.patch) | [#587](https://github.com/RoboTwin-Platform/RoboTwin/issues/587) | 6 号杯缺少左臂所需的 2 号抓点，右臂会从侧面抓杯柄。 | 沿用 1–5 号杯的布局，提供 4 个杯沿抓点、杯底功能点和目标点。 |
| [A07](../src/robotwin_pro/bundled/robotwin_patches_v1/0023-A07-cup7-scale-load-021_cup-variant-7-at-the-scale-o.patch) | [#588](https://github.com/RoboTwin-Platform/RoboTwin/issues/588) | 7 号杯比夹爪开口宽，单改抓点仍抓不住。 | 缩放系数从 0.08 改为 0.04，按新尺寸套用 6 号杯的抓点布局。此项会改变场景几何。 |
| [E01](../src/robotwin_pro/bundled/robotwin_patches_v1/0018-E01-scan-object-box-offset-box-target-5-cm-out-task-.patch) | [#591](https://github.com/RoboTwin-Platform/RoboTwin/issues/591) | `scan_object` 中盒子太靠近中线，持扫描仪的机械臂可能发生自碰撞。 | 将专家的盒子目标点向持盒一侧平移 5 cm。 |
| [E03](../src/robotwin_pro/bundled/robotwin_patches_v1/0019-E03-dump-bin-regrasp-point-other-contact-point-for-t.patch) | [#592](https://github.com/RoboTwin-Platform/RoboTwin/issues/592) | `dump_bin_bigbin` 中双臂交接后，第一次倾倒时小桶可能碰桌。 | 左臂交接后重抓改用 4 号抓点。左臂直接抓取仍用 1 号。 |
| [E05](../src/robotwin_pro/bundled/robotwin_patches_v1/0022-E05-place-shoe-shoe2-grasp-one-contact-point-per-arm.patch) | [#589](https://github.com/RoboTwin-Platform/RoboTwin/issues/589) | `place_shoe` 中 2 号鞋在闭爪时倾斜，导致放置姿态难以到达。 | 左臂用 1 号抓点，右臂用 0 号，两点各向鞋跟移 16.5 mm。 |
| [E06](../src/robotwin_pro/bundled/robotwin_patches_v1/0024-E06-place-shoe-shoe4-grasp-one-contact-point-per-arm.patch) | [#590](https://github.com/RoboTwin-Platform/RoboTwin/issues/590) | `place_shoe` 中 4 号鞋的两个抓点都向鞋跟移动后，右臂放置仍会失败。 | 左臂继续向鞋跟偏移，右臂改抓鞋身两侧接近平行的位置。 |
| [S01](../src/robotwin_pro/bundled/robotwin_patches_v1/0015-S01-pr537-settle-damping-angular-damping-while-objec.patch) | [#575](https://github.com/RoboTwin-Platform/RoboTwin/issues/575) | 四个任务中，物体落稳后仍在转动，可能无法通过稳定性检查。 | 仅在落稳和检查阶段把角阻尼设为 5，结束后恢复。参考 [PR #537](https://github.com/RoboTwin-Platform/RoboTwin/pull/537)。 |
| [S03](../src/robotwin_pro/bundled/robotwin_patches_v1/0017-S03-dump-bin-ball-inertia-ball-inertia-from-mass-tas.patch) | [#574](https://github.com/RoboTwin-Platform/RoboTwin/issues/574) | `dump_bin_bigbin` 中只改质量，五颗小球的转动惯量仍然过大。 | 按实际质量和半径，将三轴转动惯量设为实心球的 `2mr²/5`。 |
| [U10](../src/robotwin_pro/bundled/robotwin_patches_v1/0016-U10-pr534-gripper-friction-finger-friction-1.0-task-.patch) | [#594](https://github.com/RoboTwin-Platform/RoboTwin/issues/594) | `place_bread_skillet` 中平底锅被夹起后可能在指间转动。 | 仅在该任务中把夹指的静摩擦和动摩擦系数都设为 1.0。参考 [PR #534](https://github.com/RoboTwin-Platform/RoboTwin/pull/534)。 |
| [P01](../src/robotwin_pro/bundled/robotwin_patches_v1/0013-P01-planner-attempt-bound-bound-cuRobo-planning-by-a.patch) | [#593](https://github.com/RoboTwin-Platform/RoboTwin/issues/593) | 高负载时，cuRobo 可能在用完 10 次规划机会前就触发 10 秒超时。 | 延长单次和批量规划的超时时间，让尝试次数决定离线采集的规划预算。失败时可能等待更久。 |
| [P02](../src/robotwin_pro/bundled/robotwin_patches_v1/0014-P02-curobo-reduction-fix-import-cuRobo-from-the-patc.patch) | [#572](https://github.com/RoboTwin-Platform/RoboTwin/issues/572) | cuRobo v0.7.8 的两个归约内核可能把共享内存里的旧值计入求和，导致重复运行的规划结果不一致。 | 加载[单独构建的补丁层](patches.md#build-the-curobo-overlay)，修复 L-BFGS 和线搜索的归约。仍需固定种子顺序和进程划分。 |

S01 仅作用于 `dump_bin_bigbin`、`pick_diverse_bottles`、`shake_bottle` 和 `shake_bottle_horizontally`。E05、E06 不影响 `place_dual_shoes`。物体标注在加载时修正，下载的资产原件保持不变。缩放、摩擦、惯量和落稳方式都会影响物理场景，比较策略时请固定这些设置。

### 三个规则专家对照

固定任务和受影响的种子，只切换表中指定的修复。下列数字来自各自版本的规则专家，分母是该次对照的场景数，不能用作学习策略的总体成功率。

| 修复 | 对照范围 | 关闭 → 开启 | 仍需注意 |
| --- | --- | --- | --- |
| A01 | `pick_diverse_bottles` 前 400 个种子中抽到 19 号瓶的 10 个 | 0/10 → 4/10 | 剩下 6 次失败都发生在放置阶段。 |
| A02 | `place_a2b_left` 中以 4 号手机为抓取物的 8 个种子 | 0/8 → 8/8 | 修正仅适用于指定朝向，不能直接套用到手机支架任务。 |
| S03 | `dump_bin_bigbin` 种子 0–39，双方均开启 S01 | 24/40 → 31/40 | 未通过落稳检查的数量从 5 减至 0。右侧 8 号桶仍然只有 0/7 成功。 |

每项的场景、组合开关和限制见[登记表的 verified 字段](../src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json)。

<a id="backports"></a>

## 从 RoboTwin 后续版本回移的改动

以下 8 项来自 7 个上游提交，其中 `b7de34c` 拆成两个独立开关。基准配置启用其中 7 项。

| 编号 | 上游提交 | v6 | 作用 |
| --- | --- | --- | --- |
| [U01](../src/robotwin_pro/bundled/robotwin_patches_v1/0005-U01-up-4babee9-grasp-none-backport-4babee9-grasp-non.patch) | [4babee9](https://github.com/RoboTwin-Platform/RoboTwin/commit/4babee9f9ceb689dd683331e9f1e7b25e12ec541) | 开启 | 抓点全部不可达时返回规划失败，停止处理无效的抓取动作，避免触发断言。 |
| [U02](../src/robotwin_pro/bundled/robotwin_patches_v1/0006-U02-up-157059c-hanging-mug-retreat-backport-157059c-.patch) | [157059c](https://github.com/RoboTwin-Platform/RoboTwin/commit/157059cafe1c8170b6ce1a0006d5afab292a1560) | 开启 | `hanging_mug` 挂杯后先反向退开 3 cm，再竖直抬高 10 cm，避免沿夹爪轴线直接撤回时蹭到挂钩。 |
| [U03](../src/robotwin_pro/bundled/robotwin_patches_v1/0007-U03-up-dd4d62b-cabinet-reach-backport-dd4d62b-put_ob.patch) | [dd4d62b](https://github.com/RoboTwin-Platform/RoboTwin/commit/dd4d62b0976b616195ed098a538c1c87a73d1774) | 开启 | `put_object_cabinet` 将拉抽屉次数从 4 次增至 5 次，缩短放置前的接近距离，改善目标可达性。 |
| [U04](../src/robotwin_pro/bundled/robotwin_patches_v1/0008-U04-up-0381302-microwave-arc-backport-0381302-open_m.patch) | [0381302](https://github.com/RoboTwin-Platform/RoboTwin/commit/0381302fe87e1f2a25e8f3357d521a55ac07e708) | 开启 | `open_microwave` 沿门铰链圆弧每步转动 0.15 rad，门把手滑脱后最多重抓两次。 |
| [U05](../src/robotwin_pro/bundled/robotwin_patches_v1/0009-U05-up-7a0fef8-stamp-preplace-backport-7a0fef8-stamp.patch) | [7a0fef8](https://github.com/RoboTwin-Platform/RoboTwin/commit/7a0fef8ba674d6e01dd2bc0a2a2bedb2b8736e64) | 开启 | `stamp_seal` 将放置前的偏移量从 10 cm 缩到 3 cm，避免远端目标的预放置姿态不可达。 |
| [U06](../src/robotwin_pro/bundled/robotwin_patches_v1/0010-U06-up-991ac96-a2b-woodenblock-backport-991ac96-a2b-.patch) | [991ac96](https://github.com/RoboTwin-Platform/RoboTwin/commit/991ac96bea20ce98a1e70a76f3970dac2701ccf3) | 开启 | `place_a2b_left` 和 `place_a2b_right` 不再抽取 `086_woodenblock` 作为待抓物 A，仍可作为参照物 B。同一种子对应的场景可能改变。 |
| [U09](../src/robotwin_pro/bundled/robotwin_patches_v1/0012-U09-up-b7de34c-hanging-mug-instr-backport-b7de34c-ha.patch) | [b7de34c](https://github.com/RoboTwin-Platform/RoboTwin/commit/b7de34ca747f75825367dc53cf6dc05e3c531c05) | 开启 | 修正 `hanging_mug` 中遗漏执行手臂或把手臂写反的指令模板，明确由右臂挂杯。 |
| [U07](../src/robotwin_pro/bundled/robotwin_patches_v1/0011-U07-up-b7de34c-antiparallel-backport-b7de34c-opposit.patch) | [b7de34c](https://github.com/RoboTwin-Platform/RoboTwin/commit/b7de34ca747f75825367dc53cf6dc05e3c531c05) | 关闭 | 向量反向时，对齐函数原本返回单位矩阵。回移版改为旋转 180°，同时改变浮点运算。因数值变化会波及其他任务且收益未获验证，保留关闭。 |

<a id="robotwin-plus"></a>

## RoboTwin 2.0-Plus 扰动修复

对照版本为 [RoboTwin 2.0-Plus 的 8f07761](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/tree/8f077616e5c3c1cb29b88db2323212d51243438a)，主要涉及[建场与观测代码](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/blob/8f077616e5c3c1cb29b88db2323212d51243438a/envs/_base_task.py)。X01–X07 移植七类扰动。下表 6 个修正开关仅在对应条件下生效。X16 还包含针对 ALOHA-AgileX 的额外物理检查。

| 编号 | 扰动与前置开关 | 触发条件与后果 | Pro 的改动 |
| --- | --- | --- | --- |
| [X08](../src/robotwin_pro/bundled/robotwin_patches_v1/0034-X08-plus-noise-fix-severity-2-or-3-and-a-directional.patch) | `noise` + X01 | `randint(2, 3)` 只能抽到 2。旋转各向同性高斯核时，运动模糊几乎没有方向变化。 | 改为从 2、3 中抽取强度，并旋转、归一化一维模糊核。[来源](https://github.com/MrZoyo/RoboTwin2.0-Plus/commit/e05a854c7850fcc787c2e1a5ab70f2730f1e4a3c) |
| [X09](../src/robotwin_pro/bundled/robotwin_patches_v1/0035-X09-plus-layout-yaw-fix-turn-X06-s-target-objects-ab.patch) | `layout` + X06 | 若模型自身的 Z 轴水平，绕局部轴做偏航会把物体转歪，例如 `stamp_seal` 中的印章。 | 把四元数乘法从 `q × dq` 改为 `dq × q`，绕世界 Z 轴旋转，保留原始抽样。 |
| [X10](../src/robotwin_pro/bundled/robotwin_patches_v1/0036-X10-plus-light-direction-fix-the-L2-light-travels-do.patch) | `light` + X02 | 采样的平行光方向朝上，与基准场景的光照方向约定相反。 | 垂直分量改用 `−cos(θ)`。这里核对的是方向，实际亮度还取决于渲染环境。 |
| [X12](../src/robotwin_pro/bundled/robotwin_patches_v1/0038-X12-plus-robot-gripper-fix-start-at-the-drawn-grippe.patch) | `robot` + X04 | 采样初始开度后，初始化流程又将两只夹爪完全打开，覆盖了扰动。 | 把各手抽取的 0.05 或 0.95 直接作为开爪步骤的目标。 |
| [X13](../src/robotwin_pro/bundled/robotwin_patches_v1/0039-X13-plus-background-ground-fix-colour-the-existing-g.patch) | `background` + X05 | 额外添加的地板与原地面共面，可能造成画面闪烁。 | 直接修改现有地面材质的颜色，避免再添加一层共面的地板。 |
| [X16](../src/robotwin_pro/bundled/robotwin_patches_v1/0042-X16-plus-robot-physical-validate-dual-arm-starts-and.patch) | `robot` + X04 + X12 | 目标开度可能超出夹指行程，手臂折叠时可能自碰撞。任务初始化还可能重置开度。 | 按可达行程换算开度，修正肩肘目标。`pick_dual_bottles` 保留开度，`adjust_bottle` 先让瓶子落稳再扰动。推理前检查实测状态。 |

**语言扰动单独实现。** `language` 使用 [X14](../src/robotwin_pro/bundled/robotwin_patches_v1/0040-X14-plus-language-templated-templated-instructions-f.patch) 的场景模板替代 X07 的文本池。Pro 通过[修订表](../src/robotwin_pro/native/pro_language_pool.json)校订自建模板。[适配器](../src/robotwin_pro/native/pro_language.py)从冻结场景中填入占位符，缺少字段或生成文本与原文相同时会报错。这些文字修订属于 Pro 自身。头相机扰动 `camera` 仅使用 X03。

<a id="optional"></a>

## 基准评测未采用的实验改动

除上面的 U07 外，下列 5 个开关在基准和七类标准扰动中均关闭。

| 编号 | 候选改动 |
| --- | --- |
| [A03](../src/robotwin_pro/bundled/robotwin_patches_v1/0004-A03-basket1-contact-raise-110_basket-v1-contact-poin.patch) | 将 1 号篮子的抓点移到篮沿。现有证据不足以纳入基准。 |
| [E07](../src/robotwin_pro/bundled/robotwin_patches_v1/0025-E07-open-microwave-no-slip-first-grasp-from-5-cm-8-m.patch) | 在 U04 基础上从 5 cm 外接近微波炉把手，目标向铰链偏 8 mm，尝试减少首次抓取滑脱。 |
| [E08](../src/robotwin_pro/bundled/robotwin_patches_v1/0026-E08-open-microwave-aligned-approach-enter-E07-s-firs.patch) | 在 U04、E07 基础上沿抓取轴直线接近，尝试避免碰到门边。两项专家策略改动均保留为实验选项。 |
| [X11](../src/robotwin_pro/bundled/robotwin_patches_v1/0037-X11-plus-light-specular-fix-apply-L3-to-the-built-sc.patch) | L3 镜面反射在物体创建前执行，可能没有改到材质。改为建场后通过 SAPIEN 渲染组件应用。需配合 X02。 |
| [X15](../src/robotwin_pro/bundled/robotwin_patches_v1/0041-X15-plus-background-wall-tint-fix-let-the-wall-colou.patch) | 带贴图的墙面会忽略 B1 传入的颜色。改为建墙后给贴图材质着色。需配合 X05。 |

## 如何核对

- 按[补丁指南](patches.md)运行 `patch-verify` 核对全关状态，运行 `patch-fidelity` 核对 8 项回移。每项的完整开关名和适用条件见[开关登记表](../src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json)。
- [基础测试](../tests/test_robotwin_patchset.py)检查加载时的标注修正、抓点选择和各开关的生效范围。[规划器测试](../tests/test_curobo_overlay.py)核对 cuRobo 补丁和构建产物。
- [扰动测试](../tests/test_robotwin_plus.py)检查模糊方向、世界轴旋转和模板选择。[物理检查](../tests/test_robotwin_physical.py)覆盖夹指行程和接触处理。[评测测试](../tests/test_robotwin_pro_plus.py)验证不合规的起点和不一致的指令会被拒绝。测试通过不能推断策略成功率。
