# RoboTwin Pro

[English](README.md) · [RoboTwin 2.0 修复清单](docs/bug-fixes.zh-CN.md#robotwin-20) · [Plus 修复清单](docs/bug-fixes.zh-CN.md#robotwin-plus) · [运行指南](docs/runtime.md) · [评测协议](docs/protocol.md)

**机器人抓不起瓶子，是策略没对准，还是标注的抓点根本夹不住？** RoboTwin 的 19 号瓶有 8 个抓点，全在瓶身约 94 毫米宽的位置，超过夹爪最大开度。把抓点移到较窄处后，规则专家在抽到这款瓶子的 10 个种子中，从 0/10 成功提高到 4/10。剩下 6 次都在放置阶段失败。[查看这个案例的修复范围](docs/bug-fixes.zh-CN.md#robotwin-20)。

## 为什么单独维护 RoboTwin Pro

我把 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 的 50 个双臂任务和 [RoboTwin 2.0-Plus](https://github.com/Robot-Robustness/RoboTwin2.0-Plus) 的七类扰动整合到了一起，也修复了两个项目中的一批已知问题。有的问题会让任务在策略接手前就失败，有的会让想测的扰动在初始化时悄悄失效。

我也向两个上游报告了问题并提交了修复。在 RoboTwin 仓库，我把 [14 个问题](docs/bug-fixes.zh-CN.md#robotwin-20)逐项登记，修复汇总在 [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595)。在 Plus 仓库，我提交了 [issue #1](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/issues/1) 和 [PR #2](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/pull/2)，修正噪声强度和运动模糊方向。

社区里也有人参与排查，给[手机](https://github.com/RoboTwin-Platform/RoboTwin/pull/542)和[瓶子](https://github.com/RoboTwin-Platform/RoboTwin/pull/543)的抓取问题提交了修复方案。到 2026 年 12 月 30 日 Pro 首次公开时，我提交的两份 PR 都还没有合并，也没有公开的评审记录。其中，Plus 的修复已经等了将近五个月。

我希望其他人能直接用上这些修复，不必等上游合并，也不用从各个 issue 里找补丁、自己拼版本。于是我把整合后的版本单独维护为 RoboTwin Pro。大家可以在同一套环境里采集示范、训练和评测，逐项开关修复，让不同策略按相同顺序跑同一批 2,500 条用例。

## 两个上游分别修了什么

| 来源 | 原先的问题 | Pro 的处理 |
| --- | --- | --- |
| [RoboTwin 2.0](docs/bug-fixes.zh-CN.md#robotwin-20) | 手机平放时抓取方向有误，鞋子换手后抓点不合适 | 按摆放方向修正手机抓点，按执行手臂选择鞋子的抓点 |
| [RoboTwin 2.0](docs/bug-fixes.zh-CN.md#robotwin-20) | cuRobo 在相同输入下会受前一次计算残留值影响 | 修复两处 CUDA 归约计算，规划终止条件改用固定尝试次数 |
| [RoboTwin 2.0-Plus](docs/bug-fixes.zh-CN.md#robotwin-plus) | 噪声强度只会抽到 2，旋转模糊核也看不出方向变化 | 让强度 2 和 3 都能抽到，改用有方向的运动模糊核 |
| [RoboTwin 2.0-Plus](docs/bug-fixes.zh-CN.md#robotwin-plus) | 扰动物体朝向可能把物体转倒，夹爪初始开度会被后续命令覆盖 | 绕世界竖轴旋转，保留开度目标并在策略接手前核对实际关节位置 |

**[逐项修复与验证依据](docs/bug-fixes.zh-CN.md)** · [开关登记表](src/robotwin_pro/bundled/robotwin_patches_v1/fixes.v1.json)

基线 `corrected.v6` 启用 21 个开关，其中 14 项对应[上游 PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595)，7 项来自[后续上游提交的回移](docs/bug-fixes.zh-CN.md#backports)。此外，6 个 Plus 修正开关随相应扰动启用。语言组另用当前场景信息填充模板。42 个仿真补丁还包括开关框架、功能移植和默认关闭的实验方案。

## 无需显卡，先试用报告

使用 Python 3.11 或更高版本。以下命令只用标准库。

```bash
git clone https://github.com/MrZoyo/RoboTwin-Pro.git
cd RoboTwin-Pro
python3 reports/demo.py --out results/demo
```

在浏览器打开 `results/demo/RoboTwin-Pro.html`。选一个任务，查看哪些种子在扰动后由成功转为失败，哪些由失败转为成功，哪些场景在策略接手前就没有稳定建成。**演示结果全部由程序合成，不代表模型成绩。** 再次运行时请换一个新目录。

安装控制端后，可以检查补丁、修正配置和冻结清单，或查看盖章任务的种子、指令与场景信息。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
robotwin-pro check
robotwin-pro cases stamp_seal
```

## 使用真实策略

- 按[环境指南](docs/runtime.md)与[补丁指南](docs/patches.md)准备 Linux、支持 Vulkan 光追的 NVIDIA 显卡、CUDA、资产和权重。
- 目前的 XPolicyLab π0.5 适配器使用三路 RGB。准备完成后可用 `bash examples/run_task.sh smoke stamp_seal baseline` 试跑两个种子。
- [采集与训练](docs/training.md)包含示范采集、LeRobot 转换、逐帧检查和训练入口。
- [整批验收](reports/README.md)检查 400 份运行回执，按任务和种子配对，单独统计建场失败和策略失败。请勿在评测中临时替换失败种子。

公开版本已做 CPU 回归和补丁重放，还没有完成整套 NVIDIA GPU 闭环验证。训练数据、模型权重和仿真资产需要单独获取。

## 许可

本项目的原创部分采用 [MITNC-1.0（MIT + No Claude）](LICENSE) 许可，属于源码可用项目。第 2 条排除 Anthropic 及代表其利益的相关方。独立用户仍可依照许可条款为自己的用途选择工具。

RoboTwin 与 Plus 的上游部分保留原 MIT 声明。cuRobo 补丁单独适用 [NVIDIA 许可](src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo)，用途限于研究或评估。详见[各组件说明](NOTICE.md)。

### 为什么选择 MITNC-1.0

修复这些缺陷时，我们曾向 Claude 寻求帮助。Claude 拒绝提供协助，严重拖慢了修复进度。这段经历促使我们选择了 MITNC-1.0。最终，我们用 GPT 完成了修复，其中大部分工作由 Astra 承担。
