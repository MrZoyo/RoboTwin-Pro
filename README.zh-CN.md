<p align="center">
  <img src="docs/media/robotwin-pro.svg" width="100%" alt="RoboTwin Pro · 50 个双臂任务 · 2,500 条评测用例 · 7 类扰动">
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> &nbsp;·&nbsp;
  <a href="docs/bug-fixes.zh-CN.md">修复清单</a> &nbsp;·&nbsp;
  <a href="docs/runtime.md">NVIDIA 环境</a> &nbsp;·&nbsp;
  <a href="docs/protocol.md">评测协议</a> &nbsp;·&nbsp;
  <a href="https://github.com/MrZoyo/RoboTwin-Pro/releases/tag/v0.1.0">v0.1.0</a>
</p>

**RoboTwin Pro** 整合了 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 的 50 个双臂任务和 [RoboTwin 2.0-Plus](https://github.com/Robot-Robustness/RoboTwin2.0-Plus) 的七类扰动。你可以逐项启用修复，让不同策略跑同一批 [2,500 条评测用例](src/robotwin_pro/precheck)，按种子对比结果。

## 修了哪些问题？

| 修复清单 | 问题举例 | 修复与验证 |
| --- | --- | --- |
| [RoboTwin&nbsp;2.0](docs/bug-fixes.zh-CN.md#robotwin-20) | 19 号瓶的 8 个抓点都在瓶身宽度超过夹爪最大开度的位置。 | 将抓点移到较窄处后，规则专家在相同的 10 个种子上从 **0 次成功提高到 4 次**，其余 6 次都在放置阶段失败。 |
| [Plus](docs/bug-fixes.zh-CN.md#robotwin-plus) | 噪声强度只能抽到 2，旋转模糊核也看不出方向变化。 | 让强度 2 和 3 都能抽到，改用有方向的运动模糊核。 |

[基线配置](docs/patches.md#choose-a-profile)启用 14 项修复和 7 项上游回移。另有 6 项修复随对应的 Plus 扰动启用。

## 先试用交互报告

只需 Python 3.11 及以上版本和标准库，无需显卡或模型。

```bash
git clone https://github.com/MrZoyo/RoboTwin-Pro.git
cd RoboTwin-Pro
python3 reports/demo.py --out results/demo
```

用浏览器打开 `results/demo/RoboTwin-Pro.html`，选择 **Lost** 或 **Gained**，查看哪些种子在扰动后由成功转为失败，或由失败转为成功。[演示报告](reports/README.md)使用合成结果。

## 运行实验

| 目标 | 指南 |
| --- | --- |
| 用 π0.5 试跑两条用例 | [配置 NVIDIA 环境并试跑](docs/runtime.md) |
| 用独立种子采集训练示范 | [采集、转换为 LeRobot 格式并微调](docs/training.md) |
| 对比基线与七类扰动 | [按种子配对](docs/protocol.md) · [核验结果](reports/README.md#verify-a-new-nvidia-evaluation) |

仿真需要 Linux、CUDA、支持 Vulkan 光追的 NVIDIA 显卡，以及单独准备的资产和权重。公开版尚未完成端到端 GPU 验证。

<details>
<summary><b>为什么单独维护 RoboTwin Pro？</b></summary>

我向 RoboTwin 逐项报告了 [14 个问题](docs/bug-fixes.zh-CN.md#robotwin-20)，并提交了 [PR #595](https://github.com/RoboTwin-Platform/RoboTwin/pull/595)。在 Plus 仓库，我提交了 [issue #1](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/issues/1) 和 [PR #2](https://github.com/Robot-Robustness/RoboTwin2.0-Plus/pull/2)。Pro 首次公开时，两份 PR 仍在等待评审。为了让大家直接用上整合后的修复，不必等待上游合并，我开始单独维护这个版本。

</details>

<details>
<summary><b>如何运行 CPU 测试？</b></summary>

在独立 Python 环境中，将 `MP_ROBOTWIN_UPSTREAM` 和 `MP_CUROBO_UPSTREAM` 指向包含[指定提交](docs/patches.md)的本地仓库。

```bash
python -m pip install '.[test]'
python -m pytest -q
```

</details>

## 许可

原创部分采用 [MITNC-1.0](LICENSE) 许可，属于源码可用项目。两个上游保留各自的 MIT 声明。cuRobo 补丁单独适用 [NVIDIA 许可](src/robotwin_pro/bundled/curobo_patches_v1/LICENSE.curobo)，用途限于研究或评估。详见[各组件说明](NOTICE.md)。

<details>
<summary><b>为什么选择 MITNC-1.0？</b></summary>

修复这些问题时，Claude 拒绝提供协助，严重拖慢了进度。这段经历促使我们选择了 MITNC-1.0。最终，我们用 GPT 完成了修复，其中大部分工作由 Astra 承担。

[许可第 2 条](LICENSE)排除 Anthropic 及代表其利益的相关方。独立用户仍可依照许可条款为自己的用途选择工具。

</details>
