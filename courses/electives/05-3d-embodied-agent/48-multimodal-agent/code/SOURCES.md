# 本课 PyTorch 源码与资源

## 来源论文

- VisualWebArena: Evaluating Multimodal Agents on Realistic Visually Grounded Web Tasks（Jing Yu Koh 等，2024，arXiv:2401.13649）：<https://arxiv.org/abs/2401.13649>
  - 本课原始论文详解见 [paper/README.md](../paper/README.md)；本地英文 PDF 尚未下载（PDF 不提交到 Git）。
  - 官方项目页：<https://jykoh.com/vwa>
- WebArena: A Realistic Web Environment for Building Autonomous Agents（arXiv:2307.13854）：<https://arxiv.org/abs/2307.13854>
  - VisualWebArena 的网页环境与执行式评测基座。
- Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V（arXiv:2310.11441）：<https://arxiv.org/abs/2310.11441>
  - VisualWebArena 的 SoM 观测/动作表示来源。

## 官方代码

- [web-arena-x/visualwebarena](https://github.com/web-arena-x/visualwebarena) — MIT License（版权归 Jing Yu Koh 等）
  - 包含三个自托管网站的环境、910 个任务的配置、评测脚本、caption 模型和 GPT-4V + SoM Agent 的实现。
  - 官方 README 说明了 Docker 环境、Playwright、网站 URL 环境变量和 OpenAI/Gemini API key 的配置方式。
  - 本仓库没有复制官方代码；本课的 [reference.py](reference.py) 与 `impl/core.py` 是为教学重新编写的合成环境。
- [web-arena-x/webarena](https://github.com/web-arena-x/webarena) — Apache-2.0 License
  - VisualWebArena 继承了它的可复现环境与执行式评测设计。

## 学习链接

- [Set-of-Mark 官方仓库](https://github.com/microsoft/SoM) 与 [项目页](https://som-gpt4v.github.io/)：理解在图像上叠加标记、把视觉 grounding 转成“引用标记”的思路。
- [OSWorld](https://arxiv.org/abs/2404.07972)：把视觉 grounding 与 computer-use 评测扩展到桌面环境的后续基准，可与 VisualWebArena 对照阅读。
- [VisualWebArena 官方 README](https://github.com/web-arena-x/visualwebarena/blob/main/README.md)：环境搭建、SoM agent 运行命令、人类轨迹和 agent 轨迹的下载入口。

## 本课参考实现

- [reference.py](reference.py) 是本课程的可读 PyTorch 参考实现，与 `impl/core.py` 同源但更精简：包含合成图块环境、分解式策略、行为克隆损失和一次贪心交互循环。它是教学代码，不是官方实现，也**未被设计为运行 VisualWebArena**。
- `impl/` 只使用合成数据和随机生成的标签，不下载数据或权重、不访问网络；CPU 可运行，固定随机种子，在普通机器上 60 秒内可完成。
- 如果要做真实复现或作品集任务，请按官方仓库配置自托管网站与 API key，并在沙箱/虚拟机中运行浏览器 Agent；不要在本机授予它无限制的文件、支付或账号权限。
