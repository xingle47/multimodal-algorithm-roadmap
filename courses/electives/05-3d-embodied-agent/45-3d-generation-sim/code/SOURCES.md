# 来源与参考

## 来源论文

- [DreamFusion: Text-to-3D using 2D Diffusion](https://arxiv.org/abs/2209.14988)（Ben Poole, Ajay Jain, Jonathan T. Barron, Ben Mildenhall；arXiv 2209.14988；ICLR 2023）
- [DreamFusion 项目主页](https://dreamfusion3d.github.io/)：生成资产 gallery、重打光/网格导出示例

## 官方代码

DreamFusion 论文没有公开官方训练代码；官方项目主页主要提供论文、视频、gallery 和网格导出展示。本课程没有克隆或再分发任何论文代码。

## 社区实现（非官方）

- [stable-dreamfusion](https://github.com/ashawkey/stable-dreamfusion) — 基于 PyTorch 的 DreamFusion 复现，包含 NeRF、mesh 和 3DGS 等变体；许可证以仓库 LICENSE 为准。
- [threestudio](https://github.com/threestudio-project/threestudio) — 统一的 text-to-3D 研究框架，集成 SDS、Magic3D、ProlificDreamer 等；许可证以仓库 LICENSE 为准。

这些仓库是进一步阅读和真实复现的入口，本课程的 `impl/` 与 `code/reference.py` 不依赖它们。

## 学习链接

- [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://arxiv.org/abs/2003.08934) — 体渲染与可微 NeRF 的原始论文
- [mip-NeRF 360](https://arxiv.org/abs/2111.12077) — DreamFusion 使用的场景表示基础
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — DDPM 的加噪与噪声预测目标
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — CFG 公式
- [Imagen](https://arxiv.org/abs/2205.11487) — DreamFusion 使用的文生图扩散模型
- [Dream Fields](https://arxiv.org/abs/2112.11446) — 用 CLIP 作为 2D 先验的 text-to-3D 基线
- [Magic3D](https://arxiv.org/abs/2211.10440) — 从低分辨率 NeRF 到高分辨率网格的两阶段改进
- [ProlificDreamer](https://arxiv.org/abs/2305.16213) — 变分 score distillation 与高保真 text-to-3D
- [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) — 显式高斯场景表示与快速渲染
- [Domain Randomization](https://arxiv.org/abs/1703.06907) — 具身仿真中缩小 sim-to-real gap 的经典思路

## 本课程参考实现

- `code/reference.py` 是本课程自写的可读 PyTorch 参考实现，与 `impl/core.py` 同源，但省略了批量视角、评估和训练循环，重点展示“可微点云渲染 → GMM 2D 先验 → SDS 梯度”主链路。
- `impl/core.py` 与 `impl/run.py` 是可实际运行的 toy 实验；`code/reference.py` 不需要运行，也不依赖网络、数据或预训练权重。
- 本课程代码仅用于教学，不复制上游仓库代码；论文、项目页与社区实现的版权归各自作者，使用前请阅读对应 LICENSE/条款。
