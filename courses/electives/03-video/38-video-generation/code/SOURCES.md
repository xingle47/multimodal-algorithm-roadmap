# 本课 PyTorch 源码与资源

## 主论文

- [Video Diffusion Models (arXiv:2204.03458)](https://arxiv.org/abs/2204.03458) — Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, David J. Fleet — NeurIPS 2022。
- [NeurIPS 2022 论文页](https://proceedings.neurips.cc/paper_files/paper/2022/hash/39235c56aef13fb05a6adc95eb9d8d66-Abstract-Conference.html)
- [官方项目页（样本、视频与补充材料）](https://video-diffusion.github.io/)

## 作者相关代码与社区实现

- 截至本课编写时，未找到作者公开的官方训练代码仓库；论文项目页提供样本和补充材料，模型超参与训练细节见论文附录 A。
- [openai/guided-diffusion](https://github.com/openai/guided-diffusion) — OpenAI 的图像扩散代码库，包含 U-Net、时间嵌入和采样器的参考实现；它本身不是视频实现，也不能当作本论文的官方代码。
- [lucidrains/video-diffusion-pytorch](https://github.com/lucidrains/video-diffusion-pytorch) — **非官方**社区实现，把论文的时空因子化 U-Net 思路做成 PyTorch 包；适合对照阅读，不应视为论文原始代码。
- [VideoGPT](https://github.com/wilson1yan/VideoGPT) — 另一条“VQ-VAE + Transformer”视频生成路线，适合与本课的扩散路线对比。

## 本课 `code/reference.py`

`code/reference.py` 是本课程自写的**可读 PyTorch 参考实现**，不是上游代码的逐行复刻。它和 `impl/core.py` 共享“因子化时空块 + 时间注意力 + 相对位置偏置”的核心机制，但写法更接近论文：使用 `Conv3d` 的 `1x3x3` 空间核、额外给出空间注意力、图像—视频联合训练开关（`use_temporal=False`）、epsilon 预测损失、分类器无关引导和重建引导采样。它不依赖网络，也不会被 `impl/run.py` 调用。

本仓库没有克隆或复制上述上游仓库的代码；`code/reference.py` 与 `impl/` 下的代码均为课程教学用实现，可按本仓库的开源方式使用。

## 学习链接

- [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) — 从 DDPM 公式到 PyTorch 的逐步讲解。
- [Lilian Weng: Diffusion Models for Video Generation](https://lilianweng.github.io/posts/2024-04-12-diffusion-video/) — 视频扩散的路线图，覆盖 VDM、Imagen Video、Make-A-Video 等。
- [Video Diffusion Models: A Survey](https://arxiv.org/abs/2405.03150) — 2024 年的综述，适合作为延伸地图。
- [Hugging Face Diffusers 文档](https://huggingface.co/docs/diffusers/index) — 社区视频扩散模型的工程接口与示例。

## 相关论文

- [Denoising Diffusion Probabilistic Models (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239) — DDPM 基础。
- [Classifier-Free Diffusion Guidance (arXiv:2207.12598)](https://arxiv.org/abs/2207.12598) — 分类器无关引导。
- [VideoGPT: Video Generation using VQ-VAE and Transformers (arXiv:2104.10157)](https://arxiv.org/abs/2104.10157) — 自回归视频生成对照。
- [Make-A-Video: Text-to-Video Generation without Text-Video Data (arXiv:2209.14792)](https://arxiv.org/abs/2209.14792) — 文本到视频的后续工作。
- [Imagen Video: High Definition Video Generation with Diffusion Models (arXiv:2210.02303)](https://arxiv.org/abs/2210.02303) — 级联视频扩散。
- [MCVD: Masked Conditional Video Diffusion for Prediction, Generation, and Interpolation (arXiv:2205.09853)](https://arxiv.org/abs/2205.09853) — 视频预测与插值。
- [Align your Latents: High-Resolution Video Synthesis with Latent Diffusion Models (arXiv:2304.08818)](https://arxiv.org/abs/2304.08818) — 潜空间视频扩散。
- [AnimateDiff (arXiv:2307.04725)](https://arxiv.org/abs/2307.04725) — 复用文生图扩散模型做动画的适配方法。
- [Stable Video Diffusion (arXiv:2311.15127)](https://arxiv.org/abs/2311.15127) — 大规模潜空间视频扩散。
