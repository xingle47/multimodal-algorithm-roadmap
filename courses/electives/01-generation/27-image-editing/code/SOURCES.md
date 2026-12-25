# 本课来源与参考实现说明

## 原始论文

- [Adding Conditional Control to Text-to-Image Diffusion Models（ICCV 2023）](https://arxiv.org/abs/2302.05543)
  - 作者：Lvmin Zhang, Anyi Rao, Maneesh Agrawala
  - 论文全文、补充材料（实现参数、用户研究细节）均以 arXiv 为准。

## 官方代码与模型

- [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet) — MIT License
  - 官方实现与预训练权重入口；[训练文档](https://github.com/lllyasviel/ControlNet/blob/main/docs/train.md)说明了数据格式、批大小和学习率等设置。
  - 官方仓库的 `cldm/` 下可以对照零卷积、U-Net 连接和条件编码器的实现。
- [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) — 模型权重遵循模型卡标注的 CreativeML OpenRAIL-M 许可（使用前以模型卡为准）
  - 本课的冻结底座在论文和官方代码中采用 Stable Diffusion。
- [huggingface/diffusers](https://github.com/huggingface/diffusers) — Apache-2.0
  - 提供 ControlNet 与 IP-Adapter 的推理/训练管线，可用于 real_practice。
- [tencent-ailab/IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) — MIT License
  - 图像提示适配器参考实现；与本课的 ControlNet 形成「图像提示 vs 空间结构控制」的对照。

## 学习链接

- [Hugging Face Diffusers：ControlNet](https://huggingface.co/docs/diffusers/using-diffusers/controlnet) — 条件图输入、`controlnet_conditioning_scale` 与推理流程。
- [Hugging Face Diffusers：IP-Adapter](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter) — 图像提示与文本提示的组合。
- [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) — 从 q_sample、训练目标到采样的推导入门。
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — CFG 的原始论文。
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) — Stable Diffusion 的潜空间 U-Net 结构。

## 本课实现说明

- [code/reference.py](reference.py) 是本课程独立编写的 **可读 PyTorch 参考实现**，不是上游代码的逐行翻译：它用一个小型像素空间 U-Net 复现「冻结底座 + 编码器副本 + 三个零卷积」的结构，并在 `__main__` 中做一次 shape/初始化恒等性检查。该文件不参与 `impl/` 实验，也不需要下载任何权重。
- [impl/core.py](../impl/core.py) 与 [impl/run.py](../impl/run.py) 是课程机制实验，在合成的 2D 四模式数据上验证条件去噪、CFG 和零卷积控制分支；它们与 `reference.py` 是两套独立实现。
- 本课没有随仓库分发上游源码、数据集或模型权重。`impl/` 的数据完全合成，运行时不访问网络，也不下载任何文件。
- 使用上游代码或权重前，请以各仓库/LICENSE 与模型卡为准；ControlNet 与 IP-Adapter 为 MIT，Diffusers 为 Apache-2.0，Stable Diffusion v1.5 为 CreativeML OpenRAIL-M。
