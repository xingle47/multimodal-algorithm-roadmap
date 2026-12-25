# 本课参考来源与许可

## 原始论文

- **PaLI: A Jointly-Scaled Multilingual Language-Image Model**，Xi Chen 等，ICLR 2023（notable-top-5%）。<https://arxiv.org/abs/2209.06794>
  - 本课 `paper/README.md` 的详解即围绕该论文。
  - arXiv 页面标注论文以 CC BY 4.0 许可发布；引用时请以原文和页面为准。

## 官方资源

- **PaLI 模型卡与 WebLI 数据卡**（Google Research 仓库中的 `pali/` 目录）：<https://github.com/google-research/google-research/tree/master/pali>
  - 包含论文对应的 model card、data card，说明模型能力、数据来源、预期用途和风险。
- **Google Research 博客：PaLI: Scaling Language-Image Learning in 100+ Languages**：<https://research.google/blog/pali-scaling-language-image-learning-in-100-languages/>
- **官方代码与权重说明**：截至本课编写，论文未随附 PaLI 的完整训练/推理代码和全部权重，官方公开的是模型卡、数据卡与博客说明；本仓库 `impl/` 与 `code/reference.py` 是课程自写的最小 PyTorch 教学实现，不是 Google 官方代码。想使用开放权重，可转向后续的 PaliGemma（见下）。

## 学习资料与后续工作

- **PaliGemma 文档（Hugging Face Transformers）**：<https://huggingface.co/docs/transformers/model_doc/paligemma>
  - PaLI 系谱下开放权重、适合迁移的后续 VLM，包含 SigLIP 视觉编码器与 Gemma 解码器。
- **google-research/big_vision**：<https://github.com/google-research/big_vision>
  - Google Research 的视觉模型训练代码库，包含 PaliGemma 的模型、训练器和大量迁移任务配置，是学习 PaLI 系生成式 VLM 工程实现的入口。
- **PaLI-X: On Scaling up a Multilingual Vision and Language Model**（arXiv:2305.18565）：<https://arxiv.org/abs/2305.18565>
- **PaLI-3 Vision Language Models: Smaller, Faster, Stronger**（arXiv:2310.09199）：<https://arxiv.org/abs/2310.09199>
- **PaliGemma: A versatile 3B VLM for transfer**（arXiv:2407.07726）：<https://arxiv.org/abs/2407.07726>
- **CLIP 论文**（本课先修）：<https://arxiv.org/abs/2103.00020>

## 本课代码说明

- `code/reference.py` 是**本课程的可读参考实现**，与 `impl/core.py` 同源的简化双塔图文检索代码；用于对照公式与张量形状，不是 PaLI 的官方实现，也不包含 PaLI 的生成式编码器—解码器、WebLI 预训练或多任务管线。
- `impl/core.py` 与 `impl/run.py` 为本课程原创的机制实验代码，使用合成数据，不下载任何数据或权重。
- 数据集方面，WebLI 及其 OCR 标注受原始数据卡和网页数据许可约束；本课不打包任何 WebLI 数据，只通过链接指向数据卡。若要复现论文级训练，需自行确认数据、模型卡与许可要求。

## 离线运行约定

- 本课所有实验只依赖 `torch` 与 Python 标准库，运行时不访问网络、不下载文件。
- 固定随机种子，CPU 上单次运行约 6 秒；具体环境和真实输出见 [impl/results.md](../impl/results.md)。
