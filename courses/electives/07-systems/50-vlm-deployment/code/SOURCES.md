# 本课来源与参考实现

## 原始论文

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Woosuk Kwon 等，SOSP 2023，DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165)。本课 `lecture.md` 和 `paper/README.md` 的主要来源。

## 官方实现与文档

- [vllm-project/vllm](https://github.com/vllm-project/vllm) — 论文作者开源的 LLM 服务系统，采用 PagedAttention；Apache-2.0 许可证。
- [vLLM 官方文档](https://docs.vllm.ai/) — 安装、PagedAttention、调度、量化与多模态输入的官方说明。
- [vLLM 论文项目页](https://github.com/vllm-project/vllm) — 最新代码、issue 与版本变更以仓库为准。

## 学习与延伸阅读

- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://arxiv.org/abs/2206.01603) — OSDI 2022；iteration-level scheduling 的代表系统，是论文的主要对比基线。
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — 从注意力计算与 IO 角度优化长序列；与 PagedAttention 正交。
- [LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326) — 本课前置的 VLM 代表工作，帮助理解视觉 token 如何进入语言模型。
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191) — 动态分辨率、patch 合并与视觉 token 预算的实例。
- [LLaVA-NeXT / LLaVA-OneVision 官方仓库](https://github.com/LLaVA-VL/LLaVA-NeXT) — 视觉编码器、projector 与多图/视频输入的参考实现。
- [Qwen2-VL 官方仓库](https://github.com/QwenLM/Qwen2-VL) — 动态视觉 token 与模型使用的参考代码。
- [Hugging Face Text Generation Inference](https://github.com/huggingface/text-generation-inference) — 另一类生产级 LLM/VLM 推理服务栈。

## 本课程内的参考实现

- [code/reference.py](reference.py) 是本课程自写的可读 PyTorch 参考实现，用 block table 管理分页 KV cache，并实现分页注意力；它与 [impl/core.py](../impl/core.py) 中的机制同源，但结构更紧凑，可直接运行做小规模自检。
- `reference.py` 不依赖 vLLM、不下载权重、不访问网络；只使用 `torch` 与 Python 标准库。它演示逻辑块到物理槽位的映射、按需扩容、按块读写和注意力与连续 KV 的数值对比，不是完整的服务系统。
- 本课程的 `impl/core.py`、`impl/run.py` 同样是教学用途的自写代码，使用合成请求和解析公式，不包含上游代码的复制；实验数据不由外部数据或预训练权重生成。
- 若后续把 vLLM 或其他上游仓库的代码复制到本课程目录，应保留其原始 LICENSE、版权声明和 commit/版本记录，并说明修改内容。

## 许可与文件状态

- vLLM 采用 Apache-2.0 许可证；其他链接对应的项目请以各自仓库的 LICENSE 为准。
- 原始论文的版权归作者/出版方所有；课程不提交 PDF，`paper/README.md` 只保留标题、作者、发表信息、arXiv 链接和解读。
- 本课程不包含模型权重、数据集或第三方源码副本；运行 `impl/run.py` 不需要网络。
