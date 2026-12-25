# 参考资料与代码来源

## 来源论文

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He，SC 2020。本课 `lecture.md`、`paper/README.md` 与该论文的显存、通信和 ZeRO-DP/ZeRO-R 内容对应。
- [SC 2020 论文报告页](https://sc20.supercomputing.org/presentation/index-id=pap379&sess=sess176.html) — 会议论文的官方摘要与报告信息。

## 官方代码与文档

- [microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed) — ZeRO 的官方开源实现，论文作者所在的 Microsoft 团队维护；`deepspeed` 的 ZeRO 优化器配置是本课 Stage 1/2/3 的工程对应。
- [DeepSpeed ZeRO 教程](https://www.deepspeed.ai/tutorials/zero/) — 官方文档中对 `stage`、优化器状态/梯度/参数分片和 offload 的使用说明。
- [PyTorch FSDP 文档](https://pytorch.org/docs/stable/fsdp.html) — PyTorch 官方的 Fully Sharded Data Parallel；`FULL_SHARD`、`SHARD_GRAD_OP`、`NO_SHARD` 分别对应 ZeRO Stage 3、Stage 2 和普通 DP，但实现细节（如 FlatParameter、分片钩子、混合分片）与 DeepSpeed 不同。
- [PyTorch FSDP 教程](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — 从单机到多机的 FSDP 上手教程。
- [Megatron-DeepSpeed](https://github.com/microsoft/Megatron-DeepSpeed) — 将 Megatron-LM 的张量并行与 DeepSpeed ZeRO 结合的参考实现，对应论文中“ZeRO + 模型并行”的组合。
- [facebookresearch/fairscale](https://github.com/facebookresearch/fairscale) — 早期 PyTorch 分片训练工具（如 `FullyShardedDataParallel`），可与 FSDP 对照阅读。

## 学习与延伸阅读

- [Microsoft Research: ZeRO & DeepSpeed — New system optimizations enable training models with over 100 billion parameters](https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/) — 面向工程读者的官方介绍，概括了 ZeRO 的动机和 100B 规模结果。
- [ZeRO-Offload (arXiv:2101.06840)](https://arxiv.org/abs/2101.06840) — 把优化器状态和梯度卸载到 CPU，是本文之后的重要扩展；本论文本身没有实现这一部分。
- [ZeRO-Infinity (arXiv:2104.07857)](https://arxiv.org/abs/2104.07857) — 进一步利用 CPU 和 NVMe 内存扩展训练规模。
- [ZeRO++ (arXiv:2306.10209)](https://arxiv.org/abs/2306.10209) — 针对 ZeRO 的 all-gather / reduce-scatter 通信量做量化与分层优化，适合在理解本课通信分析后阅读。

## 本课程的参考实现

[`code/reference.py`](reference.py) 是本课程手写的可读参考实现，与 [`impl/core.py`](../impl/core.py) 同源（精简版）：它保留显存与通信公式、扁平参数分片、`reduce_scatter_mean`、`all_gather` 和 Adam 更新，去掉了模型前向/反向，用来单独展示“梯度 → 分片 → 更新 → 同步”的数据流。它不是 DeepSpeed 或 FSDP 的官方代码，也不是从这些项目复制而来；`impl/core.py` 中加入了完整的小模型训练循环，`impl/run.py` 给出可复现实验。

## 离线说明

- 本课程的 `impl/run.py`、`impl/core.py` 和 `code/reference.py` 只依赖 `torch` 与 Python 标准库，不下载模型或数据，不访问网络；`run.py` 使用 `torch.randn` 生成合成四分类数据。
- 上述论文、官方仓库和博客链接只作为延伸阅读入口，本课程没有克隆这些仓库，也没有把它们的源码复制到 `code/` 或 `impl/`。
- 各上游项目的代码许可以其仓库中的 `LICENSE` 和论文版权声明为准；本课程只引用论文中的方法、公式与事实，参考实现为本课程自行编写。
