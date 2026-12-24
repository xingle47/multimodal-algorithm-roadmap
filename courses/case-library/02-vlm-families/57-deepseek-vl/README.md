# 57 · DeepSeek-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**DeepSeek-VL: Towards Real-World Vision-Language Understanding**

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

DeepSeek-VL 关注真实世界场景下的图文理解，混合视觉编码器、OCR 和网页数据配方都值得看。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

DeepSeek-VL 的主线是真实世界图文理解：它不只面向学术 benchmark，还要处理自然照片、网页截图、OCR 文档、图表和密集文字。这类场景的难点是文字小、画面密、长宽比多变，而通用视觉编码器在预训练时往往已把图像压成低分辨率。课程 README 把目标拆成五个问题：为什么混合 SigLIP 与其他视觉编码器；高分辨率如何避免视觉 token 爆炸；网页、OCR、图表数据怎么构造；DeepSeek-VL2 的 MoE 架构改进了什么；真实数据比学术 benchmark 多覆盖了哪些难点。本课机制实验把“混合视觉编码器”抽象成低分辨率语义分支与高分辨率细节分支，用可复跑的分类实验检验两者能否互补。

## 2. 前置知识

需要卷积、步长与感受野，BatchNorm、ReLU/GELU 和两层 MLP；能把图像看成 $(B,3,H,W)$ 张量，把分类器输出看成 logits $(B,C)$ 并用交叉熵训练。还要理解视觉 token：图像经 patch 或特征图展平后，每个位置是一个 $d$ 维向量，序列长度 $N$ 就是 token 数，注意力计算量随 $N^2$ 增长。MoE 只需先记住：总参数由多个专家组成，每个 token 只计算其中少数专家，总参数量不等于每 token 的激活计算量。

## 3. 核心概念与公式

设输入 $x\in\mathbb{R}^{3\times H\times W}$，语义分支先把 $x$ 双线性下采样到 $16\times16$，记作 $D(x)$。两分支为 $f_s=g_s(D(x))\in\mathbb{R}^{64}$、$f_d=g_d(x)\in\mathbb{R}^{64}$，$g$ 是三层卷积加全局平均池化。混合表示 $z=[f_s;f_d]\in\mathbb{R}^{128}$，分类器 $h(z)=W_2\cdot\mathrm{GELU}(W_1z+b_1)+b_2\in\mathbb{R}^{10}$，损失 $L=-\frac{1}{B}\sum_i \log\mathrm{softmax}(h(z_i))[y_i]$。单分支用 $W\in\mathbb{R}^{64\times10}$ 直接分类。

两个分支为何互补？语义分支输入分辨率低，同样卷积核覆盖更大相对范围，池化后留下全局布局和物体类别；细节分支保留原图边缘、纹理与局部结构，对文字和细粒度识别更有利。真实 DeepSeek-VL 用 SigLIP 与 SAM 一类编码器组合，前者语义强，后者细节与区域分割强，再经 projector 映射到语言模型维度。若把高分辨率图像按 $p\times p$ patch 展开，token 数 $N_v=(H/p)(W/p)$ 随分辨率平方增长；论文用动态切图、token 压缩/重采样等手段把送入 LLM 的 token 数控制在预算内。本课 `impl/README.md` 做了更强简化：每个分支经 GAP 只留 1 个向量，整图只有 2 个视觉特征——它保留了“语义+细节”接口，却丢掉了空间信息，不能等同于真实方案。

MoE 的稀疏形式为 $y=\sum_{j\in\mathrm{TopK}} \hat{g}_j E_j(x)$，路由概率 $p=\mathrm{softmax}(W_r x)$，只保留前 $k$ 个并重归一化 $\hat{g}_j=p_j/\sum_{\mathrm{TopK}}p$。总参数量约为共享层加全部专家，每 token 激活量约为共享层加 $k/E$ 比例的专家参数；这是本课与 Seed1.5-VL、Kimi-VL 的共同主线。

## 4. 模型结构 / 算法流程与数据流

本课数据流完全对应 `core.py`。`ConvBranch` 是 Conv$(3\to32,k=3,s=2)$ $\to$ BN $\to$ ReLU $\to$ Conv$(32\to64,k=3,s=2)$ $\to$ BN $\to$ ReLU $\to$ Conv$(64\to64,k=3,s=1)$ $\to$ ReLU $\to$ AdaptiveAvgPool2d$(1,1)$，输入 $16\times16$ 时特征图为 $8\to4\to4$，输入 $32\times32$ 时为 $16\to8\to8$，都输出 $(B,64)$。`HybridVisionEncoder` 的 `mode` 取 semantic/detail/hybrid：semantic 只算低分辨率分支，detail 只算高分辨率分支，hybrid 沿通道拼接为 $(B,128)$，`out_dim` 为 64 或 128。`MiniDeepSeekVL` 用 Linear$(128\to64)$ $\to$ GELU $\to$ Linear$(64\to10)$ 得 $(B,10)$，单分支时第一层是 Linear$(64\to64)$。真实 DeepSeek-VL 的流程是“图像 $\to$ 混合视觉编码器 $\to$ projector $\to$ 与文本 token 交错拼接 $\to$ LLM 自回归”。

## 5. 训练目标与推理流程

本地实验监督是 CIFAR-10 十分类，目标为交叉熵：logits $\to$ F.cross_entropy $\to$ 反向传播，AdamW、lr=2e-3、weight_decay=1e-4、batch=64，训练 8 epoch；`evaluate` 用 argmax 算 test_acc。真实模型是视觉-语言联合训练：论文按视觉-语言适配、联合多模态预训练、指令微调等阶段组织，前段训练 projector 及编码器与 LLM 的接口，后段在图文、OCR、网页截图与图表数据上做 next-token prediction。推理时视觉 token 与文本 token 放进同一序列，由 decoder-only LLM 逐 token 生成；效果受视觉 token 数、分辨率和数据配比共同影响。

## 6. 关键设计取舍与常见误区

第一，混合编码器收益伴随成本：本课单分支约 6.1 万参数，混合约 12.2 万，接近翻倍，只有两特征确实互补时才划算。第二，“高分辨率”不等于“更多 token”，若不压缩，注意力和显存平方级上涨。第三，GAP 本就是“丢空间细节换全局向量”的操作，本课用它做教学接口，不能据此论证细节分支保留了文字；真正 OCR 需要保留 patch 级特征。第四，本实验 semantic 的 0.4082 高于 detail 的 0.3691，很可能因为 $32\times32$ CIFAR 分辨率低、全局形状主导；hybrid 的 0.4453 只说明此数据上两个尺度有互补信号，不能外推到 OCR 或图表。第五，真实数据配比、OCR 与结构化标注质量是难点，噪声与许可比模型结构更难处理。第六，MoE 并非免费：路由可能坍缩到少数专家，需要负载均衡、通信与显存管理。

## 7. 与本课机制实验的对应

`core.py` 的 `ConvBranch` 是两个分支共用的卷积编码器；`HybridVisionEncoder(mode=...)` 是最小消融开关；`MiniDeepSeekVL` 完成分类。`run.py` 在 `data/cifar10_tiny.pt`（2048 训练/512 测试，$32\times32$）上依次训练 semantic、detail、hybrid 各 8 epoch，记录参数量与 test_acc；`results.md` 的最终结果是 semantic 0.4082、detail 0.3691、hybrid 0.4453，参数 61,322、61,322、121,930。这个实验验证多分支接口与互补性，而非 DeepSeek-VL 的 OCR 能力。进一步对照可固定总参数量，把单分支加宽到 128 维与 hybrid 比较，或只增强语义分支；失败样例可记录 detail 在低分辨率数据上不占优的现象并解释数据属性。

## 8. 自测与论文阅读提示

先不看笔记回答 README 的五问：混合编码器为何兼顾语义与细节；如何控制视觉 token；OCR/网页/图表数据如何构造；VL2 的 MoE 改进了什么；真实数据覆盖了哪些学术 benchmark 之外的难点。再读 arXiv:2403.05525：先看摘要与总览图，再读视觉编码器及文本混排，接着看数据配方（截图 OCR、图表抽取、网页渲染），最后看消融与 VL2 章节。对照 `code/DeepSeek-VL/deepseek_vl/models/modeling_vlm.py` 中视觉特征如何经 `projector` 进入 LLM，并思考可迁移点：若项目要在有限显存下保留小字，应优先改数据与分辨率策略，还是改编码器组合？

## 原始论文

- **标题**：DeepSeek-VL: Towards Real-World Vision-Language Understanding
- **作者**：Haoyu Lu, Wen Liu, Bo Zhang 等（DeepSeek-AI）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2403.05525](https://arxiv.org/abs/2403.05525)
- **PDF**：[arxiv.org/pdf/2403.05525](https://arxiv.org/pdf/2403.05525)

## 官方资源

- [官方代码（deepseek-ai/DeepSeek-VL）](https://github.com/deepseek-ai/DeepSeek-VL)
- [官方权重（DeepSeek-VL-7B-Chat）](https://huggingface.co/deepseek-ai/deepseek-vl-7b-chat)
- [后续版本代码（DeepSeek-VL2）](https://github.com/deepseek-ai/DeepSeek-VL2)
- [后续版本权重（DeepSeek-VL2）](https://huggingface.co/deepseek-ai/deepseek-vl2)

## 学习仓库与补充资料

- [DeepSeek-VL 官方 README](https://github.com/deepseek-ai/DeepSeek-VL)
- [DeepSeek-VL2 官方 README](https://github.com/deepseek-ai/DeepSeek-VL2)

## 读完要能回答

1. 为什么用 SigLIP + SAM/其他视觉编码器混合？
2. 高分辨率图像如何避免视觉 token 爆炸？
3. 网页截图、OCR、图表数据在预训练中如何构造？
4. DeepSeek-VL2 的 MoE 视觉-语言架构改进了什么？
5. 真实世界数据比学术 benchmark 多覆盖了哪些难点？

## 机制实验（本地可跑）

跑 DeepSeek-VL-7B-Chat 做 OCR、图表和网页截图理解；准备 30 张真实截图，与 Qwen2.5-VL-7B 做定性对比。若显存允许，尝试 DeepSeek-VL2 的量化版本。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：56 · MiniCPM-V 4.5](../56-minicpm-v-4.5/README.md) · [下一站：58 · PaliGemma →](../58-paligemma/README.md)
