# 47 · Qwen2.5-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen2.5-VL Technical Report**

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

Qwen2.5-VL 是 2025 年开源 VLM 的重要基线，文档解析、视觉定位、视频理解和 GUI Agent 都有覆盖。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Qwen2.5-VL 是 2025 年开源 VLM 的重要基线，覆盖文档解析、视觉定位、视频理解和 GUI Agent。它的视觉侧要处理高分辨率图像，语言侧要处理长视频和长文档，因此本课聚焦两个机制：ViT 中的窗口注意力，以及视频的动态 FPS 与绝对时间编码。

## 1. 这课解决什么问题

高分辨率图像会产生大量视觉 token。若 ViT 的每一层都做全图自注意力，token 数 $N$ 的平方级开销会让 OCR、文档和截图理解变得昂贵。Qwen2.5-VL 在视觉编码器中使用窗口注意力：多数层只在局部窗口内计算注意力，少数层做全局注意力，让窗口之间交换信息。这样既降低高分辨率下的计算量，又保留整图理解。

视频还带来时间维度的问题：固定帧率抽帧可能让长视频 token 爆炸，也可能让快速动作丢失；只用帧序号表示时间，模型难以理解“第几秒发生了什么”。Qwen2.5-VL 用动态 FPS 采样控制帧数，用绝对时间编码把时间戳注入位置表示。文档解析、定位和 GUI Agent 则分别要求结构化输出、坐标输出和动作输出。读完后应能解释窗口注意力如何降低开销、动态 FPS 和绝对时间 token 如何处理视频、三类任务的输入/输出格式、为什么适合长视频，以及到 Qwen3-VL 的架构升级。

## 2. 前置知识

需要理解 ViT 的 patch 化、自注意力、LayerNorm、残差和位置编码；理解窗口切分：把 $(B,H,W,C)$ 变成 $(B\cdot n_W,w^2,C)$，窗口内做注意力再还原。还要知道复杂度 $\mathcal{O}(N^2)$ 与 $\mathcal{O}(N\cdot w^2)$ 的来源。视频部分需要知道帧率、时间戳、抽帧和 token 预算；文档部分需要知道 OCR、版面分析、表格和 HTML 结构；GUI Agent 需要知道截图、坐标点击和动作序列。

本课实现把 LLM 换成分类头，因此重点是窗口注意力的形状变换和全局层的作用。读者应能读懂 `WindowAttention` 的 reshape/permute、`GlobalAttention` 的展平、以及 `MiniQwen2_5VL` 的 $8\times8$ 网格如何切成 $2\times2$ 个 $4\times4$ 窗口。

## 3. 核心概念与公式

**窗口注意力。** 设 token 数 $N=H\cdot W$，窗口边长 $w$（以 token 计），窗口数 $n_W=(H/w)(W/w)$。全图注意力比较 $N^2$ 对 token；窗口注意力每个窗口有 $w^2$ 个 token，总比较次数为 $n_W\cdot(w^2)^2=N\cdot w^2$。当 $w$ 固定时，复杂度从 $\mathcal{O}(N^2)$ 降到 $\mathcal{O}(N\cdot w^2)$。本课 $8\times8$ 网格、$w=4$：$N=64$，$n_W=4$，每个窗口 16 个 token；全图 4096 对，窗口内 $4\times256=1024$ 对。

**全局层。** 如果所有层都只有窗口注意力，窗口之间永远不交流，模型只能看到局部。Qwen2.5-VL 在多数窗口层之后保留少量全局注意力层；本课用 2 个 `WindowBlock` 加 1 个 `GlobalBlock` 模拟。全局层的复杂度仍是 $\mathcal{O}(N^2)$，因此不能每层都用；它负责把局部信息汇总到整图。

**动态 FPS 与绝对时间。** 视频可以按固定 FPS 抽帧，但长视频会产生过多帧，短视频又可能采样不足。动态 FPS 根据视频时长/内容调整抽帧率，使帧数落在预算内。绝对时间编码则把每帧的时间戳（秒）作为 M-RoPE 的时间坐标，而不是只用帧序号；这样模型能区分“第 1 帧”和“第 1 秒”，也能处理可变帧率。时间坐标与空间坐标 $(h,w)$ 一起进入 M-RoPE，注意力因此依赖 $\Delta t$、$\Delta h$、$\Delta w$。

**三类任务的输出格式。** 文档解析通常输出结构化文本/HTML 与版面坐标，保留标题、段落、表格和阅读顺序；视觉定位输出物体边界框坐标（如 $(x_1,y_1,x_2,y_2)$）；GUI Agent 输入截图和指令，输出点击坐标、输入文本或动作序列。它们都依赖“图像 $\to$ 文本/坐标”的生成接口，但评测协议不同：文档看结构/文字准确率，定位看 IoU/命中率，Agent 看任务成功率。

**长视频为什么可行。** 长视频的 token 数约为帧数 $\times$ 每帧 token 数。动态 FPS 控制帧数，窗口注意力降低每帧编码成本，绝对时间编码保留时间语义，M-RoPE 统一时空位置，长上下文容纳更多帧。代价是仍受上下文长度、显存和延迟限制，必须做帧采样和 token 预算。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,64,64)$

$\to$ 加可学习 `pos_embed`$(1,64,64)$ $\to$ reshape 为 $(B,8,8,64)$

$\to$ `WindowBlock` $\times 2$：$4\times4$ 窗口切分 $\to$ 窗口内自注意力 $\to$ 还原 $\to$ FFN 残差

$\to$ `GlobalBlock`：全部 64 个 token 做一次全局注意力 $\to$ FFN 残差

$\to$ 对 $H$、$W$ 求平均 $\to$ $(B,64)$ $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(64,10)$。

`WindowAttention` 把 $(B,H,W,C)$ reshape 成 $(B,n_H,w,n_W,w,C)$，permute 成 $(B,n_H,n_W,w,w,C)$，再 view 成 $(B\cdot n_H\cdot n_W,w^2,C)$，用 `nn.MultiheadAttention` 做窗口内注意力，最后反向还原。`WindowBlock` 是 pre-norm 的窗口注意力 + MLP 残差块。`GlobalAttention` 把 $(B,H,W,C)$ 展平成 $(B,N,C)$ 做全图注意力；`GlobalBlock` 是它的残差版本。`MiniQwen2_5VL` 串起 patch、位置、窗口层、全局层、平均池化和分类。

真实 Qwen2.5-VL 的视觉编码器在多数层使用窗口注意力、少数层使用全局注意力，并配合 native dynamic resolution 产生可变数量 token；语言模型使用 M-RoPE 处理文本、图像和视频。视频侧还有动态 FPS 和绝对时间编码；文档侧有 QwenVL HTML 格式；GUI Agent 侧把截图和指令转成动作。

## 5. 训练目标与推理流程

本课是 10 类分类，损失为交叉熵，优化器 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/results.md` 报告 108,426 个参数、最终 test_acc=0.4199、test_loss=1.8447。它验证了 $8\times8=64$ 个 token 被切成 4 个 $4\times4$ 窗口、每个窗口独立做注意力、再通过全局层交互，最终准确率高于随机 10%。同一份结果还提到，该结果高于 46 课 M-RoPE 的 34.18%，说明在本小图上窗口切分配合全局层提供了更合适的归纳偏置；这不是 Qwen2.5-VL 的真实规模。

真实 Qwen2.5-VL 的训练目标是自回归下一个 token 的负对数似然，数据覆盖文档、OCR、定位、视频、GUI 等多任务；动态分辨率、动态 FPS 和绝对时间在预处理阶段生成位置。推理时，图像/视频先按分辨率与帧率策略编码，视觉 token 与文本拼接后送入 LLM；文档任务解码结构化文本，定位任务解码坐标，Agent 任务解码动作。长视频推理还要做帧采样、token 预算和上下文管理。

从 Qwen2.5-VL 到 Qwen3-VL，架构升级包括 interleaved-MRoPE、DeepStack、更长上下文（256K）和 thinking 模式；这些是课程 48 的主题。

## 6. 关键设计取舍与常见误区

**窗口注意力 vs 全图注意力。** 窗口注意力降低高分辨率成本，但牺牲了跨窗口的直接交互；全局层补上这一点，但全局层仍是 $\mathcal{O}(N^2)$，不能无限增加。窗口大小 $w$ 越大，局部上下文越强，但每 token 的计算量按 $w^2$ 增长；$w$ 越小越省，但需要更多层或全局层来扩大感受野。

**与 Swin 的区别。** Swin 用移位窗口 + PatchMerging 形成层级；本课为了聚焦 Qwen2.5-VL 的窗口注意力，省略了移位和层级合并，只保留窗口切分和一次全局交互。真实 Qwen2.5-VL 的视觉编码器也不是 Swin 的简单复制：它保留分辨率、用窗口/全局混合，而不是靠 PatchMerging 下采样。不要把“窗口注意力”直接等同于“Swin”。

**动态 FPS 不是固定 FPS。** 固定 FPS 对长视频会产生过多帧，对短视频可能采样不足；动态 FPS 根据时长/内容调整，目标是让帧数落在预算内。绝对时间编码也不是帧序号：帧序号只表示顺序，时间戳能表示真实时间间隔，对可变帧率和长视频更重要。

**文档、定位、Agent 不是同一任务。** 文档解析要结构（标题、段落、表格、阅读顺序），定位要坐标，Agent 要动作。它们共享“图像 $\to$ 文本/坐标”的接口，但训练数据、输出格式和评测指标不同。把文档解析当成纯 OCR、把 Agent 当成图像描述，都会忽略结构和动作。

**常见误区。** “窗口注意力已经足够，不需要全局层”错误；“全局层越多越好”忽略了 $\mathcal{O}(N^2)$ 成本；“窗口注意力就是 Swin”忽略了移位和层级；“动态 FPS 就是固定抽帧”错误；“绝对时间就是帧序号”错误；“长视频只靠长上下文”忽略了帧采样和 token 预算；“视觉 token 越多越好”忽略了显存和延迟。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制对应：`WindowAttention` 实现窗口内多头注意力，`WindowBlock` 是窗口注意力 + FFN 残差，`GlobalAttention` 实现全图注意力，`GlobalBlock` 是全局残差块，`MiniQwen2_5VL` 串起 patch、位置、窗口层、全局层、平均池化和分类。`impl/run.py` 的 `evaluate`、`main` 负责训练与测试。

`impl/results.md` 验证了：$8\times8=64$ 个图像 token 被切成 4 个 $4\times4$ 窗口；每个窗口独立做 `nn.MultiheadAttention`，再通过 `GlobalBlock` 做全局交互；最终准确率 41.99%，高于随机 10%；模型 108,426 参数，训练 15 epochs 用时 17.80 秒。

课程 README 的机制实验要求在本地部署 Qwen2.5-VL-7B-Instruct，完成中文文档 OCR、表格问答、物体定位三个任务，并与 Qwen2-VL 在 100 条评测上比较准确率、显存和 p95 延迟。当前 `impl` 没有加载官方权重，也没有文档/视频/Agent 评测，因此这部分需要额外完成；本课代码只验证窗口注意力数据流。可做的消融：去掉全局层、把窗口层换成全图注意力、改变窗口大小、改变窗口层数、与 Swin 的移位窗口对比，观察准确率和计算量。

## 8. 自测与论文阅读提示

合上材料回答：1）ViT 中的 window attention 如何降低高分辨率图像的注意力开销？2）动态 FPS 和绝对时间 token 怎样处理视频？3）文档解析、定位、GUI Agent 分别用什么输入/输出格式？4）为什么 Qwen2.5-VL 适合做长视频理解？5）Qwen2.5-VL 到 Qwen3-VL 的架构升级是什么？6）为什么需要全局层，窗口大小如何影响计算量与精度？

阅读 Qwen2.5-VL 技术报告（arXiv:2502.13923）时，先看视觉编码器的窗口注意力与全局层，再看动态 FPS、绝对时间编码和 M-RoPE，最后看文档解析、定位、GUI Agent 和长视频评测。注意论文的模型规模、分辨率和分数与本课 $8\times8$ 网格的 toy 实验不是同一量级。读完后对照 Qwen3-VL（arXiv:2511.21631）的 interleaved-MRoPE、DeepStack 和 256K 上下文，说明“高分辨率 + 长视频”路线下一步要解决什么问题。官方代码与权重见 QwenLM/Qwen2.5-VL。

## 原始论文

- **标题**：Qwen2.5-VL Technical Report
- **作者**：Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge 等（Qwen Team）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2502.13923](https://arxiv.org/abs/2502.13923)
- **PDF**：[arxiv.org/pdf/2502.13923](https://arxiv.org/pdf/2502.13923)

## 官方资源

- [官方代码（QwenLM/Qwen2.5-VL）](https://github.com/QwenLM/Qwen2.5-VL)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen2.5-VL-7B-Instruct）](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

## 学习仓库与补充资料

- [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL)
- [Qwen3-VL cookbooks（后续版本的实战示例）](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)

## 读完要能回答

1. ViT 中的 window attention 如何降低高分辨率图像的注意力开销？
2. 动态 FPS 和绝对时间 token 是怎样处理视频的？
3. 文档解析、定位、GUI Agent 分别用什么输入/输出格式？
4. 为什么 Qwen2.5-VL 适合做长视频理解？
5. Qwen2.5-VL 到 Qwen3-VL 的架构升级是什么？

## 机制实验（本地可跑）

本地部署 Qwen2.5-VL-7B-Instruct，完成三个任务：中文文档 OCR、表格问答、物体定位。与 Qwen2-VL 在 100 条评测上比较准确率、显存和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：46 · Qwen2-VL](../46-qwen2-vl/README.md) · [下一站：48 · Qwen3-VL →](../48-qwen3-vl/README.md)
