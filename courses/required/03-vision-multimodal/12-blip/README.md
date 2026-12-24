# 12 · BLIP

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation**

## 先修

无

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

BLIP 用统一框架同时做理解与生成，并通过 CapFilt 自举数据。它连接了 CLIP 式对比学习和生成式 VLM。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

CLIP 用对比学习把图像和文本对齐，擅长检索和零样本分类，但它只输出两个全局向量，不能生成文本，也不建模 token 级的对应关系。另一方面，网页图文对数量巨大但噪声很大：许多“描述”与图像并不相符，直接拿来训练会教坏模型。

BLIP（Bootstrapping Language-Image Pre-training）提出一个统一框架：用同一个模型同时做理解任务（检索、匹配）和生成任务（captioning、VQA），并设计 CapFilt 在训练中自动清洗噪声图文对。它要解决的是“如何用一个框架同时覆盖理解与生成”，以及“如何利用低质量网页数据而不被其拖累”。

## 2. 前置知识

- 对比学习与 InfoNCE：在 batch 内把匹配图文当成正样本，其余为负样本，做对称交叉熵。
- 二分类与 BCE：用 `BCEWithLogitsLoss` 把匹配/不匹配当作二分类，输出单个 logit。
- 自回归语言模型：给定前文预测下一个 token，损失是逐位置交叉熵；训练时用因果 mask 防止看到未来。
- 交叉注意力：文本 token 作为 query，图像 token 作为 key/value，让文本“看”图像。
- `[CLS]` token：序列开头的特殊 token，经过注意力和融合后可作为整段序列加图像的联合摘要。
- ViT / 视觉编码器：把图像切成 patch，输出一组视觉 token。
- 负样本与假负样本：负样本若其实也是正样本，会给出错误监督。

## 3. 核心概念与公式

BLIP 的三个训练目标：

**ITC（Image-Text Contrastive）**：图像和文本各经单模态编码器得到单位向量 $\mathbf{u}_i,\mathbf{v}_i$，最大化匹配对相似度、最小化其余。损失即对称 InfoNCE：

$$
\mathcal{L}_{ITC}=-\frac1B\sum_i\log\frac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ij}/\tau)}
$$

实际实现还会对第二个方向做同样计算。为使负样本更多，BLIP 使用动量编码器维护队列，不必把队列梯度传回去。

**ITM（Image-Text Matching）**：把图像 token 与文本 token 送入跨模态编码器，文本 token 通过交叉注意力读取图像，最后用 `[CLS]` 的输出接线性层做二分类：

$$
\mathcal{L}_{ITM}=-\sum_i\left[y_i\log\sigma(z_i)+(1-y_i)\log(1-\sigma(z_i))\right]
$$

其中 $y_i=1$ 表示匹配。与 ITC 的区别是：ITC 只比向量，ITM 允许 token 级交互后再判断。

**LM（Language Modeling）**：把图像条件与文本拼在一起，用因果解码器生成 caption，损失是下一 token 的交叉熵。图像信息通过编码器输出或交叉注意力进入，文本前缀作为条件。

三个目标共享视觉编码器，文本侧则按任务使用双向编码器（ITC/ITM）或因果解码器（LM）。BLIP 论文的核心结构是“编码器-解码器混合”，因此同一个模型能做检索（对比向量）也能做生成（解码器）。

CapFilt 由两个组件组成：Captioner 用图像生成若干候选描述；Filter 判断一段文本与图像是否匹配，把不匹配的原始网页文本和生成文本过滤掉。这样既给无标签图像增加了合成 caption，又清除了噪声标注。核心逻辑是“生成补充、过滤去噪”，它依赖的正是 ITM 风格的图文匹配能力。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 只实现 ITM 分支，数据流是：

```text
图像 (B,3,32,32) → ImageEncoder → (B,64,64)   64 个视觉 token
文本 (B,L) → TextEncoder（加 [CLS] 与位置编码）→ (B,L+1,64)
文本自注意力（屏蔽 padding）
文本→图像交叉注意力（query=文本，key/value=图像 token）
FFN + 残差
取 [CLS] → Linear(64,1) → (B,) 匹配 logit
```

`ImageEncoder` 用两层 stride-2 卷积把 32×32 降到 8×8，再展平成 64 个 token；`TextEncoder` 把 `[CLS]` 拼到最前面并加上可学习位置编码，同时把 mask 也拼上；`CrossModalBlock` 先做文本内部的自注意力，再做文本到图像的交叉注意力；`MiniBLIP.forward` 取 `fused[:, 0]` 接 `itm_head`。

对照完整 BLIP：图像侧是 ViT，文本侧是 Transformer；ITC 用单模态编码器、ITM 用跨模态编码器、LM 用因果解码器。本课的简化保留了 ITM 的核心结构，即“文本 token 通过交叉注意力访问图像 token”。

## 5. 训练目标与推理流程

训练时每张图构造一个正确类别的文本（正例，标签 1）和一个随机错误类别的文本（负例，标签 0），用 BCE 训练。这个二分类目标与 ITM 论文中的写法一致，只是数据换成 CIFAR 的类别 prompt。推理时把测试图和 10 个类别文本逐一送进 ITM 分支，取匹配 logit 最高的类别作为预测，评估的是“匹配排名准确率”。

本课运行结果：`MiniBLIP(vocab_size=21, d_model=64, n_heads=4)`，110,273 参数；batch=32，训练 400 步，AdamW 学习率 `2e-3`；初始排名准确率 0.1250，最终 0.2520，耗时约 2.64 秒。结果说明 ITM 分支确实学到了图文匹配信号，但准确率仍低：图像编码器从零训练、文本编码器很简单、只训练 400 步、目标还是二分类而非直接做 10 类检索。

完整 BLIP 的训练会联合优化 ITC + ITM + LM，并配合大规模数据和 CapFilt。其推理流程随任务变化：captioning 用 LM 自回归生成；检索用 ITC 的向量计算；VQA 用生成式或判别式头。本课只覆盖了其中一个分支，因此不能把 toy 指标当作 BLIP 的效果。

## 6. 关键设计取舍与常见误区

第一，ITC 和 ITM 不是二选一。ITC 便宜、适合检索，但只比较全局向量；ITM 昂贵（每个样本要过一次跨模态编码器），但能处理细粒度匹配。BLIP 把它们放进同一个模型联合训练，互相补足。

第二，ITM 需要交叉注意力，而 CLIP 不需要。CLIP 的双塔只共享最后的向量空间；ITM 要判断“这段文字是否描述这张图”，必须让文本 token 看到图像 token 的细节，例如“红色”对应图像中的哪个区域。这是结构上的本质差别。

第三，为什么用 `BCEWithLogitsLoss` 而不是交叉熵？这里每个样本单独给出一个匹配分数，是二分类而非多选一，交叉熵不适合该形式。若把 10 个类别文本一起做 softmax，问题就变成了另一种检索任务。

第四，负样本可能撞类。如果随机选到的“错误类别”恰好与正确类别相同，标签就错了，会引入噪声。本课实验中若抽到同类文本，这个负例其实是正例；实际代码需要在采样时避开，或把损失 mask 掉。这是 ITM 训练里很容易忽略的细节。

第五，CapFilt 并非万能。Captioner 本身可能生成错误描述，Filter 也可能误判，从而把正确标注滤掉。论文的动机是降低噪声、扩大可用数据，但清洗会引入新的偏差。读论文时要区分“过滤掉的噪声”和“被误伤的信号”。

## 7. 与本课机制实验的对应

`impl/core.py` 中，`ImageEncoder` 输出 `(B,64,64)`；`TextEncoder` 输出文本 token 与拼接后的 mask，形状为 `(B,L+1,64)` 与 `(B,L+1)`；`CrossModalBlock` 实现文本自注意力（`key_padding_mask=~text_mask`）与文本→图像交叉注意力两个 `nn.MultiheadAttention`；`MiniBLIP` 把三者串起来并取 `[CLS]` 做匹配。

这与课程“机制实验”的描述一致：加载或训练一个图文匹配分支，观察正负例的 logit 和排名，再手工走一遍 CapFilt 的思路——先生成候选 caption，再按图文一致性筛掉明显错误的描述。你可以进一步：
1. 把随机负样本改成“硬负样本”（相似度高的错误类别），看排名是否上升；
2. 加入一个简单的 ITC 分支，比较用纯对比与加 ITM 后的检索表现；
3. 统计错误案例，检查是视觉编码器混淆还是文本模板造成的偏差。

## 8. 自测与论文阅读提示

本课问题：BLIP 的 ITC、ITM、LM 分别是什么；编码器-解码器结构如何同时服务检索和生成；CapFilt 中 Captioner 与 Filter 各自做什么；BLIP 与 CLIP 在目标函数和结构上的差异；为什么数据清洗对多模态预训练重要。再补充：`[CLS]` 为什么能代表整对图文？若加入 ITC 分支，训练与评测会怎样变化？

阅读论文时建议先看总体框架图，理解三个目标共享哪些模块、哪些是任务专用的；再看 ITC 的动量队列与负样本处理、ITM 的负样本采样策略；最后读 CapFilt 的算法和消融。论文在视觉问答与检索上的实验，是理解“统一框架”优势的证据，但具体数值请回到原文核对，本课不转述未核实的指标。

## 原始论文

- **标题**：BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- **作者**：Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi
- **发表**：ICML 2022（2022）
- **arXiv**：[abs/2201.12086](https://arxiv.org/abs/2201.12086)
- **PDF**：[arxiv.org/pdf/2201.12086](https://arxiv.org/pdf/2201.12086)

## 官方资源

- [官方代码（salesforce/BLIP）](https://github.com/salesforce/BLIP)
- [官方框架（salesforce/LAVIS）](https://github.com/salesforce/LAVIS)
- [技术文档（Hugging Face BLIP）](https://huggingface.co/docs/transformers/model_doc/blip)
- [官方模型卡](https://huggingface.co/Salesforce/blip-image-captioning-base)

## 学习仓库与补充资料

- [LAVIS 仓库中的预训练与示例](https://github.com/salesforce/LAVIS)
- [BLIP 官方 README 的训练/推理说明](https://github.com/salesforce/BLIP)

## 读完要能回答

1. BLIP 的 ITC、ITM、LM 三个训练目标分别是什么？
2. 编码器-解码器结构如何同时服务检索和生成？
3. CapFilt 中的 Captioner 和 Filter 各做什么？
4. BLIP 与 CLIP 的目标函数和模型结构差异是什么？
5. 为什么数据清洗对多模态预训练重要？

## 机制实验（本地可跑）

加载 BLIP 做 image captioning 和 VQA；拿 20-50 张图观察 caption 质量。再手工走一遍 CapFilt 思路：先生成候选 caption，再按图像-文本一致性筛掉明显错误的描述。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：11 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck](../11-multimodal-fusion/README.md) · [下一站：13 · BLIP-2 →](../13-blip-2/README.md)
