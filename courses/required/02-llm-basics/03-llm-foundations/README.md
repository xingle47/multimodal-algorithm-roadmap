# 03 · LLM 组件：Tokenizer、归一化、激活与解码

> L · LLM 基础　｜　必修　｜　主论文：**LLaMA: Open and Efficient Foundation Language Models**

> **提示**：本课不重新教 attention 的公式；先用第 02 课 Transformer 打下 attention 基础，或在诊断通过后把第 02 课当作前置读。

## 先修

01 · 基础诊断（数学·PyTorch·评测）

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [原始论文详解](paper/README.md)

## 为什么读它

现代 VLM 的语言塔不是“黑盒 Transformer”。你需要知道 tokenizer 怎样切词、RMSNorm/SwiGLU/残差如何工作、词表与输出层如何共享，以及解码时 temperature/top-k/top-p 如何改变输出。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

现代 VLM 的语言塔不是“黑盒 Transformer”。本课把几个看起来零碎、实际决定模型能力和训练稳定性的组件拆开：BPE 怎样把文本切成子词、RMSNorm 与 LayerNorm 差在哪、SwiGLU 为什么常见、输入 embedding 与输出 lm_head 为什么可以共享权重、解码时 temperature/top-k/top-p 怎样改变分布。`impl/core.py` 从零实现 BPE 合并、RMSNorm、SwiGLU、因果注意力、Pre-LN block 和采样，并训练一个 1–2M 参数的字符级小模型做对照。学完应能回答 README 的六个问题，且能把每个组件对应到张量形状。

## 2. 前置知识

需要 01 课的概率/梯度基础和 02 课的注意力、残差、LayerNorm。具体包括：softmax、交叉熵、矩阵乘法、`nn.Module` 与 autograd。BPE 部分需要一点正则表达式和计数概念；采样部分需要知道概率分布和累积分布。若对 Transformer 的 $Q/K/V$ 还不熟，先回看 02 课。

## 3. 核心概念与公式

**Tokenizer。** BPE 从字符开始：先把文本预切成单词、数字、空白和标点，统计每个词型；再统计所有相邻符号对的加权频次，反复合并最高频的一对，直到达到指定次数或频次小于 2。编码时按训练得到的合并顺序应用规则，解码时直接把符号拼回。词表大小由字符集加合并产物构成。WordPiece 也做子词合并，但选择合并的依据更偏向语言模型似然，并用 `##` 表示词中片段；SentencePiece Unigram 把文本视为原始字符流，用概率模型在多个候选切分中选择整体概率较高的那个，不依赖预分词。三者的核心差别在“候选切分如何产生、按什么准则选”，不是只有名字不同。

**归一化。** LayerNorm 对每个 token 的特征维做中心化和缩放：$y=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta$，其中均值 $\mu$ 和方差 $\sigma^2$ 都在最后一维上统计。RMSNorm 不减均值，只除以均方根：$\mathrm{RMS}(x)=\sqrt{\mathrm{mean}(x^2)+\varepsilon}$，$y=\gamma x/\mathrm{RMS}(x)$。它少了 $\mu$ 和 $\beta$，参数更少、计算更省，但保留了逐通道缩放。Pre-LN 把归一化放在子层之前：$x\leftarrow x+\mathrm{Attn}(\mathrm{LN}(x))$，$x\leftarrow x+\mathrm{FFN}(\mathrm{LN}(x))$；这样残差支路保持恒等，梯度更容易回传，深层训练更稳定。最终还要一个输出 LayerNorm。

**FFN。** ReLU FFN：$\mathrm{FFN}(x)=W_2\mathrm{ReLU}(W_1x)$，两个矩阵。SwiGLU：$\mathrm{SwiGLU}(x)=W_2(\mathrm{SiLU}(W_1x)\odot W_3x)$，其中 $\mathrm{SiLU}(z)=z\cdot\mathrm{sigmoid}(z)$，$\odot$ 是逐元素乘；它有三个矩阵，多出的门控分支提供更强的非线性。为对齐参数量，SwiGLU 的隐藏层通常取比 $4C$ 小一些，常见约 $8C/3$；不能只按表面宽度比较。

**权重共享。** 输入 embedding 是查表矩阵 $E\in\mathbb{R}^{V\times C}$，输出 lm_head 是 $W\in\mathbb{R}^{V\times C}$；共享即令 $W=E$。好处是省下 $V\times C$ 个参数，并让输入/输出语义空间一致；风险是两者需求未必相同，某些任务或小词表下不共享可能更灵活。本实现选择共享。

**解码。** 给定 logits $z$，温度 $\tau$ 后概率为 $\mathrm{softmax}(z/\tau)$。$\tau$ 越小分布越尖、越确定；$\tau$ 越大越平坦、越随机。top-k 只保留概率最高的 $k$ 个 token 后重新归一化；top-p（nucleus）按概率从大到小累加，保留累计刚达到 $p$ 的最小集合，再归一化。两者都改变采样分布，不是重新训练模型；top-p 的候选数是动态的，top-k 是固定的。

## 4. 模型结构 / 算法流程与数据流

`bpe_pretokenize` 用正则切成空白、字母、数字和单字符标点；`bpe_train` 返回合并表和词表；`bpe_encode` 对每个预切词依次应用合并；`bpe_decode` 直接拼接。`RMSNorm.forward` 对 $(B,T,C)$ 的最后一维求均方，再乘以可学习 weight。`SwiGLU` 与 `ReLUFFN` 都是 $C\to\text{hidden}\to C$，前者有三个线性层，后者两个。`CausalSelfAttention` 做 $(B,T,C)\to(B,H,T,D)$ 的 $Q/K/V$、下三角 mask、softmax、加权求和并合并头，同时返回注意力权重。`Block` 先 `norm1` 再注意力、加残差，再 `norm2` 再 FFN、加残差。`TinyLM` 含 token embedding、可学习位置 embedding、4 个 block、final norm 和共享 lm_head，输入 $(B,T)$ 输出 $(B,T,V)$ logits。`sampling_probs` 处理一维 logits，最终 `generate` 以 batch=1 自回归生成并截断到 max_len。`total_params` 统计所有参数。

## 5. 训练目标与推理流程

训练目标是字符级 next-token 交叉熵：给定前缀预测下一个字符，logits 形状 $(B,T,V)$，目标 $(B,T)$。实验比较三种配置：LN+ReLU、LN+SwiGLU、RMS+SwiGLU，参数量都在 1.06M 左右（实际输出 1,060,928、1,060,928、1,059,344），用相同的 60 步训练。实际结果中三者训练损失都从约 4.05 降到约 2.67，验证损失在 2.59–2.63 之间，生成了 60 个字符的短文本。这个 mini 实验只用于检查组件和对照逻辑，不能据一次 toy 结果断言 SwiGLU 或 RMSNorm 更好。BPE 实验中 200 次合并得到 258 的词表，2000 字符编码成 1150 token，压缩率 0.575，且 roundtrip 为真，说明编码可逆。采样探针显示：$T=1$ 时 top1 概率 0.602、熵 1.170；$T=0.5$ 时 top1 0.860、熵 0.491；$T=2$ 时 top1 0.370、熵 1.675；top-k=3 和 top-p=0.9 都保留了 3 个候选。RMSNorm 探针的 token 均值约 -0.1304，LayerNorm 则为 0.0000，直观体现“是否减均值”的差别。

## 6. 关键设计取舍与常见误区

第一，BPE 的合并次数直接决定词表大小：词表太小切得碎、序列长；太大则 embedding 和 lm_head 参数变多，稀疏 token 难训练。第二，预分词规则会影响最终 token，空白和标点的处理方式要支持可逆。第三，特殊 token（BOS/EOS/PAD/图像 token）应该显式加入 tokenizer 并分配到 embedding 行，不能靠字符串拼接；多模态模型还要为视觉 token 预留位置和 embedding。第四，RMSNorm 不中心化不等于“没有归一化”，它仍控制尺度；Pre-LN 的残差直连是训练深层网络的关键，不要误把 LN 加在残差之后。第五，SwiGLU 多一个矩阵，参数和显存更高，比较时要在相同参数量下进行。第六，权重共享不是无条件更好，需检查词表大小和输入/输出分布。第七，温度、top-k、top-p 是推理期策略，不会改变模型参数；它们能减少重复或增加多样性，也可能引入错误，不能把某个采样策略的效果当成模型能力。

## 7. 与本课机制实验的对应

本课实验由 `bpe_train/bpe_encode/bpe_decode` 验证 tokenizer 合并与可逆性，由 `RMSNorm`、`SwiGLU`、`ReLUFFN` 验证组件，由 `CausalSelfAttention`、`Block`、`TinyLM` 串起语言模型，由 `sampling_probs`、`sample_token`、`generate` 验证解码。`run.py` 打印 BPE 合并样例、词表与压缩率，做 Norm 探针，再对比三种 block 变体的 loss、验证损失和参数量，最后生成文本。结果中的数值如 BPE roundtrip 为真、RMSNorm token 均值为负、top-k/top-p 候选数、采样熵和变体 loss，都可以在 `impl/results.md` 中复现。README 的真实任务更进一步：加载小型 Llama/Qwen，打印词表、special tokens、RMSNorm/SwiGLU 层结构和参数占比，并在不同温度/top-p 下各生成 20 条，记录重复率、长度和延迟；这一步能把 toy 组件和真实模型对上。

## 8. 自测与论文阅读提示

先回答 README 的六个问题：BPE/WordPiece/Unigram 的切词与词表构建差异、LayerNorm 与 RMSNorm、Pre-LN、SwiGLU 参数、权重共享、三种解码参数，以及特殊 token 的进入方式。读主论文《LLaMA: Open and Efficient Foundation Language Models》（arXiv:2302.13971）时关注 tokenizer、RMSNorm、SwiGLU 和训练稳定性，再读 BPE（arXiv:1508.07909）、RMSNorm（arXiv:1910.07467）、GLU Variants（arXiv:2002.05202）和 Pre-LN（arXiv:2002.04745）。读完后对照 `impl/core.py` 回答“哪个矩阵形状对应哪个公式”，并做一个小实验：只改 temperature 或 top-k，观察生成文本的重复率与多样性。注意 toy 结果只说明机制方向，不能写成论文复现。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：LLaMA: Open and Efficient Foundation Language Models
- 作者：Hugo Touvron 等（Meta AI）
- 发表：arXiv 技术报告（2023）
- arXiv：<https://arxiv.org/abs/2302.13971>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only llm-foundations --papers`）

### 1. 研究背景与问题

大语言模型在 2022 年前后展示了强大的少样本能力，但最先进的模型往往参数规模巨大、训练数据不公开、训练成本极高，主要只有大型机构能够复现和部署。Chinchilla 等缩放研究进一步指出，在固定的训练计算预算下，模型参数量和训练 token 数应当一起增大；如果只把模型做大而训练数据不足，计算效率并不理想。然而，训练预算和推理预算不是同一件事。更小的模型在给定延迟和显存下更容易部署，如果给它更多训练 token，是否能在广阔的下游评测上达到甚至超过远大于它的模型？这是 LLaMA 技术报告要回答的中心问题。

LLaMA 的作者提出的目标更加具体：只使用公开可用的数据源，训练一组从 7B 到 65B 的 foundation language model，并展示“较小模型配合更长训练”的路线能够具有很强的竞争力。这里的 foundation model 指的是主要靠大规模自监督预训练获得通用能力的基座模型，而不是已经针对聊天或指令遵循专门对齐的模型。作者希望这些模型能成为研究社区继续训练、微调和分析的基础，同时把训练数据组成、模型结构、优化设置和主要评测结果完整写出来。

因此，这篇论文不是提出某一个全新的注意力公式或优化器，而是一份技术报告：它把已有的 Transformer 改进组合到同一套大模型训练配方中，在公开语料上完成多个规模的训练，并通过广泛的基准评测来支持其规模效率主张。读者应把它当作“开放基座模型训练实践与证据”的文献，而不是把每一项组件都当成论文首次发明。

### 2. 核心贡献

第一，论文训练并发布了一个规模完整的模型族，包含 7B、13B、33B 和 65B 四种参数规模。7B 与 13B 主要在约 1T token 上训练，33B 与 65B 在约 1.4T token 上训练。与仅比较参数量不同，论文同时报告模型规模、训练数据规模和训练 token 数，使其效率主张有可检查的实验条件。

第二，论文把训练语料限制在公开可获取的来源上，包括 CommonCrawl、C4、GitHub、Wikipedia、书籍、arXiv 和 StackExchange，并给出大致的混合比例。公开数据源不能保证每一份数据都完全开放或有统一许可，但这一选择降低了“依赖专有语料”造成的复现障碍，也方便后来者研究数据组成与模型能力的关系。

第三，论文系统采用三项当时已有但尚未在大规模开放模型中成为标准组合的结构改进：用 RMSNorm 进行预归一化、用 SwiGLU 作为前馈激活、用旋转位置编码（RoPE）注入位置信息，并移除了部分偏置项。这些组件来自不同的前期工作，LLaMA 的贡献在于验证它们可以共同稳定地训练到 65B，并在多个下游任务上取得有竞争力的结果。

第四，论文以 13B 模型为主要效率论据：它在多数基准上超过参数量约 175B 的 GPT-3，而 65B 在不少任务上与 Chinchilla-70B、PaLM-540B 等更大模型相当。这里“多数”和“不少”之所以是严格的限定，是因为不同任务、shot 设置和提示方式下的差距并不一致；论文并没有声称最小模型在所有维度上都优于所有大模型。

第五，论文还评估了偏差、毒性、错误信息与碳排放等问题，并讨论了模型可能带来的风险。这部分使报告不只是一张成绩表，也交代了基础模型在使用前需要经过什么评估，以及“性能更强”不等于“可以直接安全部署”。

### 3. 方法与结构

LLaMA 的主体是 decoder-only Transformer，训练目标是标准的自回归语言建模：给定前缀 token，预测下一个 token。设输入为 $x_{1:T}$，模型输出 logits $z_t\in\mathbb{R}^{V}$，其中 $V$ 为词表大小，损失是每个位置交叉熵的平均：

$$
L=-\frac{1}{T}\sum_{t=1}^{T}\log p(x_{t}\mid x_{<t}),
\qquad
p(\cdot\mid x_{<t})=\mathrm{softmax}(z_t).
$$

由于只使用因果自注意力，位置 $t$ 只能看到 $x_{1:t}$，训练时可以并行计算整个序列中所有位置的损失。模型是 decoder-only 的，不需要编码器端输入，也不使用 T5 式的 span corruption；这与原始 Transformer 的 encoder—decoder 结构不同。

与原始 Transformer 相比，LLaMA 最明显的三处结构修改如下。第一是 pre-normalization 配合 RMSNorm。每个子层之前先做归一化，归一化采用只按均方根缩放、不减均值的 RMSNorm：

$$
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}\odot g.
$$

其中 $d$ 是特征维，$g$ 是可学习的逐维缩放参数，$\epsilon$ 用于避免除零。RMSNorm 不计算均值，减少了统计量，同时仍控制输入尺度；放在 Attention 和前馈网络之前，则使残差支路保持恒等，有利于深层训练。

第二是 SwiGLU 前馈网络。它的形式为

$$
\mathrm{FFN}(x)=\left(\mathrm{SiLU}(xW_1)\odot xW_3\right)W_2,
\qquad
\mathrm{SiLU}(z)=z\cdot\mathrm{sigmoid}(z).
$$

其中 $W_1$ 和 $W_3$ 生成两个并行的门控分支，逐元素相乘后再经过 $W_2$ 输出。它与普通两层 ReLU 前馈网络相比多了一个矩阵，门控结构带来更强的非线性。为了让参数量与 $4d$ 隐层宽度的普通前馈网络相当，LLaMA 通常把 SwiGLU 的中间维度取为约 $\frac{2}{3}\cdot4d$ 并按硬件友好的倍数取整。这一点在比较“同样参数量下的 FFN 类型”时很重要，否则只看隐层宽度会产生误判。

第三是 RoPE。RoPE 不把位置编码作为一张绝对位置表加到输入 embedding 上，而是把每个位置的查询和键按特征维两两配对，施加与位置相关的二维旋转。旋转后的内积只依赖两个位置的相对位移，并且保持向量范数，因此不引入额外的位置参数。LLaMA 在每一层的 $Q$、$K$ 投影后应用 RoPE，使注意力的匹配关系携带位置信息；值和残差流本身不做同样的位置旋转。相比可学习绝对位置表，RoPE 对相对距离的建模更自然，也更容易与长上下文扩展方法结合。

此外，LLaMA 采用 SentencePiece 实现的字节对编码（BPE）分词器，词表大小约为 32,000。分词器把数字拆成单个数字，对无法覆盖的 UTF-8 字符使用字节回退，以提高对数字和少见字符的处理一致性。官方实现中的许多线性层不设偏置项；这类实现细节应与论文明确描述的主干区分开。输入与输出嵌入、输出投影等是否共享，也应以论文和官方实现为准；阅读时不要把后续版本的常见工程选择误当成报告的主结果。

从数据流看，token 序列先查嵌入矩阵，进入多层 decoder block。每个 block 依次为归一化后的因果自注意力、残差相加，归一化后的 SwiGLU 前馈网络、残差相加。注意力内部计算 $QK^{\top}$，除以头维度的平方根，施加因果 mask，再对 $V$ 加权求和。最后经过归一化和输出投影得到词表 logits。训练时所有位置并行计算，推理时自回归生成并缓存过去的 $K$、$V$；后者是后续推理优化课程讨论的重点。

### 4. 数据、训练与实验设置

LLaMA 的预训练语料由公开可用的数据源组成。根据论文的说明，可以大致概括为七类：经过管线的 CommonCrawl 约占 67%，C4 约占 15%，GitHub 代码约 4.5%，Wikipedia 约 4.5%，书籍约 4.5%，arXiv 约 2.5%，StackExchange 约 2%。CommonCrawl 先经过 CCNet 一类流程做去重、语言识别和质量过滤，只保留英文内容；Wikipedia 涵盖约二十种使用拉丁或西里尔字母的语言；书籍包括 Project Gutenberg 等来源；GitHub 使用公开代码数据，筛除不符合许可要求的项目与低质量文件后做文件级去重。上述比例描述的是训练语料的大致来源构成，不是“各来源的 token 数量在所有阶段都保持不变”的严格配方，也不是一份完全公开、可逐文件复现的数据清单。

训练是自监督的 next-token prediction，不需要人工标注。论文使用 AdamW，动量参数为 $\beta_1=0.9$、$\beta_2=0.95$，权重衰减为 0.1，梯度裁剪阈值为 1.0。学习率采用 cosine 调度，先进行 2000 步 warmup，再逐渐衰减；7B 和 13B 的峰值学习率约为 $3\times10^{-4}$，33B 和 65B 约为 $1.5\times10^{-4}$。训练序列长度为 2048 token，全局 batch 规模约为 4M token。模型以较低精度进行混合精度训练，配合高效因果注意力实现、梯度检查点、模型并行与序列并行等工程手段控制显存；这些工程设置是大模型训练能够在有限硬件上完成的前提，不能误读为模型结构本身的公式。

从训练阶段看，报告主要做的是单一的自监督预训练，没有把指令微调或基于人类反馈的强化学习作为主结果。模型发布的目的，是让研究者在通用基座上继续做监督微调、指令微调或评测。因此论文中的评测主要测试基座模型在少样本和零样本设定下的知识与推理能力，而不是测试它是否已经成为一个安全的对话助手。

评测覆盖多个任务族。常识推理使用 BoolQ、PIQA、SIQA、HellaSwag、WinoGrande、ARC-e、ARC-c 和 OpenBookQA；闭卷问答使用 Natural Questions、TriviaQA 和 WebQuestions；阅读理解使用 RACE 等任务；数学推理使用 GSM8K 和 MATH；代码生成使用 HumanEval 和 MBPP；综合知识与多选题使用 MMLU。多数任务采用零样本或少样本设置，具体 shot 数随任务而变，数学和代码任务还会比较不同的提示与解码方式。论文还把结果与 GPT-3 175B、Gopher 280B、Chinchilla 70B 和 PaLM 540B 等当时具有代表性的模型按同一类指标比较，并报告模型在不同参数规模下的表现。不同评测的 shot 数、提示模板和指标定义并不统一，因此跨论文读数时要核对设置，不能把每个百分数直接横向相减。

### 5. 主要结果与证据

论文最重要的经验结论是模型规模和训练 token 数的组合能够带来很强的竞争力。LLaMA-13B 在多数评测上超过了 GPT-3 175B，而它的参数量只有后者的约十分之一；LLaMA-65B 则在许多任务上与 Chinchilla-70B、PaLM-540B 处于同一水平或更有优势。由于这些比较跨越了不同的模型家族、训练数据和解码设置，论文的表述通常以“在多数任务上”或“具有竞争力”限定，而不是宣称在所有 benchmarks 上无条件获胜。

在具体任务族上，LLaMA 展现出同时覆盖知识、推理和代码的能力。MMLU 的五样本结果中，LLaMA-65B 报告约为 63.4%，明显高于较小规模模型，表明模型在训练 token 增加、参数增加后能够获得更广的知识组织能力。GSM8K、MATH 等数学任务上，结果显示模型规模与训练 token 增加会带来推理能力提升，但性能仍明显受提示和解题格式影响，不能把某个基准的通过率当作普遍推理能力。HumanEval 和 MBPP 上，代码模型能够从自然语言生成代码，但同样存在对提示、函数签名和采样方式的敏感性。常识推理和闭卷问答的结果显示，LLaMA 在参数远小于大模型的情况下仍保持强基线，这是报告支撑“高效”判断的主要证据。

论文还给出了规模趋势：从 7B 到 13B、33B、65B，评测性能总体上升；训练 token 从约 1T 增加到约 1.4T，也贡献了能力提升。这里的比较不是严格的“控制所有变量的缩放律”，因为不同参数规模的模型在数据量、训练时长和学习率上并不完全相同，但多规模的结果至少展示了训练预算和模型容量的联合作用。报告还强调了数据质量与来源的重要性：CommonCrawl 经过清洗和过滤，不同来源的比例经过选择，因此 LLaMA 的结果不能直接解释为“任何 1.4T token 的未过滤网络文本都能训练出同样能力”。

在安全相关评估中，论文考察了模型生成内容中的偏差、毒性和错误信息，并使用当时常见的数据集或评测流程进行观察。结论并不是模型没有偏差，而是模型会从数据与训练过程中学到复杂且不均衡的模式，规模变化、数据混合和提示都会影响输出。报告也给出了训练碳排放大致估算，承认大模型训练带来环境代价。这些结果与主成绩共同构成论文的证据边界：它证明了开放数据路线在能力上可行，也同时暴露了数据治理、安全评测和复现条件上的不足。

### 6. 局限与影响

第一，LLaMA 是基座模型而不是可直接使用的对话助手。其预训练目标只鼓励根据上下文生成合理续写，不保证遵循指令、拒绝有害请求或避免幻觉；发布后还需要监督微调、指令微调和安全对齐。论文中的零样本和少样本成绩不能直接代表产品化后的助手表现。

第二，论文标题中的“open”需要精确理解。LLaMA 发布了模型权重、训练细节和评测结果，但训练语料本身并没有以完全可复现的形式全部公开，使用许可也带有研究用途等限制，并不等同于“所有数据与代码都无限制开放”。开放模型权重降低了研究与部署门槛，但数据来源、许可和质量控制的透明度仍然有限。

第三，模型规模仍在 7B 到 65B 的范围，训练和推理仍需要大量加速器；长上下文、工具调用、检索和高效推理都不在主报告的重点中。上下文长度主要围绕 2048 token 设定，位置外推、KV cache 压缩和更高效注意力是后续工作才系统解决的问题。模型主要面向英文，虽然 Wikipedia 包含多语言内容，但并不等于完成了均衡的多语言训练与评估。

第四，论文中的结构组件并非由 LLaMA 首创：RMSNorm、SwiGLU 和 RoPE 均有更早的来源，LLaMA 的主要贡献是组合、规模化、公开训练配方和多任务证据。把它写成“提出了 RMSNorm、SwiGLU 或 RoPE”是不准确的。另外，多任务评测中不同论文的 shot 数、提示和数据处理并不总是可对齐，因此跨模型的百分数比较应当谨慎。

第五，安全评估是观察性的，不能替代系统性的对齐研究。模型会复现训练语料中的偏见、刻板印象和不准确信息；大模型也可能生成看似流畅但事实错误的回答。论文的偏差和毒性指标会随提示、评测集合和解码策略改变，不能据此断言某个模型在生产环境中可以免于风险。

尽管有这些限制，LLaMA 的影响非常直接。它成为开放权重语言模型族的重要起点，后续的 Llama 2、Code Llama 等延续了其结构传统；RMSNorm、SwiGLU、RoPE、AdamW 训练配置，以及约 32k 的 BPE 词表与数字拆分、字节回退策略，被大量开源模型采用或对照。它还推动研究者关注“小模型多训练 token”的效率路线，而不是只追逐参数规模。对多模态模型而言，LLaMA 系语言塔成为视觉—语言模型常用的底座，使后面的课程可以在一个共同的语言架构上讨论 tokenizer、归一化、激活与解码。

### 7. 阅读路线与思考题

阅读时先回答课程 README 中的问题，再把关键组件的公式、张量形状和数据流对应到 `impl/`；扩展论文和官方资源见课程 README。正文建议按“问题与主张、模型结构、数据与优化、评测结果、风险与边界”的顺序读，不要一开始就陷入表格中的每个小数；先建立一个可复述的 LLaMA 结构图，再回来看数字。对技术报告而言，尤其要区分：哪些结论由论文实验直接支持，哪些是作者关于开放研究生态的立场。

可以重点检查以下问题。第一，为什么 RMSNorm 可以去掉减均值这一步，却仍能稳定深层训练？第二，SwiGLU 为什么比普通 FFN 多一个矩阵，论文如何通过调整中间维度使参数量可比？第三，RoPE 为什么在 $Q$、$K$ 上施加旋转，而不是把位置向量加到隐藏状态上？第四，7B 和 13B 与 33B、65B 在训练 token 数和学习率上的差异是什么，这些差异如何影响效率比较？第五，模型在 MMLU、GSM8K 和 HumanEval 上表现出的能力分别依赖什么指标和提示设置？第六，LLaMA 的“开放”包括什么、不包括什么，为什么它仍然需要指令微调才能成为对话模型？第七，如果只看到“13B 超过 GPT-3”，应当追问哪些控制变量和评测细节？第八，RMSNorm、SwiGLU 和 RoPE 各自更早的来源是什么，LLaMA 的贡献应如何准确表述？如果能用一页纸画出从 token 到 logits 的数据流，并标出归一化、激活和位置编码的位置，就把握了这篇报告的主干。

## 扩展论文

- [BPE: Neural Machine Translation of Rare Words with Subword Units (1508.07909)](https://arxiv.org/abs/1508.07909)
- [Root Mean Square Layer Normalization (1910.07467)](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer (2002.05202)](https://arxiv.org/abs/2002.05202)
- [On Layer Normalization in the Transformer Architecture (2002.04745)](https://arxiv.org/abs/2002.04745)
- [SentencePiece: A simple and language independent subword tokenizer (1808.06226)](https://arxiv.org/abs/1808.06226)

## 官方资源

- [LLaMA 官方仓库](https://github.com/facebookresearch/llama)
- [Hugging Face Llama 文档](https://huggingface.co/docs/transformers/model_doc/llama)

## 学习仓库与补充资料

- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Karpathy: minbpe（BPE 从零实现）](https://github.com/karpathy/minbpe)
- [Hugging Face: 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)

## 读完要能回答

1. BPE、WordPiece、SentencePiece Unigram 在切词和词表构建上有什么不同？
2. LayerNorm 和 RMSNorm 的区别是什么？Pre-LN 为什么训练更深？
3. SwiGLU 相比 ReLU/GELU FFN 多参数在哪里，为什么常用？
4. 输入 embedding 和输出 lm_head 为什么要/不要共享权重？
5. temperature、top-k、top-p 分别怎样改变概率分布？
6. 特殊 token（BOS/EOS/PAD/图像 token）怎样进入 tokenizer 和 embedding？

## 机制实验（本地可跑）

在 impl/ 中从零实现 BPE 的合并过程、RMSNorm、SwiGLU FFN、一个因果 self-attention block 和 top-k/top-p 采样；用 Tiny Shakespeare 训练一个 1-2M 参数的小模型，对比 AdamW 下 LayerNorm+SwiGLU 与基础 FFN 的 loss 和参数量。

## 真实任务（作品集）

加载一个小型 Llama/Qwen 模型，打印 tokenizer 词表、special tokens、RMSNorm/SwiGLU 层结构和参数占比；用不同 temperature/top-p 各生成 20 条输出，记录重复率、长度和延迟。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：02 · Transformer](../02-transformer/README.md) · [下一站：04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE →](../04-llm-position-encoding/README.md)
