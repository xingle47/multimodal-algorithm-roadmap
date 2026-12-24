# Show-o · 原始论文详解

- 标题：Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- 作者：Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, Mike Zheng Shou
- 发表：ICLR 2025（2024）
- arXiv：<https://arxiv.org/abs/2408.12528>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

## 1. 研究背景与问题

多模态理解与视觉生成长期是两条技术路线：理解一侧以 LLaVA 等为代表，视觉编码器接大语言模型，用自回归方式生成文本；生成一侧以 Stable Diffusion 3 等扩散模型为代表，通常需要文本编码器和独立的去噪网络。把二者放进一个模型有两类既有思路：一类是“系统拼接”，用一个大语言模型做理解，再接一个预训练扩散模型做生成（如 NExT-GPT、SEED-X），但生成能力并不由同一个 Transformer 直接承担；另一类是完全自回归的统一模型（如 Chameleon），把图像也当作 token 做 next-token prediction，然而图像的因果自回归顺序会带来较长的采样步骤和空间结构的表达问题。连续扩散虽然生成质量高，却通常要和文本编码器配合，且训练与理解任务的目标差异很大。

Show-o 要回答的核心问题是：能否在一个 Transformer 中同时保留两类建模方式——文本用自回归语言建模，图像用离散扩散/掩码 token 预测——并让它们共享主干、token 空间和跨模态注意力？进一步，模型要能处理多模态理解、文生图、文本引导的图像修复与外推、以及理解与生成混合的任务，而不为 understanding 和 generation 各训练一套模型。

## 2. 核心贡献

第一，论文提出 Show-o：以预训练大语言模型为基础的统一 Transformer，文本 token 采用自回归的 next-token prediction（NTP），图像 token 采用类似 MaskGIT 的简化离散扩散建模，即 mask token prediction（MTP）；因此用同一个 Transformer 就能在理解时生成文本，在生成时迭代补齐图像 token。第二，提出 omni-attention：不像只做全因果或全双向的模型，它根据输入序列中 token 的类型自适应地安排可见性——文本 token 做因果注意力，图像 token 内部做全注意力，文本与图像之间按任务和序列顺序互相访问，从而同时支持理解、生成、修复和混合模态序列。第三，构建统一的 token 化和 prompting 方式：使用 MAGVIT-v2 的 lookup-free 量化器把 $256\times256$ 图像编码为 $16\times16$ 个离散图像 token（码本大小 $K=8192$），在 LLM 词表旁扩展 8,192 个可学习的图像 token 嵌入，并用 [MMU]、[T2I]、[SOT]、[EOT]、[SOI]、[EOI] 等特殊 token 组织输入输出；文本和图像因此可以在一个词表、一个序列中表示。第四，以 1.3B 的 Phi-1.5 为底座，在约 35M 与 2.0B 两档图像-文本数据上训练并做高质量指令微调；论文报告其在多模态理解基准上与 LLaVA-v1.5-Phi-1.5 可比，在 COCO 零样本 FID 上达到 9.24、GenEval 上达到 0.68，并展示文本引导的 inpainting、extrapolation、混合模态生成以及视频理解/生成的探索结果。

## 3. 方法与结构

模型首先把文本和图像统一成离散 token。文本沿用 Phi-1.5 的分词器；图像则训练一个 lookup-free 量化器，码本 $K=8192$，把 $256\times256$ 图像编码成 $16\times16$（即 256 个）离散 token。将图像 token 转成输入表示时，在原有语言模型嵌入层中增加 8,192 个可学习嵌入，使图像码字与文本 token 属于同一个序列空间。输入序列由特殊 token 划分：理解时，图像 token $u$ 在前、文本 token $v$ 在后，并用 [SOT]/[EOT] 等标出文本区间；生成时文本条件在前、所有图像位置初始化为 [MASK]，由 [SOI]/[EOI] 标出图像区间。论文用统一的 prompting 把多模态理解、文生图和混合模态生成组织成同一种“序列补全”形式。

训练目标由两项组成。文本用自回归语言建模：
$$
L_{\mathrm{NTP}}=-\sum_i\log p_\theta\bigl(v_i\mid v_{<i},u\bigr),
$$
其中 $v$ 是文本 token，$u$ 是完整的图像 token 序列；纯文本输入时没有图像条件项。图像则先按时间步对应的比例随机把一部分图像 token 换成 [MASK]，得到 $u^*$，只对被遮住的位置计算掩码 token 预测：
$$
L_{\mathrm{MTP}}=-\sum_{j\in M}\log p_\theta\bigl(u_j\mid u^*,v\bigr),
$$
其中 $M$ 是被遮位置集合，条件包含未被遮住的图像 token 和文本 token。总损失为 $L=L_{\mathrm{MTP}}+\alpha L_{\mathrm{NTP}}$。这与连续扩散的“加高斯噪声、预测噪声或速度”不同，是把离散 token 逐步遮蔽再重建；论文也给出它与离散扩散的联系。训练时对文本条件以一定概率替换成空文本，以便推理时使用 classifier-free guidance。

Omni-attention 是这个序列能够工作的关键：文本位置只能看到之前的文本 token，并可以看到图像 token；图像位置在图像 token 内部是双向的，并可以看到在它之前的文本 token；具体可见性随序列中模态排列和任务格式改变。因而，理解时文本回答能读取全部图像 token，生成时图像能读取所有文本条件并与其余图像 token 交互，纯文本则退化为标准因果注意力。它不是把两种模型简单拼接，而是在同一组自注意力层里用可变的可见性同时容纳两种建模方式。

推理时，理解分支自回归采样文本 token；生成分支从全 [MASK] 图像序列开始，每步并行预测所有被遮位置的图像 token，然后依据预测分布的置信度和 MaskGIT 式遮罩调度重新遮掉一部分低置信 token，重复若干步直到解码完成；最后把图像 token 交给图像 tokenizer 的解码器还原成像素。论文使用 classifier-free guidance：分别计算有条件 logits $l_c$ 和无条件 logits $l_u$，按 $l_t=(1+w)l_c-wl_u$ 组合，其中 $w$ 是引导强度。图像编辑可以在给定图像上直接选择要修改的 token 做迭代遮蔽，不必预先提供像素级 mask，这也是统一 token 表示带来的便利。

## 4. 数据、训练与实验设置

模型底座是 1.3B 参数的 Phi-1.5。训练数据分几类：约 1B 网页文本（RefinedWeb）用于保持语言能力；ImageNet-1K 约 1.28M 张图像及其类别名用于类条件生成和基础像素依赖学习；约 35M 图像-文本对（来自 CC12M、SA1B、LAION-aesthetics-12M 等，并用 ShareGPT4V 重新描述或筛选）；再扩展到约 2.0B 图像-文本对（加入 DataComp、COYO700M 等并做过滤）；最后是约 1M 内部高质量图像-文本对和 LLaVA-v1.5 格式的多模态指令数据（LLaVA-Pretrain 558K、LLaVA-v1.5-mix 665K）。GenHowTo 数据用于混合模态生成实验。

训练分为三个阶段。第一阶段联合训练语言建模、图像-文本描述和 ImageNet 类别条件图像生成，以学习新加入的图像 token 嵌入、像素依赖和图文基础对齐；第二阶段用约 35M 图像-文本对替换 ImageNet 的类别条件生成，训练约 1,000K 步，重点学习理解与文生图所需的对齐；第三阶段用约 1M 内部高质量图文对和指令数据做微调。论文报告底座使用 48 张 A100（80GB）、总 batch size 1152，AdamW 优化器、权重衰减 0.01、5,000 步预热、初始学习率 $10^{-4}$ 并余弦衰减。报告在基础版之后继续用 2.0B 数据训练 500K 步，再把分辨率提升到 $512\times512$ 训练 500K 步，最后微调。分辨率与数据规模的消融在附录中给出。

评测覆盖多模态理解与视觉生成。理解基准包括 POPE、MME、Flickr30K、VQAv2、GQA、MMMU 等；生成使用 MSCOCO 30K 的零样本 FID 和 GenEval 的组合生成指标。对比对象包括：理解侧的 LLaVA-v1.5-Phi-1.5、InstructBLIP、Qwen-VL-Chat、mPLUG-Owl2、Chameleon、NExT-GPT；生成侧的 GLIDE、DALL-E 2、LDM、SDv1.5、GigaGAN、Imagen、RAPHAEL、LlamaGen、SDXL、DALL-E 2 等。消融关注数据规模、图像分辨率、离散与连续图像表示、统一预训练的影响，以及采样步数和 classifier-free guidance 的作用。

## 5. 主要结果与证据

多模态理解方面，论文报告在全部评测指标上与同底座、只做理解的 LLaVA-v1.5-Phi-1.5 相当或可比；面对参数量更大的 InstructBLIP、Qwen-VL-Chat、mPLUG-Owl2，Show-o 在 POPE、MME、Flickr30k 和 VQAv2 上具有竞争力，并在 GQA 上更好；与 13B 的 NExT-GPT、34B 的 Chameleon 相比，它在 Flickr30k 上表现不错、在 VQAv2 上更好。这些结果用于支持“加入生成训练并不会破坏理解能力，反而能共享表示”的论点。

视觉生成方面，Show-o（1.3B、35M 训练数据）在 MSCOCO 30K 的零样本 FID 为 9.24。论文指出它优于数据量和参数量都更大的 GLIDE 和 DALL-E 2；但 GigaGAN、Imagen、RAPHAEL 的 FID 更低，因此不能把 9.24 说成当时所有生成模型的最优。GenEval 上 Show-o 的总体得分为 0.68，论文称比同规模的 LDM 高约 0.24，并超过 DALL-E 2 和 SDXL。消融中，把数据从 35M、$256\times256$ 扩大到 2.0B、$512\times512$ 后，POPE 从 73.8 升到 80.0、VQAv2 从 59.3 升到 69.4、GQA 从 48.7 升到 58.0，说明图像 token 对齐和表示需要大量图文数据和更高分辨率；而复杂的连续图像表示实验显示，同样的理解数据下，离散 MAGVIT-v2 token 在理解上明显落后于连续特征，作者把它归因于离散 token 嵌入需要更多数据完成对齐，而连续特征更容易进入语言空间。这一发现也提示统一 token 空间有收益也有代价。

采样效率是论文强调的另一个证据。附录的生成实验显示，Show-o 在 5 步时能得到与提示大致相关的图像，25 步和 50 步逐渐提高细节与保真度；论文指出在相同 16 倍下采样率、同一分辨率下，自回归图像模型通常需要约 1024 个采样步骤，因此 Show-o 约少用 20 倍步数。这一比较不是“任意步数都等价”：步数太少时内容对不上，步数增多则质量提升。此外，文本引导的 inpainting、图像外推、图文混合生成和视频帧理解/生成都以案例展示，表明统一序列格式能自然表达“图像 token 与文本 token 交错”的任务；这些多为定性展示，尚不足以作为通用视频生成能力的量化结论。

## 6. 局限与影响

第一，图像质量受离散 tokenizer 限制：$16\times16$ 的码字空间和 8,192 的码本会丢失纹理、细节和小字，生成效果受重建上限约束；虽然可以用更多 token 或更高分辨率改善，但会增加序列长度和计算成本。第二，生成仍是迭代的掩码预测，需要多步采样、遮罩调度和 classifier-free guidance；少步时内容和结构容易偏离，步数增加又提高延迟，因此“20 倍更少步数”是相对自回归模型的说法，不代表一步就能完成高质量生成。第三，文本和图像共享序列与 omni-attention，带来了统一的收益，也把注意力 mask、任务格式、位置和特殊 token 设计推到关键位置；训练时不同任务的序列布局和损失权重 $\alpha$ 会影响平衡，混合模态序列的实现和批处理也更复杂。第四，理解能力受底座和训练数据限制：1.3B 的 Phi-1.5 与 LLaVA 数据规模有限，论文的“可比”主要针对同底座专用理解模型，而不是所有更大的 MLLM；附录也显示离散图像表示在理解上与连续表示存在差距。第五，评测有边界：COCO 30K FID 对美学和图文一致性并不全面，GenEval 也只是组合生成的一个切面；部分结果使用 35M 数据而另外的对比模型使用更大数据，跨模型比较需注意训练规模、分辨率与底座。视频和混合模态的实验多为探索性展示，缺少大规模量化评估。最后，网页图文数据带来版权、偏差和生成滥用风险，论文没有展开社会影响分析。

影响方面，Show-o 是较早把“自回归文本 + 离散掩码图像生成”放进单个 Transformer 的工作之一，omni-attention、统一 prompting、图像 token 的离散扩散目标以及多阶段训练配方都影响了后续统一多模态模型。与完全自回归的 Chameleon 相比，它把图像从 next-token 顺序预测中解放出来；与使用独立扩散模型的拼接系统（NExT-GPT、SEED-X）相比，它把所有参数和 token 放进同一模型；与解耦视觉编码的 Janus 路线相比，它更强调共享视觉 token 空间与统一注意力，而不是为理解和生成使用不同视觉编码器。其失败案例和表示消融也提示后来者：统一模型的主要难点不仅在目标函数，更在 token 表示、对齐数据、采样调度和跨任务平衡。

## 7. 阅读路线与思考题

阅读时先看第 3.1 节的 tokenizer 与统一词表，再读第 3.2 节的 omni-attention 和训练目标，确保能用 $L_{\mathrm{NTP}}$、$L_{\mathrm{MTP}}$ 和可见性关系解释一次理解、一次文生图和一次图文混合序列；然后读附录 A（mask token prediction 与离散扩散的联系）、附录 C（三阶段训练）和附录 D（生成时的 mask 调度、重遮罩和 classifier-free guidance）。之后对照课程中的 LLaVA 与 Chameleon：前者只做理解，后者把图像也当连续自回归 token；再读 Janus 等解耦编码路线，比较三种统一模型的得失。课程 README 的“扩展论文”和“官方资源”中列出的 Show-o 官方代码及 Show-o2 等后续工作，可用于核对词表、mask 调度和训练脚本。

思考题：为什么文本适合因果注意力，而图像 token 适合双向的全注意力？请画出 omni-attention 在理解、文生图和混合模态三种序列下的可见性；说明 NTP 与 MTP 分别在哪些位置计算损失、为什么 not-a-mask 的位置不计算 MTP；训练时图像被随机遮盖的比例如何影响任务难度？生成时如何从全 [MASK] 迭代到图像 token，重遮罩规则与步数如何影响质量？在 classifier-free guidance 中令 $w$ 变大，会发生什么，为什么无条件分支需要空文本训练？为什么连续图像表示在理解上可能更容易，而默认仍选择离散表示？最后，结合数据规模、分辨率和图像表示消融，判断“统一 Transformer 比专用模型更强”这一说法在哪些条件下成立、哪些条件下证据不足。课程 `impl/` 的固定棋盘 mask 双头实验只验证了两条损失能回传到共享参数，没有完整的离散扩散采样和 classifier-free guidance，不能把其中的 toy 指标当作 Show-o 的生成结果。
