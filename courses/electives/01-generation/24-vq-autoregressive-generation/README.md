# 24 · VQ-VAE、离散 token 与自回归视觉生成

> G · 生成模型（选修）　｜　选修　｜　主论文：**Neural Discrete Representation Learning**

> **提示**：理解 VQ-VAE 比复现 DALL-E 重要：先确保 quantizer 的梯度和 codebook 统计量正确。

## 先修

23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、07 · ViT

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

VQ-VAE/VQGAN 把图像压缩成离散视觉 token，是 DALL-E、MaskGIT、Janus 等“像语言一样生成图像”的基础。你需要理解 codebook、straight-through、commitment loss、codebook collapse，以及 tokenizer 与自回归模型的分工。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

VQ-VAE/VQGAN 把图像压缩成一串离散的视觉 token，是 DALL-E、MaskGIT、Janus 等“像语言一样生成图像”的基础。这样做有三个好处：离散 token 可以直接用语言模型式的自回归、掩码预测或离散扩散建模；token 序列的长度比像素少得多；图像和文本可以共享“token”这种接口。但要真正用起来，必须理解 codebook（码本）、straight-through estimator（STE，直通估计）、commitment loss、codebook collapse（码本塌缩）和 dead code（死码），以及“tokenizer 与生成器分工”的两阶段流程。本课从零实现一个小型 VQ 自编码器：编码器把 $16\times16$ 图像压成 $4\times4$ 的特征图，向量量化器把每个位置映射到 64 个码向量之一，解码器重建图像；再在离散 code 序列上训练一个小型自回归 Transformer，并与 bigram 基线比较。学完要能回答：encoder、codebook、decoder 各自输出什么；STE 怎样反传离散量化；commitment loss 防什么、与 codebook loss 如何配比；codebook collapse 是什么，EMA、dead code 重置和正则如何缓解；离散视觉 token 如何变成自回归/掩码生成问题；VQGAN 的感知损失和对抗损失为何改善视觉细节。

## 2. 前置知识

需要理解自编码器（encoder 压缩、decoder 重建）和均方误差；知道卷积、反卷积/转置卷积、通道维与空间维的变化；理解向量的最近邻与欧氏距离。量化部分需要知道“查表”：codebook 是一个 $K\times D$ 的可学习矩阵，每个输入向量选择最近的一行。要理解 stop-gradient（`detach`）和梯度如何通过离散选择传播——这是本课的核心难点。自回归部分需要 Transformer 的因果 mask、token embedding、交叉熵以及 bigram 计数。最好先学过 23 课的扩散基础（用于对比生成方法）和 07 课的 ViT；本课不要求 DALL-E 规模，但会读 tokenizer 的输出 shape 与压缩率。

## 3. 核心概念与公式

编码器把图像 $x$ 映射为连续特征图 $z_e=E(x)\in\mathbb{R}^{h\times w\times D}$（本课 $4\times4\times64$）。codebook 是 $K$ 个 $D$ 维向量 $\{c_k\}_{k=1}^{K}$（本课 $K=64$、$D=64$）。向量量化对每个空间位置 $(i,j)$ 找最近码：

$$
k^*_{ij}=\arg\min_k\|z_e(i,j)-c_k\|^2,\qquad z_q(i,j)=c_{k^*_{ij}}
$$

解码器用 $z_q$ 重建 $\hat{x}=D(z_q)$。训练目标可写成三项：

$$
L=\|x-D(z_q)\|^2+\|\mathrm{sg}[z_e]-c\|^2+\beta\|z_e-\mathrm{sg}[c]\|^2
$$

其中 $\mathrm{sg}[\cdot]$ 表示 stop-gradient（前向取值、反向不传梯度）。第一项是重建损失；第二项是 codebook loss，让被选中的码向量靠近编码器输出（把 $c$ 往 $z_e$ 拉）；第三项是 commitment loss，让编码器输出靠近它选中的码（把 $z_e$ 往 $c$ 拉），权重 $\beta$ 通常取 0.25 左右，本课默认 0.25。`impl/core.py` 里 `codebook_loss = MSE(quantized, x.detach())` 对应“码本向编码器靠近”，`commitment_loss = MSE(quantized.detach(), x)` 对应“编码器向码本靠近”；在梯度模式下 vq_loss 是两者之和，在 EMA 模式下只保留 $\beta\cdot\mathrm{commitment}$（码本由统计量更新，不需要 codebook loss）。

离散选择不可导：$\arg\min$ 的梯度为 $0$。STE 的做法是前向用离散的 $z_q$，反向把梯度直接传给 $z_e$：

$$
z_q'=z_e+(z_q-z_e).\mathrm{detach}()
$$

前向时 $z_q'=z_q$，反向时对 $z_e$ 的导数为 $1$，相当于“假装量化是恒等映射”。这给出了梯度，但无法修正“选错码”的组合误差，这是 VQ 训练偏差的来源之一，也是 commitment loss 存在的原因之一。

EMA 码本更新：维护每个码的衰减计数 $N_k$ 和向量和 $m_k$，每步用指数移动平均：

$$
\begin{aligned}
N_k &\leftarrow \gamma N_k + (1-\gamma) n_k,\\
m_k &\leftarrow \gamma m_k + (1-\gamma)\sum_{i:\,k^*_i=k} z_e(i),\qquad \gamma=0.99,\\
c_k &= m_k/(N_k+\varepsilon).
\end{aligned}
$$

这样码本朝着“分配给它的编码向量的滑动平均”移动，通常比直接梯度更新更稳定，也减少 codebook loss 与重建之间的竞争。死码是长期没有样本命中的码；本课允许在训练若干步后把计数低于均值 0.1 倍的码替换为当前 batch 的随机编码向量（`reset_dead`），以缓解 codebook collapse。衡量码本健康度的指标：使用率（至少命中一次的码占比）、$\mathrm{perplexity}=\exp(-\sum_k p_k\log p_k)$（$p_k$ 为码 $k$ 的命中频率），以及死码比例。

自回归生成：把每张图的 $4\times4$ code 网格展平成 16 个 token，模型学习 $p(c_1,\dots,c_{16})=\prod_{t=1}^{16}p(c_t\mid c_{<t})$，训练用下一 token 交叉熵。这样“生成图像”就变成了“生成 16 个离散 token”，再交给解码器还原。bigram 基线只用相邻转移计数（加 1 拉普拉斯平滑）预测下一个 code，用来对比 Transformer 上下文建模的价值。VQGAN 在本课之外还加入感知损失（如 LPIPS）和对抗损失（patch GAN 判别器），它们关注纹理与局部真实感，因此比纯 MSE 更锐利；本课只用 MSE，所以重建偏模糊，不能据此评价 VQGAN 的视觉质量。

## 4. 模型结构 / 算法流程与数据流

`load_cifar_tiny` 读取 2048 张 $32\times32$ 图并归一化到 $[-1,1]$；`run.py` 用 `avg_pool2d` 降到 $16\times16$，取前 1800 张训练、余下 248 张验证。`VQAutoEncoder` 的编码器是三层卷积：`Conv2d(3,32,4,s=2,p=1)` 把 $16\to8$，`Conv2d(32,64,4,s=2,p=1)` 把 $8\to4$，再 `Conv2d(64,64,1)`，得到 $z=(B,64,4,4)$；`VectorQuantizer` 用 `torch.cdist` 算 $(N,64)$ 距离、`argmin` 得索引、查表得到 $z_q$；解码器用两个转置卷积把 $4\to8\to16$，再 `Conv2d(32,3,3,p=1)` 输出重建。`forward` 返回 recon、indices、vq_loss 和 z；`encode_codes` 只取 indices 并展平成 $(N,16)$。向量量化器有三种配置：梯度模式、EMA 模式、EMA+死码重置；`_ema_update` 更新计数与和，`reset_dead_codes` 在训练 20 步后周期性替换死码。`CodeLM` 是 token embedding + 位置嵌入 + 2 层因果 Transformer（dim=64、4 头），输入 $(B,T)$ codes 输出 $(B,T,64)$ logits；`bigram_baseline` 用训练集转移计数加平滑预测下一个 code。

## 5. 训练目标与推理流程

VQ 部分训练 200 步、batch=64、Adam lr=1e-3，损失是重建 MSE 加 `vq_loss`；每 20 步打印一次重建 loss 的滑动平均。结果（results.md）显示：梯度模式 recon_mse=0.12474、worst_mse=0.31440、使用 43/64 个码、perplexity=23.65；EMA 模式 recon_mse=0.10087、使用 62/64 个码、perplexity=51.70；EMA+reset 模式 recon_mse=0.09789、使用 63/64 个码、perplexity=52.30，累计重置 14 个死码。可见 EMA 让码本利用更充分，死码重置进一步提升重建与使用率；但 200 步、64 码、$16\times16$ 图像只是 toy 设置，不能当真实压缩率结论。形状检查：$z=(8,64,4,4)$、$\mathrm{dist}=(128,64)$、$\mathrm{index}=(128,)$、$\mathrm{recon}=(8,3,16,16)$，VQ 模型 137,827 参数，码本 $64\times64$。第二阶段 `CodeLM` 训练 400 步、batch=64、lr=1e-3，用前 15 个 code 预测后 15 个；训练 loss 1.4893、验证 loss 1.9665、perplexity 7.15、准确率 0.444、参数 76,352；bigram 基线验证 loss 3.3857、perplexity 29.54、准确率 0.159。推理流程是：训练好 tokenizer 后，把图像编码成 code 序列，交给 Tokenizer 的重建路径（encode→quantize→decode）或交给自回归模型采样 code 再用 decoder 还原；采样时可逐个预测下一个 code，也可以做掩码预测（如 MaskGIT）或离散扩散。两阶段必须分开评估：tokenizer 看重建质量/压缩率/码本使用率，生成器看生成 code 的似然与最终图像质量。

## 6. 关键设计取舍与常见误区

第一，codebook 大小是压缩率-细节折中：$K$ 太少会丢失信息、重建模糊；$K$ 太大则每个码被训练的资料少，容易出现死码、perplexity 虚高。第二，STE 只是“让梯度能过”，它不能保证量化选择最优；需要 commitment loss 防止编码器输出无限增长或离开码本。第三，EMA 通常比梯度码本更稳定，但会引入可调的 decay 和计数偏差；死码重置能救活未使用的码，但重置太频繁会破坏已经学好的码、让训练不稳定，所以要有 warmup 和阈值。第四，codebook collapse 的表现是使用率低、perplexity 远小于 K、重建误差高；仅看重建 MSE 可能发现不了，必须同时看 usage/perplexity/dead 统计和 per-sample worst MSE。第五，本课的 tokenizer 只用 MSE，没有感知损失和判别器，所以重建会偏模糊；VQGAN 的改进来自感知/对抗损失，而不是 VQ 本身多了什么神奇结构。第六，离散 token 与连续 latent 不同：$\arg\min$ 让训练不可导，这是 vq-vae 原始的工程难点；后续 VQGAN、直通变体、EMA 等都是在解决稳定性与码本利用率。第七，tokenizer 与生成器分工要清楚：tokenizer 的码本大小、空间下采样率、token 数直接决定生成器的序列长度和难度；更换 tokenizer 时生成器要重新训练或适配。第八，不要把本课的 $16\times16$、64 码、200 步结果当作 DALL-E/Janus 的复现，也不要把 toy 指标写进简历。

## 7. 与本课机制实验的对应

`impl/core.py` 中，`nearest_code` 实现距离与最近邻；`codebook_stats` 计算使用率、perplexity、num_used；`VectorQuantizer` 实现最近邻查表、STE、commitment/codebook loss、EMA 更新与死码重置；`VQAutoEncoder` 实现编码-量化-解码；`encode_codes` 把图像转成 (N,16) code 序列；`CodeLM` 是 token embedding + 因果 Transformer；`bigram_baseline` 是统计基线。`impl/run.py` 依次训练 grad、ema、ema+reset 三种 VQ 配置并比较重建与码本指标，然后用最佳配置编码全部图像，训练 `CodeLM` 并与 bigram 比较，输出 shape 与参数量。`impl/results.md` 的数值正是上述引用的来源：grad 有 21 个死码、EMA 降到 2 个、EMA+reset 只剩 1 个且 recon_mse 最低 0.09789；自回归 Transformer 验证 loss 1.9665、准确率 0.444，显著优于 bigram 的 3.3857/0.159，说明上下文建模比二阶统计更强。最值得保存的失败样例是梯度模式的 worst_mse=0.31440 和 21 个死码；另一个是 EMA 模式下如果重置过猛可能破坏码本，因此本课设置了 warmup 和 0.1 倍均值阈值。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题，并手写推导：为何 STE 的反向是恒等映射、commitment loss 里为什么要有 `detach`、EMA 的码本更新如何归一化。然后读 VQ-VAE（arXiv:1711.00937）理解离散隐变量、STE、commitment loss 和码本学习；读 VQGAN（arXiv:2012.09841）理解感知损失与对抗损失如何改善视觉细节；读 DALL-E（arXiv:2102.12092）、MaskGIT（arXiv:2202.04200）和 iGPT（arXiv:2006.11278）理解离散 token 如何用于自回归、掩码和生成。建议自测时能解释：encoder/codebook/decoder 的输出与 shape；codebook collapse 的症状与缓解；为什么只用重建 MSE 会低估码本问题；tokenizer 与生成器如何分工；VQGAN 的感知/对抗损失解决什么；自回归 code 模型与 bigram 的差异。可以动手做两个消融：把 K 从 64 改成 16/256 观察 usage 与重建；把 commitment 权重 $\beta$ 从 0.25 改成 0/1 观察码本与重建，从而理解 VQ 训练里“码本活动”与“编码器约束”的平衡。最后尝试加载一个真实 VQGAN/Janus tokenizer，检查压缩率、词表大小与单图 token 数，并比较 token 重建的细节损失；若显存允许，跑一个小文生图并记录 token 数、显存与延迟。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Neural Discrete Representation Learning
- 作者：Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu
- 发表：NeurIPS 2017（2017）
- arXiv：<https://arxiv.org/abs/1711.00937>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only vq-autoregressive-generation --papers`）

### 1. 研究背景与问题

2017 年前后，潜变量生成模型（VAE）主要使用连续隐变量。这类模型常见两个问题：一是“后验崩塌”（posterior collapse）——解码器太强时，模型会忽略潜变量 $z$、直接从数据分布建模，潜变量学不到有用信息；二是隐空间是连续的，难以直接套用语料丰富、训练成熟的自回归模型（例如按离散 token 逐个预测的模型）做先验。

另一方面，语音中的音素、图像中的物体类别、文本中的词，都是离散的；很多真实数据本身由“少数离散类别/模式”组成。这就引出一个问题：能否让编码器、解码器和先验都直接工作在离散隐变量上？难点在于“取最近邻码字”是一个离散选择和不可导的 $\arg\min$，梯度无法穿过它；此外还必须在没有监督的情况下学到可用的码本，而不是让所有输入都塌到少数几个码字。

### 2. 核心贡献

第一，提出向量量化变分自编码器（VQ-VAE）：编码器输出连续特征，经向量量化器映射到码本中的离散码向量，再由解码器重建数据。第二，提出用直通估计器（straight-through estimator, STE）把梯度从解码器传回编码器，并用两个损失项分别约束码字和编码器输出（codebook loss 与 commitment loss），形成端到端可训练的离散隐变量目标。第三，指出离散隐变量天然抑制后验崩塌：解码器无法通过忽略连续隐变量来“作弊”，码本必须被使用。第四，在离散码序列上训练自回归先验（如 PixelCNN），实现“编码—量化—自回归先验—解码”的生成流程。第五，在图像（CIFAR-10、ImageNet $128\times128$）与语音等数据上展示离散表示能重建出清晰数据、生成样本具有竞争力，并观察到无监督学到的码与类别/音素等结构对齐。这篇论文直接启发了 VQ-GAN、DALL-E 式离散 token 生成等后续路线。

### 3. 方法与结构

编码器 $E$ 把输入 $x$ 映射为连续特征图 $z_e(x)\in\mathbb{R}^{h\times w\times D}$，码本是一个可学习矩阵 $\{e_1,\dots,e_K\}\subset\mathbb{R}^{D}$。向量量化对每个空间位置 $i$ 做最近邻查找：

$$
k_i^*=\arg\min_{k\in\{1,\dots,K\}}\left\|z_e(x)_i-e_k\right\|_2^2,\qquad z_q(x)_i=e_{k_i^*}
$$

解码器 $D$ 用整张量化后的特征图 $z_q(x)$ 重建 $\hat{x}$。训练目标（论文 Eq. (3)）为

$$
\mathcal{L}=\left\|x-D(z_q(x))\right\|_2^2+\left\|\mathrm{sg}\left[z_e(x)\right]-e\right\|_2^2+\beta\left\|z_e(x)-\mathrm{sg}\left[e\right]\right\|_2^2
$$

其中 $\mathrm{sg}[\cdot]$ 表示 stop-gradient，前向取值、反向不提供梯度；$\beta$ 是 commitment loss 的权重（论文取 $\beta=0.25$）。第一项是重建损失；第二项（codebook loss）让被选中的码字 $e$ 靠近编码器输出 $z_e(x)$，即码本跟着表示移动；第三项（commitment loss）让编码器输出靠近它选中的码字，防止 $z_e$ 在码字之间来回漂移。两项的 stop-gradient 方向不同，这是它们能分别“拉码字”和“拉编码器”的关键。

离散选择不可微，论文用直通估计器解决：前向时量化器输出离散的 $z_q(x)$，反向时假装量化是恒等映射，让梯度从解码器直接回流到编码器：

$$
z_q'(x)=z_e(x)+\mathrm{detach}\left(z_q(x)-z_e(x)\right)
$$

前向 $z_q'=z_q$，反向 $\partial z_q'/\partial z_e=1$。这一步只提供梯度，不能保证“选对码字”，所以还需要上面的两个损失项来约束码本与编码器。

生成时，先把训练数据全部编码成离散码序列 $k_1,\dots,k_N$，再学习一个先验 $p(k_1,\dots,k_N)=\prod_i p(k_i\mid k_{<i})$。论文用自回归卷积网络（PixelCNN 风格）作为先验，采样出码序列后送给解码器还原数据。整个流程分为“学习 tokenizer”（编码器 + 码本 + 解码器）与“学习生成器”（离散码上的先验）两个阶段：tokenizer 决定离散表示的质量与压缩率，生成器决定离散分布建模得好不好。

### 4. 数据、训练与实验设置

图像实验包括 CIFAR-10（$32\times32$）与 ImageNet $128\times128$ 的无条件生成：ImageNet 上编码器把图像压缩为较小的空间潜图（例如 $32\times32$ 的离散码网格），码本大小 $K$ 为数百量级（如 512），先验用 PixelCNN 类自回归模型训练；CIFAR-10 也用于重建与生成对照。语音实验使用公开语音语料，把音频波形或频谱编码为离散码序列，用自回归先验生成，并展示无监督码与音素等结构的对应。论文的对照包括连续 VAE、其他生成模型，以及不同码本大小和是否使用先验的影响。

训练使用重建均方误差加上面两个分量的损失，$\beta$ 固定为 $0.25$，用常规梯度优化（Adam 类）；码本通过 codebook loss 的梯度更新（后续 VQ-VAE-2 等改为指数移动平均更新，并加入层级与更大码本）。先验训练与 tokenizer 训练分开。评测上，图像用重建样本与生成样本的视觉质量和 FID 类分布指标对比，语音用似然与生成样本的质量评估；论文也分析了离散码的使用率与表示结构。由于离散隐变量，论文指出不会出现连续 VAE 那种把潜变量权重压到零的后验崩塌。

### 5. 主要结果与证据

第一，离散瓶颈足以重建图像：即使把每个空间位置的向量压成约数百个码字之一，解码器仍能重建出可辨认的图像，说明离散表示可以保留主要视觉信息；码本过小时重建变模糊，码本增大时重建变好但更难学习。第二，离散隐变量改善后验崩塌：与连续 VAE 相比，VQ-VAE 的潜变量被真正使用，编码器与码本之间形成稳定的分配，这是论文强调的结构性优势。第三，自回归先验可用：在离散码序列上训练 PixelCNN 类模型可以采样出合理的图像，并在与当时生成模型的对照中取得有竞争力的样本质量；论文报告的 ImageNet $128\times128$ 无条件生成样本和 CIFAR-10 结果支持“先离散化、再自回归建模”的可行性。第四，表示具有语义：在语音等数据上，无监督学到的离散码与音素/类别结构对齐，说明向量量化能学到有意义的离散类别，而不只是压缩噪声。第五，STE 与 commitment loss 的组合是训练可行的关键；去掉 commitment loss 编码器会漂移，码本可能无法稳定更新。论文也报告了码本利用率与重建/生成质量之间的权衡。

这些证据说明：离散隐变量不是障碍，反而是一种可用的表示形式；只要把不可导的量化用 STE 与两个辅助损失处理好，就能把生成问题转化为“学 tokenizer + 学离散先验”的两阶段问题。

### 6. 局限与影响

局限方面：其一，离散量化会带来信息损失，只用重建均方误差训练时图像容易偏模糊；其二，码本容易出现“死码/码本崩塌”——只有少数码被使用，或者码字与编码器表示互相追逐、利用率低，原始 VQ-VAE 用梯度更新码本时对初始化、学习率与 $\beta$ 比较敏感；其三，码本大小、潜图分辨率与压缩率之间存在取舍，论文的实验规模与图像分辨率有限；其四，先验模型（PixelCNN）采样慢、表达能力有限，离散序列长度也影响生成质量；其五，两阶段流程把 tokenizer 固定后，生成质量受到 tokenizer 重建误差的限制。论文也承认离散隐变量模型的似然/样本质量与当时最强连续模型相比仍有差距。

影响方面：VQ-VAE 是“离散视觉 token”路线的起点。VQGAN 在 VQ-VAE 基础上加入感知损失与对抗损失显著改善纹理细节；VQ-VAE-2 用 EMA、码本重置与层级结构改善码本利用；DALL-E、MaskGIT、iGPT 等把图像变成离散 token 后用自回归、掩码或 Transformer 建模，形成“tokenizer + 生成器”的两阶段范式；Janus 等统一多模态模型也复用离散视觉 token 的思路。它也把“码本塌缩、死码、EM A 更新、commitment loss”变成后续研究的标准术语。

### 7. 阅读路线与思考题

建议阅读顺序：先读第 2 节对离散隐变量、后验崩塌和向量量化的动机，再读第 3 节的损失公式、STE 与 commitment loss 的梯度分析，然后读第 4 节先验（PixelCNN）与生成流程，随后看第 5 节的图像/语音实验，最后思考码本利用率与两阶段设计。

思考题：为什么 STE 能提供梯度，它又为什么不能修正“选错码”的问题？commitment loss 与 codebook loss 的 stop-gradient 方向分别是什么、各自防什么？后验崩塌在后向传播里是如何形成的，为什么离散隐变量能缓解它？码本塌缩和死码如何检测（使用率、perplexity、逐样本重建误差），EMA 与码本重置为何能缓解？先验为什么可以选自回归，序列长度与压缩率如何权衡？VQGAN 加入感知损失与对抗损失解决什么问题？tokenizer 与生成器为什么必须分开评估？

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`。扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。

## 扩展论文

- [Taming Transformers for High-Resolution Image Synthesis (2012.09841)](https://arxiv.org/abs/2012.09841)
- [Zero-Shot Text-to-Image Generation (DALL-E) (2102.12092)](https://arxiv.org/abs/2102.12092)
- [MaskGIT: Masked Generative Image Transformer (2202.04200)](https://arxiv.org/abs/2202.04200)
- [Generative Pretraining from Pixels (2006.11278)](https://arxiv.org/abs/2006.11278)

## 官方资源

- [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch)
- [Taming Transformers（VQGAN）](https://github.com/CompVis/taming-transformers)
- [Hugging Face VQ-VAE 文档](https://huggingface.co/docs/diffusers/api/models/vq)

## 学习仓库与补充资料

- [DALL-E 官方仓库](https://github.com/openai/DALL-E)
- [MaskGIT](https://github.com/google-research/maskgit)
- [Image GPT / iGPT](https://github.com/openai/image-gpt)

## 读完要能回答

1. VQ-VAE 的 encoder、codebook、decoder 各自输出什么？
2. straight-through estimator 怎样反传离散量化？
3. commitment loss 防止什么？codebook loss 和监督重建 loss 如何配比？
4. codebook collapse 是什么？EMA codebook、dead code 重置和正则如何缓解？
5. 离散视觉 token 如何变成自回归/掩码生成问题？
6. VQGAN 的感知损失和对抗损失为什么改善重建的视觉细节？

## 机制实验（本地可跑）

从零实现一个向量量化器（距离计算、最近邻、STE、commitment loss、EMA 更新），接到小卷积 autoencoder 上训练 CIFAR-10 子集；报告重建 MSE、codebook 使用率、perplexity 和坏样本。再在离散 code 序列上训练一个小型自回归或掩码预测器，展示“先 tokenizer 再生成器”的两阶段流程。

## 真实任务（作品集）

加载一个 VQGAN/Janus 的 tokenizer，检查压缩率、词表大小和单图 token 数；对同一张图片做 token 重建并比较压缩率-细节损失。若显存允许，跑一个小模型文生图，记录 token 数、显存和生成延迟。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance](../23-diffusion-models/README.md) · [下一站：25 · Flow Matching、Rectified Flow 与 DiT →](../25-flow-matching-dit/README.md)
