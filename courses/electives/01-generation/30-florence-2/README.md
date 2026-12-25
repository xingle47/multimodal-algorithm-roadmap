# 30 · Florence-2

> G · 生成模型（选修）　｜　选修　｜　主论文：**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**

> **提示**：Microsoft 没有单独维护的 Florence-2 PyTorch 训练仓库；官方权重和 PyTorch 推理实现由 Hugging Face Transformers 提供。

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
- [原始论文详解](paper/README.md)

## 为什么读它

Florence-2 用统一 seq2seq 模型和任务 prompt 处理 caption、检测、分割、OCR 等多任务，是“一个模型多种视觉任务”的代表。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Florence-2 的目标是用一个统一的视觉-语言 seq2seq 模型处理多种视觉任务：图像描述、目标检测、指代表达分割、OCR 等。传统做法是为每个任务设计专用头（分类头、检测头、分割头），维护多套输出格式与损失。Florence-2 把“任务”本身编码成输入文本中的任务 prompt，把不同任务的输出都转成统一的 token 序列，再由同一个 decoder 自回归生成；模型只学一套词表和序列建模。本课重点：prompt 如何切换任务，检测框/分割/OCR 如何用文本 token 表示，统一输出格式相对多头的好处，任务 token 的形式，以及限制。机制实验在 CIFAR-10 上用 `<CLS>` 和 `<DESC>` 两个任务 token，验证同一个 image encoder 和 decoder 能根据 token 生成不同长度和结构的序列。

## 2. 前置知识

需要 seq2seq/encoder-decoder 框架：图像 encoder 输出 memory，decoder 通过 cross-attention 读 memory，并用 causal self-attention 逐步生成 token；需要 teacher forcing、交叉熵、teacher forcing 时 decoder 输入右移、因果 mask 的含义；需要 embedding、位置编码和 Transformer 基本结构。也要知道视觉 patch embedding，以及 token 化：文本 token 和特殊 token 在词表中都是整数 id。

## 3. 核心概念与公式

设图像编码器输出 memory $M\in\mathbb{R}^{B\times N\times D}$，$N$ 是视觉 token 数。decoder 输入 token 序列 $Y_{\mathrm{in}}\in\mathbb{Z}^{B\times L}$，embedding 后加位置编码得到 $H_0\in\mathbb{R}^{B\times L\times D}$。每层 decoder 先做 causal self-attention（位置 $i$ 只能看 $0,\dots,i$），再做 cross-attention（query 来自 decoder，key/value 来自 $M$），最后 FFN。输出 logits $Z\in\mathbb{R}^{B\times L\times V}$，$V$ 是词表大小；对目标序列 $Y\in\mathbb{Z}^{B\times L}$ 计算

$$
L=-\sum_{b,l}\log\mathrm{softmax}(Z_{b,l})[Y_{b,l}]
$$

Florence-2 的任务 prompt 是词表中的特殊/任务 token，放在 decoder 输入开头；输出序列按任务使用不同格式：caption 是文本 token；检测用描述和位置坐标 token 的交替序列（坐标由量化后的若干 token 表示）；分割用多边形/区域 token 序列；OCR 用文本 token。重点不在于坐标的具体编码细节，而在于“所有输出都进入同一词表、由同一 decoder 自回归生成”。因此任务切换只需改输入前缀，不需要切换网络分支；解码时从任务 token 开始，每一步取 $\arg\max$ 或采样下一个 token，直到 EOS 或最大长度。

本课的最小化版本把词表缩到 16：0=PAD、1=EOS、2=CLS_TASK、3=DESC_TASK、4..13 是 10 个类别词、14=animal、15=vehicle。`<CLS>` 训练时 decoder 输入 `[CLS, class]`、目标 `[class, EOS]`；`<DESC>` 输入 `[DESC, group, class]`、目标 `[group, class, EOS]`。也就是说同一个 decoder 在不同 prompt 下产生不同长度序列：`<CLS>` 输出 1 个 class token 再 EOS，`<DESC>` 先输出 group 再 class 再 EOS。注意这里的“描述”是结构化的词级 token，不是自然语言句子；它是论文统一 token 框架的教学简化。论文中的任务 prompt 由任务名或特殊 token 组成，不同任务使用不同模板；模板与输出词表是模型约定的一部分，改变它们会影响同一模型的表现。理解这一点，才能解释为什么统一 seq2seq 模型在推理时必须严格匹配训练时的 prompt 格式。

## 4. 模型结构 / 算法流程与数据流

`PatchEncoder` 用 $4\times4$ 卷积（stride=4）把 $(B,3,32,32)$ 变成 $(B,64,64)$，即 64 个视觉 token；`MiniFlorence2` 的 `token_embedding`（词表 16，$D=64$）和 `pos_embedding`（max_len=8）给 decoder 输入编码；`nn.TransformerDecoder` 两层，`norm_first=True`，使用 causal mask，把视觉 token 作为 memory 做 cross-attention；最后 Linear 输出 $(B,L,16)$。数据流是：图像→memory；任务 token 序列→decoder→logits→交叉熵；生成时只给 task token，逐步 $\arg\max$，拼回前缀。论文的完整 Florence-2 使用更大的视觉 backbone、更丰富的任务 prompt 和完整词表；本课是同一思想的最小验证。

## 5. 训练目标与推理流程

训练是序列交叉熵，teacher forcing 下 decoder 输入是“任务 token + 已经见到的目标 token”，目标右移一位；`make_task_batch` 交替构造两个任务。batch=64、8 个 epoch、AdamW lr=2e-3。推理时 `generate` 从 `[task_token]` 开始，每步前向得到 logits，只取最后一个位置 argmax，拼到序列末尾，固定 `max_new_tokens`。评估的四个指标：`class_acc` 第一个生成 token 是否为类别 token，`class_seq` 是否生成 `[class, EOS]`，`desc_pair` 是否生成 `[correct_group, correct_class]`，`desc_seq` 是否完整生成 `[group, class, EOS]`。这些指标检查任务切换和序列结构，不等价于在真实检测/分割任务上的精度。

## 6. 关键设计取舍与常见误区

第一，统一词表使不同任务共享视觉表示和解码能力，代价是输出序列会变长：检测框坐标和分割多边形需要很多 token，解码更慢，且坐标量化会带来精度损失。第二，任务 prompt 不是“外部开关”：它只是输入前缀，所以 prompt 的写法、token 顺序和训练分布会影响结果；训练时没见过某种 prompt 格式，推理就可能不稳。第三，多头 vs 统一序列：多头让每个任务有专用损失和解码方式，结构简单、输出紧凑；统一序列让数据和任务共享参数、更容易扩展到新任务，但需要精心设计 token 格式和词表。第四，因果 mask 是必需的：否则训练时 decoder 能看到未来目标 token，标签泄漏，训练损失很低但推理生成崩坏。第五，cross-attention 和 self-attention 分工不同：cross-attention 让每个输出位置读取图像记忆，self-attention 保证已生成文本的一致性。第六，Florence-2 的限制：依赖大规模视觉-语言预训练；坐标是离散量化表示，精度受词表和序列长度限制；长输出任务（分割/检测）解码成本高；通用 caption 与结构化定位之间可能存在任务冲突。第七，本课只验证了 `<CLS>`/`<DESC>` 和词级结构化描述，没有检测框、分割 mask、OCR 字符和自然语言 caption，不能把 toy 准确率当作 Florence-2 真实能力。

## 7. 与本课机制实验的对应

`PatchEncoder`、`MiniFlorence2.encode_image/decode/forward/generate` 对应上述结构；`make_task_batch` 在 `run.py` 里构造两个任务的输入目标。结果：`params=106,448`、`vocab=16`、`task_tokens=(CLS=2,DESC=3)`；8 个 epoch 后 `class_acc=0.3203`、`class_seq=0.3203`、`desc_pair=0.3340`、`desc_seq=0.3340`，说明同一个 decoder 能在不同任务 token 下生成不同结构，但 10 类分类在 2048 张 CIFAR 子集和小模型上仍较难；desc 的首个 group 只有 2 类，相对容易，class token 是 10 类难点。与论文差异见 `impl/README.md`：本课用小型 PatchEncoder、词级输出 token 和 16 词表，没有真实检测/分割/OCR 数据，任务序列长度和描述形式均为教学简化。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：prompt 如何切换任务；统一 seq2seq 输出如何表示 caption、检测框、分割和 OCR；为什么统一输出格式比多头更适合多任务；任务 prompt/任务 token 的表示方式；Florence-2 的限制。阅读《Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks》（arXiv:2311.06242），重点看任务 prompt 设计、统一输出格式、预训练数据组成和消融；再对照 Hugging Face Transformers 的 Florence-2 实现（见 README 的官方实现链接），比较本课的 decoder-only cross-attention 与官方 seq2seq 的差异。可以做的消融是去掉 causal mask、把 `<DESC>` 换成 `<CLS>` 输入、或把词表扩大，观察序列格式和训练难度；读论文时注意区分“统一表示”的收益与长序列、坐标量化带来的代价。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- 作者：Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan
- 发表：CVPR 2024（2024）
- arXiv：<https://arxiv.org/abs/2311.06242>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

计算机视觉的通用模型要在两个维度上同时胜任：一是空间层级，从图像级理解、区域级定位一直到像素级分割；二是语义粒度，从粗粒度类别、短语定位到细致的属性描述、OCR 文本和分割轮廓。论文回顾了三条主流预训练路线：ImageNet 式有监督分类擅长识别但任务固定，自监督（如 SimCLR、MoCo、MAE）缺少语言语义监督，弱监督（如 CLIP、Florence-1、SAM）多提供图像级或区域级的图文对应，难以覆盖细粒度的空间输出。与此同时，检测、分割、OCR、grounding 等任务通常需要专用检测头、分割头或适配器，各自有不同输出格式和损失。

因此，Florence-2 要回答两个问题：第一，能否用一个统一的序列到序列（seq2seq）视觉基础模型、以文本 prompt 指定任务、以文本 token 表示所有输出，从而不设计任务专用头，并用单一交叉熵目标完成图像描述、目标检测、指代表达、OCR、区域描述和分割等任务？第二，支撑这种多任务学习需要覆盖空间层级与语义粒度的大规模、高质量标注，现有数据集规模和标注种类都不够，如何自动且可靠地构造这类数据？

### 2. 核心贡献

第一，论文提出统一的、基于 prompt 的视觉表示：输入是图像加任务提示文本，输出统一为文本 token 序列；任务切换只依赖输入 prompt，模型只使用一套参数、一套架构和同一个语言建模损失，不需要为每类任务增加专用头或分支。第二，构建 FLD-5B 数据集：包含 126M 图像和 5.4B 综合视觉标注，分为 500M 文本标注、1.3B 区域-文本标注和 3.6B 文本短语-区域标注三类；其数据引擎由专用模型协同的初始标注、数据过滤与增强、以及用多任务模型迭代精炼三个阶段组成。第三，模型采用 DaViT 视觉编码器和标准的 Transformer 多模态编码器-解码器；通过把坐标量化为词表中的 location tokens，把边界框、四点多边形和分割多边形都表示成可自回归生成的 token 序列，使边界框、OCR 框、区域描述和指代分割共享同一输出格式。第四，发布 0.23B 和 0.77B 两个规模的模型，从零样本评测、公开数据微调和预训练骨干迁移三个层面展示能力：零样本 COCO Caption 达到 135.6 CIDEr，零样本文本定位和多语言/多任务场景均有提升，微调后在 RefCOCO 系列等任务上超过专用模型，预训练骨干在 COCO 检测、实例分割和 ADE20K 语义分割上也优于 ImageNet 预训练基线并提高训练效率。

### 3. 方法与结构

输入图像 $I\in\mathbb{R}^{H\times W\times 3}$ 经 DaViT 视觉编码器得到视觉 token 特征 $V\in\mathbb{R}^{N_v\times D_v}$，再经线性投影和 LayerNorm 对齐到语言模型的维度 $D$，得到 $V'$。任务提示文本经扩展后的分词器得到词嵌入 $T_{\mathrm{prompt}}\in\mathbb{R}^{N_t\times D}$。模型把二者拼接成多模态编码器输入 $X=[V',T_{\mathrm{prompt}}]$，由标准 Transformer 编码器-解码器处理，解码器通过因果自注意力和对编码器输出的交叉注意力，自回归生成目标序列 $y$。训练目标就是统一的交叉熵：

$$
L(\theta)=-\sum_{i=1}^{|y|}\log P_\theta\bigl(y_i\mid y_{<i},x\bigr).
$$

所有任务都被表述为“给定图像和 prompt，输出对应响应”的翻译问题。响应可以是纯文本，如简短描述、详细描述、OCR 文本；也可以包含区域信息。对区域类任务，论文在词表中加入表示量化坐标的 location tokens，坐标被归一化后离散到 1,000 个 bin。边界框写成 $(x_0,y_0,x_1,y_1)$，用于目标检测和密集区域描述；四点框写成 $(x_0,y_0,\ldots,x_3,y_3)$，用于文本检测与 OCR；多边形写成 $(x_0,y_0,\ldots,x_n,y_n)$，用于指代表达分割。文本 prompt 和输出响应都可以是文本或区域，因而同一个模型既能输出“Locate the objects in the image.”后的框序列，也能输出“人物骑红色自行车”这类描述或分割多边形。

数据引擎是论文的另一半方法。图像来自 ImageNet-22K、Object365、Open Images、Conceptual Captions 和 LAION 等来源，已有标注与专家模型生成的结果被合并。按论文描述，工作流分三步：首先用离线专用模型（检测、grounding、OCR、分割等）和在线服务做初始标注，不同模型协同给出互补结果；其次进行过滤与增强，包括用依存句法解析文本并筛除对象过多或过于简单的描述、对区域框设置置信度阈值、非极大值抑制去重、文本去重等；最后用已经训练出的多任务模型对数据再做预测和迭代精炼，修正初始标注中的错误和遗漏，并补充详细描述等困难任务。这样得到的三类标注统一格式后，全部用于多任务 seq2seq 训练。

数据流上，训练样本由“图像 + 任务 prompt + 目标 token 序列”组成，location tokens 与普通文本 token 一样参与 teacher forcing 和交叉熵；推理时只给图像和任务 prompt，解码器按任务生成文本或坐标 token，再把 location tokens 还原为框或多边形顶点。模型没有为检测、分割、OCR 设置任务专用解码器，输出的任务差异完全由 prompt 和 token 格式承担；这正是论文所谓“统一表示”的具体含义。

### 4. 数据、训练与实验设置

训练数据 FLD-5B 覆盖 126M 图像和 5.4B 标注：其中 500M 是文本标注，1.3B 是区域-文本标注，3.6B 是文本短语-区域标注。文本标注包括简短描述、详细描述、OCR 等；区域-文本标注覆盖图像级和区域级描述；文本短语-区域三元组将文本短语与区域对齐，用于 grounding、密集描述和区域分类等。标注由数据引擎以专用模型和在线服务为起点，再经过滤与迭代精炼生成；既利用已有数据集的人工标注，也使用自动模型补充新的标注类型。

模型有两个尺寸：Florence-2-B 为 232M 参数，Florence-2-L 为 771M 参数。视觉编码器是 DaViT，多模态编码器-解码器从 UniCL 和 BART 初始化。训练用 AdamW 和余弦学习率衰减，base 模型最大学习率 $10^{-4}$，large 模型 $10^{-5}$，前 5,000 步线性预热；base 和 large 的 batch size 分别为 2048 和 3072。模型先在 $384\times384$ 分辨率上训练到 3B 有效样本，再做高分辨率微调：base 用 0.5B 样本、large 用 0.1B 样本，分辨率提高到 $768\times768$。这些设置说明论文先以大规模多任务数据训练通用表示，再用高分辨率数据提升定位与细节任务。

评测分三部分：第一是在不额外微调的条件下，在多类任务上评测零样本能力，包括 COCO Caption、Flickr30K 定位、RefCOCO/RefCOCO+/RefCOCOg 指代表达理解和指代分割等；第二是在公开监督数据上继续微调一个通用模型，与 Flamingo-80B、Kosmos-2（1.6B）、PolyFormer、UNINEXT 等模型比较；第三是测试预训练骨干的迁移能力，把编码器接到 Mask R-CNN、DINO、UperNet 等框架上，在 COCO 检测、实例分割和 ADE20K 语义分割上对比 ImageNet 预训练骨干。指标包括 CIDEr、Recall@1、Accuracy@0.5、mIoU 和 mAP。论文还做了模型规模和数据规模的扩展实验，观察零样本性能随参数量和预训练数据量的变化。

### 5. 主要结果与证据

零样本方面，论文报告 Florence-2-L 在 COCO Caption 上得到 135.6 CIDEr；作者强调它使用的参数量不到 80B Flamingo 的 1%，而 Flamingo 的 CIDEr 为 84.3。区域级任务上，Florence-2-L 在 Flickr30K 定位的 Recall@1 比 1.6B 的 Kosmos-2 高 5.7，在 RefCOCO、RefCOCO+、RefCOCOg 上分别约高出 4%、8%、8% 的绝对点；它还在指代分割（RES）上得到 35.8% mIoU，而论文指出此前的基础模型尚不支持这一能力。这些结果说明统一输出格式不只能做图像描述，还能把定位和分割纳入同一生成接口。

在公开监督数据上微调后，论文报告 Florence-2-L 在 COCO Caption Karpathy 测试集上达到 140.0 CIDEr，超过 80B Flamingo 的 138.1；在 RefCOCO 指代表达理解上，它比采用回归式专用预测头的 PolyFormer 高 3.0 Accuracy@0.5，在指代分割上高 3.54 mIoU；在 RefCOCO 上还比基于可变形检测器与 DINO 的 UNINEXT 高 0.8 Accuracy@0.5。作者把这类优势归因于标准多模态 Transformer 编码器-解码器加统一 token 输出，而不需要任务专用检测头或适配器。

骨干迁移方面，论文报告以 Florence-2 预训练的编码器为骨干，在 COCO 检测、COCO 实例分割和 ADE20K 语义分割上分别比 ImageNet 预训练基线提升 6.9、5.5、5.9 个点，所用框架分别为 Mask R-CNN、DINO 和 UperNet；同时报告约 4 倍的训练效率提升。消融与扩展实验还显示，模型规模和预训练数据规模增大时，零样本性能总体提升，说明该预训练范式具有较好的可扩展性。综合来看，证据有三类：统一格式的可行性、零样本/微调的性能，以及通用视觉骨干的迁移价值；三者共同支持“统一、基于 prompt 的视觉表示”这一主张。

### 6. 局限与影响

首先，坐标被量化到 1,000 个 bin，定位精度受离散上限约束；对很小的目标、密集排列的物体、复杂轮廓和细粒度 OCR 框，量化误差会直接限制最终准确度。其次，分割以多边形顶点序列表示，边界细节和顶点数量受输出序列长度与词表设计限制；检测、密集区域描述、OCR 和分割都需要生成大量 token，推理成本明显高于短文本描述，长序列解码也更慢。第三，任务切换依赖 prompt 模板，模型在训练时见过的提示格式与任务上表现最好；如果推理时改动提示措辞、输出格式或引入训练未覆盖的任务，性能可能不稳定。第四，统一模型中的任务之间可能互相干扰，某些任务的收益不足以抵消共享表示带来的约束；论文的零样本与微调结果也表明，大模型和通用性并不自动等于每个任务都达到专用系统的极限。第五，数据引擎依靠自动模型标注和模型迭代精炼，仍可能把检测器、OCR、分割或描述模型的偏差和错误带入训练数据；过滤规则也可能改变数据分布。最后，模型是静态图像任务模型，不处理视频和音频，也不是开放式多轮对话助手；描述任务仍可能出现不准确或无依据的文本，而数据规模、版权与应用合规也构成现实成本。

影响方面，Florence-2 让“用文本 prompt 和统一 token 序列处理视觉任务”的做法变得具体可复现：location tokens 将框、四边形和多边形纳入语言模型词表，使序列到序列的建模方式能够同时处理语义和空间输出；FLD-5B 及数据引擎则展示了自动标注、过滤和迭代精炼如何支撑多任务视觉预训练。后续的视觉基础模型、统一多模态模型和开放源码实现（例如 Hugging Face Transformers 中的 Florence-2）广泛采用了类似的 prompt 接口、区域 token 或数据构建思路。它并不否认专用模型在单项任务上的价值，而是提供了另一条可扩展的通用视觉表示路线。

### 7. 阅读路线与思考题

建议先读第 2 节的“Rethinking Vision Model Pre-training”和第 3 节的模型与任务格式，明确为什么所有任务可以化成同一个序列到序列损失；再读第 4 节的数据引擎，重点理解三类标注、专用模型协作、过滤规则和迭代精炼如何连接；最后读第 6 节的评测与表 4、5、6，把零样本、公开数据微调和骨干迁移三个层面的数字分开看，注意“零样本”和“微调后”结论的边界。可以对照本课的 Florence-1、Kosmos-2、Flamingo 等扩展材料，以及课程 README 中列出的 Hugging Face 官方实现和训练配置，检查 prompt 模板、location token 化和多模态编码器-解码器结构。

思考题：为什么把任务编码成 prompt、把输出编码成文本 token，可以避免检测头、分割头等多头设计？输出格式统一后，长序列、坐标量化和推理延迟分别付出什么代价？论文的零样本评测与微调评测分别说明了什么，不能互相替代的是什么？数据引擎的三步中，哪一步最可能引入或放大标注偏差？如果要把该框架扩展到视频、3D 或交互式对话，序列格式和位置表示需要怎么改？课程 `impl/` 中 `<CLS>`、`<DESC>` 的最小任务 token 实验只是任务切换和序列结构的教学简化，不能代表本文的检测、分割与 OCR 结果；阅读时应把 toy 机制与论文的大规模任务、数据和评测分开。

## 官方资源

- [官方权重（Florence-2-base）](https://huggingface.co/microsoft/Florence-2-base)
- [官方技术文档（Hugging Face Florence-2）](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [官方实现路径（Transformers Florence-2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/florence2)

## 学习仓库与补充资料

- [Transformers Florence-2 文档](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [Florence-2 模型卡](https://huggingface.co/microsoft/Florence-2-base)

## 读完要能回答

1. Florence-2 如何用文本 prompt 切换视觉任务？
2. seq2seq 输出如何同时表示 caption、检测框、分割和 OCR？
3. 为什么统一输出格式比多个任务头更适合多任务？
4. 任务 prompt/任务 token 的表示方式是什么？
5. Florence-2 的限制在哪里？

## 机制实验（本地可跑）

实现任务 prompt token + 简单 seq2seq 头：给定不同 task token，在 CIFAR-10 小样本上分别做分类/描述式输出，验证任务切换。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：29 · Flow Matching、Rectified Flow 与 DiT](../29-flow-matching-dit/README.md) · [下一站：31 · Show-o →](../31-show-o/README.md)
