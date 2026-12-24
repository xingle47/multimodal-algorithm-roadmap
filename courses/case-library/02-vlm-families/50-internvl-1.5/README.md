# 50 · InternVL 1.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites**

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

这篇报告系统展示了开源模型如何缩小与 GPT-4V 的差距，动态高分辨率输入是其中最值得关注的工程点。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL 1.5 是一份技术报告，重点回答：开源多模态模型如何缩小与商业闭源模型的差距；在视觉侧最关键的是“动态高分辨率输入”。高分辨率图像若整体送进 ViT，patch 数按面积增长，送入 LLM 的视觉 token 也随之膨胀，显存与延迟难以接受。本课实现两个机制：把图像按宽高比切成动态 tile，并追加一张整图缩略图；再用 pixel unshuffle 类重排把视觉 token 折叠压缩。

读完要能回答：动态高分辨率如何把大图切成 tile；pixel shuffle/visual token 压缩如何影响质量与速度；为什么高质量 OCR 数据重要；InternVL 1.5 与 GPT-4V 的差距体现在哪些评测；多图/视频输入如何组织。实验用 $32\times32$ CIFAR 小图，把“细节 tile + 全局缩略图 + 压缩 token”的接口跑通。

## 2. 前置知识

需要卷积与 stride、特征图尺寸计算；torch.chunk/cat/interpolate；张量形状 $(B,C,H,W)$ 与 $(B,N,D)$ 的转换；注意力中 token 数与计算量的关系；PixelShuffle 与 PixelUnshuffle 的定义；按宽高比切图；训练/测试与过拟合。特别地，$\mathrm{PixelUnshuffle}(r)$ 把 $(C,H,W)$ 中 $r\times r$ 邻域的空间信息搬到通道，得到 $(C\cdot r^2,H/r,W/r)$：空间 token 减少、通道增加、信息总量不变；PixelShuffle 方向相反。可以把“token 数”理解为 LLM 要读的图片片段数量：tile 越多，细节越多，但 token 越多、上下文和计算成本越高。

## 3. 核心概念与公式

动态切块的网格由图像宽高比决定。设原图高 $H$、宽 $W$，代码中 $\mathrm{aspect}=W/H$：$\mathrm{aspect}>1.5$ 取 $1\times2$，$\mathrm{aspect}<1/1.5$ 取 $2\times1$，否则 $2\times2$。若选择 $R$ 行 $C$ 列，则每块高 $h=H/R$、宽 $w=W/C$；总块数 $R\cdot C$，再额外加 1 张缩略图。缩略图把整图双线性插值到 $(h,w)$，因此每张输入图得到 $R\cdot C+1$ 个相同尺寸的 crop。本课输入 $32\times32$、$\mathrm{aspect}=1$，选 $2\times2$，得到 4 张 $16\times16$ tile 和 1 张 $16\times16$ 缩略图，打包形状 $(5B,3,16,16)$。

为什么缩略图不能省？tile 只含局部，模型需要通过缩略图获得整图上下文，否则“图里有没有某物”“整体布局是什么”等信息可能被切断。为什么压缩 token？假设每个 tile 经编码还有 $M$ 个空间 token，总 token 数约为 $(R\cdot C+1)\cdot M$。用 $\mathrm{PixelUnshuffle}(2)$ 把 $2\times2$ 邻域折叠进通道，空间 token 变为 $M/4$，代价是通道变为 4 倍；在进入 LLM 前，token 数的减少直接缩短上下文，并降低 self-attention 的序列成本。

输出 token 数可写成 $T=(R\cdot C+1)\cdot(h/p)\cdot(w/p)/r^2$，其中 $p$ 是 patch 或等效下采样步长，$r$ 是 unshuffle 倍数（本课 $r=2$）。注意力复杂度随 $T$ 二次增长，而视觉编码器卷积的计算随像素面积增长，因此“切多少块、压缩多少”是质量与成本的旋钮。

## 4. 模型结构 / 算法流程与数据流

`core.py` 的三个模块：

- DynamicTiler：$\mathrm{choose\_grid}(H,W)$ 返回 $(\mathrm{rows},\mathrm{cols})$；forward 用 torch.chunk 先按高再按宽切块，cat 成 $(B\cdot R\cdot C,3,h,w)$；F.interpolate 生成缩略图；与 tiles 拼接得到 $(B\cdot(R\cdot C+1),3,h,w)$，并返回每图 tile 数。
- TileEncoder：共享的两层 $\mathrm{stride}=2$ 卷积 ($3\to32$、$32\to32$)，输入 $16\times16$ 得到 $(N,32,4,4)$；$\mathrm{PixelUnshuffle}(2)$ 得 $(N,128,2,2)$，空间 token 从 16 降到 4；对空间平均得 $(N,128)$；$\mathrm{Linear}(128,\mathrm{d\_model})$ 输出 $(N,\mathrm{d\_model})$。
- MiniInternVL15：tiler $\to$ tile_encoder $\to$ $\mathrm{view}(\mathrm{num\_tiles}+1,B,-1)$ $\to$ 对 crop 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(\mathrm{d\_model},10)$。输入 $(B,3,32,32)$，输出 $(B,10)$。

数据流中的关键对齐是 view：打包顺序是“tile1..tilek、thumbnail”交错于 batch 维，通过 $(\mathrm{num\_tiles}+1,B,-1)$ 再 mean(dim=0) 恢复“每图特征”。真实 InternVL 1.5 用 InternViT、$448\times448$ tile、最多 12 个 tile 以及缩略图，并把压缩后的视觉 token 与 LLM 训练对齐；本课只保留结构接口。

## 5. 训练目标与推理流程

本课仍是分类，用交叉熵。`run.py` 在 2048 张训练图、512 张测试图上训练 15 个 epoch：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，图像先按训练集均值/标准差标准化；每轮打印 train_loss、test_loss、test_acc，模型共 19,306 参数。结果：最终 test_acc=0.3672、test_loss=1.8763；最高单轮准确率是 epoch 10 的 0.4531；训练 loss 最终降到 1.0992，说明出现过拟合。

真实流程则是：图像按动态网格切成 tile 并加缩略图，经过视觉编码器和 token 压缩，把视觉 token 拼进 LLM 的序列，再通过多阶段训练（对齐、指令微调等）学习 OCR、图表、VQA 等任务；推理时更换 tile 数量就会改变 token 预算，从而影响速度、显存和细节保留。高质量 OCR/文档数据的作用在于教模型把视觉局部字符映射到文本，而不只是靠架构；没有相应数据，切得再细也难获得稳定的文字识别能力。

## 6. 关键设计取舍与常见误区

第一，分辨率不是越高越好，也不是越低越好。tile 多保留细节，便于小字和表格；但 token 数、显存、延迟都会上升，而且模型需要见过类似尺度。用缩略图补全局、用压缩降 token，是把“细节”和“上下文/成本”同时纳入设计。

第二，PixelUnshuffle 不是 PixelShuffle。本课要把 token 数减少 4 倍，所以用 $\mathrm{PixelUnshuffle}(2)$，通道 $32\to128$；若误用 $\mathrm{PixelShuffle}(2)$，通道 $32\to8$、空间变大，后续线性层会因形状不匹配报错。论文中“pixel shuffle token compression”是泛称，实际方向要看目的：压缩 token 对应 unshuffle 类操作。

第三，压缩并非无损。把 $2\times2$ 空间折叠到通道保留了局部信息，但再对空间做平均就丢失了位置信息；本课用平均池化是为了分类接口，真实 VLM 通常保留压缩后的 token 序列给 LLM，并配合位置编码，不能把本课的平均池化当成完整方案。

第四，OCR 质量有限并不等于模型无效。本课只用 $32\times32$ CIFAR，分辨率、数据和任务都无法体现 OCR 优势；论文中的差距应看具体评测设置、数据与模型规模，不能拿本课的 36.72% 去对比论文指标。

## 7. 与本课机制实验的对应

函数对应：DynamicTiler.choose_grid 按宽高比决定网格，DynamicTiler.forward 产出 tiles 和 thumbnail 并返回每图 crop 数；TileEncoder 用共享卷积 + PixelUnshuffle 验证 token 压缩；MiniInternVL15.forward 把 crop 特征重新分组求平均后分类。`run.py` 的 evaluate 计算平均交叉熵与准确率，main 固定随机种子、构建模型、训练并报告。

结果（本地 results.md）：params=19,306；tile_grid=2x2、thumbnail=1；最终 test_acc=0.3672，test_loss=1.8763；最高单轮 0.4531。可做的消融：去掉缩略图、把 $2\times2$ 改成 $1\times2/2\times1$（用非方形输入）、改用 PixelShuffle 或去掉 unshuffle 比较 token 数与精度，观察“细节—token—过拟合”的权衡。

## 8. 自测与论文阅读提示

自测：1）动态 tile 如何随宽高比改变块数与尺寸？2）缩略图为什么不可省？3）$\mathrm{PixelUnshuffle}(2)$ 把 $(N,32,4,4)$ 变成什么形状？4）token 压缩如何减少 LLM 上下文？5）tile 越多，OCR 质量与速度如何权衡？6）本课 $2\times2$ 与真实动态分辨率的差别是什么？

阅读报告时先看动态高分辨率的设计动机和流程图，再看数据配比（尤其 OCR/图表数据）与评测；接着看 token 压缩和多图/视频的组织方式，最后看报告的局限。与 GPT-4V 的比较应关注评测类型和设置，定性理解“差距在缩小”即可，不要套用未核实的数字。报告页面：https://arxiv.org/abs/2404.16821

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- 作者：Zhe Chen, Weiyun Wang 等（InternVL Team）
- 发表：arXiv preprint / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2404.16821>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

2024 年开源多模态模型与 GPT-4V 等闭源模型在综合理解上仍有明显差距。论文认为关键差距集中在三点：视觉编码器不够强，输入分辨率低导致小字、表格和文档细节读不清，以及缺少高质量的中英双语、文档类指令数据。直接把高分辨率图像整张送入 ViT 又会产生大量 patch token，使上下文、显存和时延迅速上升。InternVL 1.5 作为技术报告，要回答的是：不改变 ViT-MLP-LLM 的基本框架，如何用强视觉编码器、动态高分辨率和双语 OCR 数据缩小开源与商业模型的差距？具体而言，如何在保留整图上下文的同时切开大图，如何压缩视觉 token，以及这些选择在 OCR、文档、图表和多语言任务上能带来多大收益？

### 2. 核心贡献

报告提出三项简单改进。第一，强视觉编码器：对 InternViT-6B 采用持续学习策略，在更高分辨率与更高质量数据上继续训练，使其能被不同 LLM 复用，成为可迁移的视觉基础模型。第二，动态高分辨率：根据图像宽高比和分辨率，将图像切成 1 到 40 个 $448 \times 448$ 的 tile，并额外保留一张整图缩略图提供全局上下文，从而支持最高约 4K 的输入；同时用 Pixel Shuffle 类操作把视觉 token 压缩为原来的四分之一。第三，高质量双语数据：人工构建中英双语高质量问答数据，覆盖常见场景和文档图像，以提升 OCR 与中文任务。模型采用 ViT-MLP-LLM 架构，将 InternViT-6B 通过随机初始化的 MLP 投影接到 InternLM2-20B 上，总参数量约 26B。报告在 18 个基准上与开闭源模型比较，并在其中 8 个取得当时最优。

### 3. 方法与结构

整体结构是视觉编码器、MLP 投影层和语言模型串联：图像经 InternViT-6B 得到视觉 token，经 MLP 映射到 InternLM2-20B 的表示空间，与文本 token 拼接后自回归生成。动态高分辨率把输入图像按预设的宽高比切块：对图像 $(H, W)$ 选取最接近其比例的网格 $r \times c$，每块为 $448 \times 448$，另外把整幅图像缩放成一张同尺寸缩略图。设切块数为 $n_t$，则每张图送入视觉编码器的图像块数为 $n_t+1$。InternViT 的 patch 大小为 14，每个 $448 \times 448$ 块产生 $32 \times 32 = 1024$ 个 token；经过 $2 \times 2$ 的 Pixel Shuffle 压缩后保留 $1024/4=256$ 个 token。因此单张图的视觉 token 数为

$$ T = (n_t + 1)\cdot \frac{(448/14)^2}{4} = (n_t+1)\cdot 256. $$

训练时把图块数限制在 1 到 12，加上缩略图后视觉 token 数在 256 到 3328 之间；测试时可把图块数扩展到 40，从而处理约 4K 分辨率的输入，此时 token 数超过一万。压缩操作把同一位置邻域的信息折叠到通道维，再由后面的 MLP 重新投影；缩略图负责回答“整幅图是什么”，局部图块负责回答“小字和细节是什么”。训练上，报告把 6B 视觉编码器的持续学习作为第一项改进：用 448 分辨率的高质量图文数据继续训练 InternViT，使其提升后还能迁移到不同 LLM；训练分为两阶段，预训练阶段训练视觉编码器与 MLP 投影，微调阶段再更新全部参数。这样 MLP 既充当投影，也保留了视觉编码器的通用表示。数据流上，一张图像先被切成多张 448 像素块和一张缩略图，视觉得到的多组 token 经 MLP 后按空间顺序拼进文本序列；推理时模型按同一流程自动决定图块数。

### 4. 数据、训练与实验设置

训练数据分为视觉编码器持续学习数据和指令微调数据。前者以 448 分辨率配对的图文对为主；后者是报告特别强调的高质量中英双语数据，覆盖常见场景、截图、文档与图形图像，用英文和中文问答对标注，并加强了 OCR、表格和图表类样本。报告的训练配方相对简洁：预训练阶段训练 InternViT-6B 与 MLP 投影（其中 6B 编码器继续在 448 分辨率的高质量图文数据上做持续学习），微调阶段再更新全部参数，并在动态高分辨率设置下做指令微调；训练时输入被切成 1 到 12 个 448 块，测试时可扩展到 40 块，整体视觉 token 预算随分辨率变化。评测使用 18 个基准，覆盖 MMMU 等多学科理解、DocVQA、InfoVQA、ChartQA、TextVQA、OCRBench 等文档/OCR 任务，以及通用多模态基准；比较对象包括 GPT-4V、Gemini Pro、Claude 3 等商业模型和 LLaVA、Qwen-VL 等开源模型。报告重点对比了 OCR、文档、图表、中文场景等高分辨率与多语言能力。

### 5. 主要结果与证据

报告的核心结论是：在仅 26B 参数、开源数据和模型的条件下，InternVL 1.5 在多模态理解上缩小了与 GPT-4V 的差距，并在 18 个基准中的 8 个取得当时最优。它最突出的收益集中在依赖细节的任务上：高分辨率输入配合动态切块，使文档问答、图表理解、OCR 和场景文字识别明显强于低分辨率模型；中英双语数据则改善了中文问答与中文 OCR。作为对照，报告同时列出了开源模型和 GPT-4V 等商业模型的结果，强调开源模型在文档和 OCR 方向已具备竞争力，同时在少量基准上与 GPT-4V 仍有差距。结构上的证据是：动态切块让输入分辨率从固定尺寸扩展到约 4K，缩略图补充了全局信息；Pixel Shuffle 将每个块的 1024 个 token 压到 256 个，在扩展 40 块时仍能把序列控制在可接受范围。需要注意，报告是技术报告而非严格对照的论文：18 个基准的结果来自不同的提示和评测配置，高分辨率与双语数据同时引入，因此很难把增益单独归因于某一项；它的价值更在于给出了一套可复制的工程配方。

### 6. 局限与影响

局限方面：第一，26B 参数（6B 视觉编码器加 20B 语言模型）仍属于服务器级规模，离端侧部署很远；推理时视觉 token 数可以随图块数增长到一万以上，高分辨率带来的计算和显存开销明显。第二，动态切块依赖预设的宽高比和多块选择规则，极端长宽比、旋转或倾斜文字、密集表格等仍可能被切坏或缩小失真；缩略图只保留一个低分辨率的全局视图，细节与全局之间仍有权衡。第三，Pixel Shuffle 类的 token 压缩是有损的，可能在细粒度视觉任务上损失定位或字符笔画信息。第四，双语数据虽然提升中文能力，但语言覆盖仍以中英文为主；高质量人工标注成本高，数据的可扩展性受限。第五，报告缺少系统的消融，没有分别量化强视觉编码器、高分辨率和数据三者的贡献；评测也以基准为主，缺少真实应用中的鲁棒性和安全评估。影响方面，InternVL 1.5 把“动态切块加缩略图加 token 压缩”的高分辨率方案固定下来，后续 InternVL 2.0/2.5/3 系列沿用 448 tile 与 Pixel Unshuffle 路线；ViT-MLP-LLM 的结构也成为后续版本的默认骨架。与后来的版本相比，1.5 尚未系统支持多图和视频、偏好优化和强化学习，其报告的多图/视频能力有限；这些空白在 2.0 及之后逐步补齐。

### 7. 阅读路线与思考题

建议先读摘要和引言掌握“强视觉编码器、动态高分辨率、高质量双语数据”三点，再读方法中的切块与压缩示意，随后看数据构建与训练配方，最后对照 18 个基准确认高分辨率任务与通用任务的表现差异。思考题：(1) 为什么动态切块还需要缩略图？去掉缩略图可能影响哪类问题？(2) 每个 $448 \times 448$ 块经 InternViT 后有多少 token？Pixel Shuffle 把它压到多少？换成平均池化会怎样？(3) 训练只用 1 到 12 块、测试扩展到 40 块，两者之间存在什么分布差异？(4) 26B 模型中视觉和语言各自的贡献是多少？报告能否把增益分开归因？(5) 4K 输入时最多会产生多少视觉 token？这些 token 进入 20B 语言模型后，显存和时延瓶颈在哪？(6) 相比 1.0 的 QLLaMA 方案，1.5 改用 MLP 投影失去了什么、换来了什么？

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL-Chat-V1-5）](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)

## 学习仓库与补充资料

- [InternVL 官方示例与推理脚本](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. 动态高分辨率输入如何把大图切成 tile？
2. 像素重排 / visual token 压缩如何影响质量与速度？
3. 为什么高质量 OCR 数据对 VLM 如此关键？
4. InternVL 1.5 与 GPT-4V 的差距体现在哪些评测？
5. 多图/视频输入如何组织？

## 机制实验（本地可跑）

用 vLLM 或 transformers 部署 InternVL-Chat-V1-5，测试不同分辨率/tile 配置对 OCR 和图表问答的影响；记录视觉 token 数和显存。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：49 · InternVL](../49-internvl/README.md) · [下一站：51 · InternVL 2.5 →](../51-internvl-2.5/README.md)
