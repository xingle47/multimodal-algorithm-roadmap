# Qwen-VL · 原始论文详解

- 标题：Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- 作者：Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, Jingren Zhou
- 发表：arXiv preprint / 技术报告（2023）
- arXiv：<https://arxiv.org/abs/2308.12966>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

## 1. 研究背景与问题

2023 年前后，开源视觉语言模型（LVLM）通常把预训练视觉编码器的图像特征接到大语言模型上，能够做图像描述和常规 VQA，但与同期闭源模型存在明显差距：训练和优化不充分，且多数模型只以粗粒度方式感知图像——用全局视觉向量或少量视觉 token 表达整图，缺少目标定位（grounding）、文本阅读（OCR）以及细粒度视觉理解能力。现实场景中，用户不仅问“图上有什么”，还会问“哪个物体在哪里”“票据上的文字是什么”“多个截图有什么关系”，这些任务要求模型保留空间位置和密集文字信息。

论文试图在开源模型中同时实现四个目标：视觉理解、物体定位、文本阅读、多模态对话，并支持英文、中文和多语言指令、任意交错的多图输入。核心矛盾是视觉信息的长度与保真度：把所有 ViT patch token 都送入语言模型会让上下文过长、成本不可控；只用一个全局向量又会丢失定位和 OCR 所需的空间与细节。Qwen-VL 用“视觉编码器 + 位置感知适配器 + 语言模型”的简洁接口，在固定视觉 token 长度的约束下尽量保留空间信息，并通过多阶段、多任务数据让同一个语言模型生成回答、坐标和文字。

## 2. 核心贡献

第一，提出 Qwen-VL 系列模型：Qwen-VL 与指令微调后的 Qwen-VL-Chat，支持图像理解、视觉定位、OCR、多图和中文对话；模型总参数约 9.6B，其中视觉编码器 1.9B、视觉语言适配器 0.08B、语言模型 7.7B。第二，设计位置感知视觉语言适配器（position-aware vision-language adapter）：用单层交叉注意力把 ViT 的 patch 特征压缩为固定 256 个视觉 token，并在交叉注意力的 query-key 对中注入二维绝对位置编码，缓解压缩造成的空间信息损失。第三，设计统一的输入输出接口：用特殊 token 标记图像、边界框、指代区域和 OCR 四边形区域，边界框坐标归一化到 $[0,1000)$ 后写成字符串由语言模型生成，使定位和文本阅读与问答共享同一个自回归接口。第四，构建多阶段训练管线与多语言多模态语料：约 14 亿清洗后的图文对、七类多任务数据、35 万条指令微调数据，在图像描述、VQA、文本型 VQA、指代表达定位、多图对话和中文场景上取得当时同类规模通用模型的领先结果。

## 3. 方法与结构

Qwen-VL 由视觉编码器、位置感知适配器和语言模型三部分组成。视觉编码器采用 OpenCLIP 预训练的 ViT-bigG，输入图像在训练和推理时缩放到 $448\times448$，以 stride 14 切成 $32\times32=1024$ 个 patch 特征。语言模型初始化自 Qwen-7B。适配器是随机初始化的单层交叉注意力：一组可训练的 query 向量（最终选 256 个）作为 $Q$，视觉编码器的 patch 特征作为 $K$、$V$，把 1024 个 patch 特征压缩成 256 个视觉 token。为了在压缩时保留“哪个 patch 在哪里”的信息，论文把二维绝对位置编码加入交叉注意力的 query-key 对中：

$$
e_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}+P_{2\mathrm{D}}(i,j),\qquad \mathrm{Attn}_i=\sum_j\mathrm{softmax}_j(e_{ij})v_j
$$

其中 $P_{2\mathrm{D}}(i,j)$ 表示查询位置与图像 patch 位置之间的二维位置关系。与直接让语言模型看所有 patch 相比，适配器把视觉序列长度固定为 256；与只输入一个全局向量相比，多个 query 能分别抽取不同区域的内容，二维位置项则让 query 能够区分上下左右。视觉 token 序列的首尾用 `<img>` 和 `</img>` 标记，便于在一个序列中插入多张图像。

输入输出接口是 Qwen-VL 的另一项核心设计。任意边界框先归一化到 $[0,1000)$ 的范围，再写成 `(X_top_left, Y_top_left), (X_bottom_right, Y_bottom_right)` 这样的字符串，作为普通文本 token 被分词，不需要额外的坐标词表；`<box>` 与 `</box>` 包裹检测/定位字符串，`<ref>` 与 `</ref>` 标出被边界框指向的词语或短语，OCR 场景还用四边形区域标记配合 `<quad>` 类特殊 token。问答、描述、坐标和 OCR 文字都作为语言模型的下一个 token 预测目标，因此同一个模型既能输出“这是什么”，也能输出“它在哪”和“上面写了什么”。这降低了多任务接口的工程复杂度，但也要求模型严格遵守坐标文本格式。

训练分三个阶段。第一阶段做大规模图文预训练：视觉编码器与适配器可训练，语言模型冻结，输入分辨率 $224\times224$，优化目标是文本 token 的交叉熵；使用的 50 亿原始图文对清洗后保留约 14 亿对，其中英文约 77.3%、中文约 22.7%，训练 5 万步，批大小 30720，学习率 $2\times10^{-4}$，约消耗 15 亿图文样本。第二阶段做多任务预训练：输入分辨率提高到 $448\times448$，解冻语言模型并训练整个模型，同时训练七个任务——图像描述 19.7M、VQA 3.6M、grounding 3.5M、指代 grounding 8.7M、带定位的描述生成 8.7M、OCR 24.8M、纯文本自回归 7.8M；数据来自 LAION、DataComp、Coyo、CC、COCO、GQA、VQAv2、DocVQA、TextVQA、ChartQA、AI2D、GRIT、Visual Genome、RefCOCO 系列及 SynthDoG/Common Crawl 的 PDF 与 HTML 等。第三阶段做指令微调：冻结视觉编码器，优化语言模型与适配器，使用约 35 万条多模态指令数据（含人工标注、模型生成、策略拼接的定位与多图对话），得到 Qwen-VL-Chat；训练中混合纯文本对话以保持语言能力。

## 4. 数据、训练与实验设置

预训练数据方面，论文先收集约 50 亿图文对，经清洗保留约 14 亿对；来源包括英文的 LAION-en、LAION-COCO、DataComp、Coyo、CC12M、CC3M、SBU、COCO Caption，以及中文的 LAION-zh 和内部数据。多任务阶段的数据规模和来源如表 3 所列（见上一节），其中 OCR 占比最大，包含 SynthDoG 合成的中英文场景文字图像以及 Common Crawl 的 PDF/HTML 数据；GRIT、Visual Genome 和 RefCOCO/+/g 用于 grounding 与指代 grounding；交错图文数据通过把同任务样本拼成 2048 长度的序列构造。指令微调阶段的 35 万条数据覆盖描述、单图/多图对话、定位、OCR 和中文交互，并保留纯文本对话。

评测覆盖多个维度。图像描述在 NoCaps 与 Flickr30K 的零样本设置下用 CIDEr 评估，采用“Describe the image in English:”类提示和贪心解码。常规 VQA 包括 VQAv2、OKVQA、GQA、ScienceQA 和 VizWiz；多数使用开放式答案生成，ScienceQA 约束在候选项内。文本型 VQA 包括 TextVQA、DocVQA、ChartQA、AI2Diagram 和 OCR-VQA。指代表达理解在 RefCOCO、RefCOCO+、RefCOCOg 与 GRIT 上评估。少样本学习在 OKVQA、VizWiz、TextVQA、Flickr30K 上比较；指令跟随与对话使用 TouchStone（英/中）、SEED-Bench 和 MME；另外在纯文本基准上检查多模态训练是否损害语言能力。对比模型包括 BLIP-2、InstructBLIP、Flamingo-9B/80B、OpenFlamingo、mPLUG、mPLUG-DocOwl、LLaVA、MiniGPT-4、Shikra 等通用模型以及部分专用 SOTA。需要注意，不同论文的提示、零样本/微调设置和答案后处理不同，跨表比较要回到原协议。

## 5. 主要结果与证据

论文报告 Qwen-VL 系列在同类规模通用模型中刷新了多项视觉中心基准的成绩，覆盖图像描述、问答、定位以及零样本和少样本设置。具体而言，Qwen-VL 在 Flickr30K karpathy-test 的零样本图像描述上取得 85.8 CIDEr，超过参数量更大的 Flamingo-80B；在常规 VQA 上，Qwen-VL 的 VQAv2、OKVQA、GQA 准确率分别为 79.5、58.6、59.3，明显优于同期 LVLM；在文本型 VQA（TextVQA、DocVQA、ChartQA、AI2Diagram、OCR-VQA）上，多数基准优于此前通用模型，且常见较大幅度领先。指代表达理解实验显示 Qwen-VL 在 RefCOCO/+/g 与 GRIT 上处于通用模型前列，接近专用模型；少样本实验中，Qwen-VL 在 OKVQA、VizWiz、TextVQA、Flickr30K 上取得与 Flamingo-80B、IDEFICS-80B 可比的成绩，而模型规模小得多。

指令微调后的 Qwen-VL-Chat 在 TouchStone 英/中、SEED-Bench 和 MME 上相对其他指令微调 LVLM 有明显优势，尤其体现在中文能力、文字识别和图表理解；SEED-Bench 上把视频简单抽四帧也能迁移部分能力。纯文本基准显示，多任务预训练和指令数据中加入纯文本数据后，Qwen-VL 基本保持了 Qwen-7B 的语言能力。消融方面，适配器 query 数量的实验比较 64、144、256、400 个 query：query 太少会丢失信息（尤其 448 输入时 ViT 输出有 1024 个 patch），太多则初始收敛更慢、计算更大，最终选 256；窗口注意力与全局注意力的对比中，使用窗口注意力在 $448\times448$ 下训练速度提升有限（约 9 秒对 10 秒每次迭代）但损失更高，在 $896\times896$ 下虽然更快（约 25 秒对 60 秒）仍过慢，因此 Qwen-VL 最终保留全局注意力。这些结果来自论文自己的训练和评测，不应与课程中 64 个图像 token、8 个 query 的机制实验混同。

## 6. 局限与影响

Qwen-VL 的局限首先在于固定 256 个视觉 token 的压缩：高分辨率、密集小字、长文档或 tiny 目标仍可能在压缩中损失细节，增加 query 数又会提高上下文成本并影响收敛；固定 $448\times448$ 输入和全局注意力也使视觉编码在高分辨率下代价很高，作者在消融中尝试窗口注意力但发现质量下降而放弃。其次，坐标被归一化到 $[0,1000)$ 后以字符串生成，精度受离散化限制，小边界框或极端长宽比会损失定位精度；OCR 与 grounding 依赖特殊 token 和格式，解析器必须严格一致。第三，模型仍可能产生与图像不一致的回答（幻觉），OCR 能力受训练语料和语言覆盖限制，grounding 和文本阅读并非对所有类型图像都稳健；多阶段训练、14 亿图文对与多任务数据构建成本高，复现门槛不低。最后，模型不支持视频和音频，长上下文和动态分辨率能力尚未实现。

影响方面，Qwen-VL 建立了 Qwen 系列 VLM 的基本技术框架：视觉编码器、适配器、语言模型三段式结构，以及图像/框/指代/四边形特殊 token 和“图像—描述—框”联合训练。它把 grounding 和 OCR 从附加检测头中解放出来，放进语言模型的自回归接口，并通过位置感知适配器保留空间信息；后续 Qwen2-VL 用动态分辨率、2D-RoPE、M-RoPE 和 $2\times2$ token 合并替代固定 query 压缩，Qwen2.5-VL 重新引入窗口注意力与全局层的混合并加入动态 FPS、绝对时间和 QwenVL HTML 文档输出，Qwen3-VL 进一步用 DeepStack 和 interleaved-MRoPE 强化多层特征与时空位置编码。Qwen-VL 报告中关于固定 query 压缩与窗口注意力的取舍，正好成为理解后续几代模型为何改变架构的起点。

## 7. 阅读路线与思考题

建议先读摘要、引言和图 3 的三阶段训练流程图，明确 Qwen-VL 要同时解决理解、定位和文本阅读；再看视觉编码器、位置感知适配器和输入输出接口，理解 1024 个 patch 如何经 256 个 query 压缩、二维位置编码加在哪里、坐标如何写成文本；随后看三阶段训练的数据和超参数，区分 Stage 1 冻结语言模型、Stage 2 全参数、Stage 3 冻结视觉编码器；最后看图像描述、VQA、文本型 VQA、定位、少样本、指令跟随和纯文本结果，以及 query 数与窗口注意力消融。阅读时把论文的 9.6B 模型、448 分辨率和 14 亿图文对与课程的 MiniQwenVL 适配器数据流分开，区分真实结果与 toy 实验。

思考题：1）Qwen-VL 为什么要用可学习 query 做交叉注意力压缩，和直接输入所有 patch token 或只输入全局向量相比有什么取舍？2）二维位置编码为什么加在交叉注意力的 query-key 对上，而不仅仅加在视觉特征输入上？3）边界框为什么写成 `(x1,y1),(x2,y2)` 文本，特殊 token `<box>`、`<ref>`、`<quad>` 各起什么作用？4）Qwen-VL 的三阶段分别训练哪些参数、使用什么分辨率和目标，为什么这样安排？5）Stage 2 的七类任务数据各自解决什么能力，OCR 数据为什么占大头？6）query 数量从 64 增加到 400 时，收敛、表达能力和计算成本如何变化？7）为什么窗口注意力在 Qwen-VL 里被放弃，而后续 Qwen2.5-VL 又引入窗口注意力，差别可能在哪里？8）固定 256 token 压缩会在哪些场景失效，Qwen2-VL 的动态分辨率如何应对？9）Qwen-VL 的 grounding 和 OCR 能力分别来自架构、数据和训练目标的哪些部分，如何设计实验区分？10）纯文本数据混入多模态训练的作用是什么，如何评估多模态训练对语言能力的损害？
