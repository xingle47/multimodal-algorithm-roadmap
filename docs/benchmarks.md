# 多模态评测基准必读

评测基准没有“模型核心 nn.Module”，强行给它们写一个神经网络反而会变成假实现。因此 MMMU、MathVista、HallusionBench、MMBench、POPE 这类工作统一放在本文件，不单独建课程目录。

它们是算法岗面试和项目里最常被问到的“你怎么证明模型真的变强了”。

## 优先级

| 优先级 | 基准 | 主要测什么 | 论文/会议 | 官方仓库 |
|---|---|---|---|---|
| P0 | **MMMU** | 大学水平多学科图文推理，含大量图表、公式、专业图 | CVPR 2024，arXiv 2311.16502 | [MMMU-Benchmark/MMMU](https://github.com/MMMU-Benchmark/MMMU) |
| P0 | **HallusionBench** | 语言幻觉 + 视觉错觉，专门打“看图但没看进去”的模型 | CVPR 2024，arXiv 2310.14566 | [tianyi-lab/HallusionBench](https://github.com/tianyi-lab/HallusionBench) |
| P0 | **MathVista** | 视觉上下文中的数学推理 | ICLR 2024 (Oral)，arXiv 2310.02255 | [lupantech/MathVista](https://github.com/lupantech/MathVista) |
| P1 | **MMBench** | 多模态综合能力，中文生态常用 | ECCV 2024，arXiv 2307.06281 | [open-compass/MMBench](https://github.com/open-compass/MMBench) |
| P1 | **POPE** | 目标级物体幻觉（问“图里有没有某物体”） | EMNLP 2023，arXiv 2305.10355 | [AoiDragon/POPE](https://github.com/AoiDragon/POPE) |

## 论文与资源

### MMMU

- 标题：*MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI*
- 作者：Xiang Yue, Yuansheng Ni, Kai Zhang 等
- 会议：CVPR 2024
- arXiv：<https://arxiv.org/abs/2311.16502>
- 官方代码：<https://github.com/MMMU-Benchmark/MMMU>
- 为什么要看：它考的不是“图里有什么”，而是物理、化学、医学、工程、金融、艺术等专业题的推理。适合检验 VLM 是否真的具备专家级图文理解。

### MathVista

- 标题：*MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts*
- 作者：Pan Lu, Hritik Bansal, Tony Xia 等
- 会议：ICLR 2024 (Oral)
- arXiv：<https://arxiv.org/abs/2310.02255>
- 官方代码：<https://github.com/lupantech/MathVista>
- 项目页：<https://mathvista.github.io/>
- 为什么要看：图表、几何图和数学公式上的推理是 VLM 的硬骨头；MathVista 的题目和评测协议适合拿来做 VLM 数学能力评估。

### HallusionBench

- 标题：*HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models*
- 作者：Tianrui Guan, Fuxiao Liu, Xiyang Wu 等
- 会议：CVPR 2024
- arXiv：<https://arxiv.org/abs/2310.14566>
- 官方代码：<https://github.com/tianyi-lab/HallusionBench>
- 为什么要看：它把幻觉拆成语言先验导致的错误和视觉错觉/视觉编码错误，适合分析自己的 VLM 为什么会“自信地答错”。

### MMBench

- 标题：*MMBench: Is Your Multi-modal Model an All-around Player?*
- 作者：Yuan Liu 等
- 会议：ECCV 2024
- arXiv：<https://arxiv.org/abs/2307.06281>
- 官方代码：<https://github.com/open-compass/MMBench>
- 为什么要看：覆盖中英文、多题型和多学科，是国内多模态团队常用的综合评测之一。

### POPE

- 标题：*Evaluating Object Hallucination in Large Vision-Language Models*
- 作者：Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Xin Zhao, Ji-Rong Wen
- 会议：EMNLP 2023
- arXiv：<https://arxiv.org/abs/2305.10355>
- 官方代码：<https://github.com/AoiDragon/POPE>
- 为什么要看：用 yes/no 探测“图中是否存在某物体”，是理解物体幻觉和评测设计的入门基准。

## 怎么用这些 benchmark 做自己的项目

1. **先固定小评测集**：每个任务先抽 100-300 条，保证有主指标和人工抽查。
2. **不要只看总分**：按题型、图像类型、中文/英文、分辨率分桶。
3. **防数据泄漏**：先查训练数据中是否有 benchmark 图像/题目；不要用测试集调 prompt。
4. **同时报告成本**：p95 延迟、显存、输入分辨率、每张图 token 数，和准确率放在一起。
5. **对 judge 再抽查**：用 LLM-as-judge 时，手动抽查 20-50 条，确认不是奖励了格式。
6. **保留失败样例**：每类错误留 3-5 个可复现样例，写进项目报告。

## 阅读顺序

- 先读 **MMMU** + **HallusionBench**：知道 VLM 的推理上限和幻觉问题。
- 再读 **MathVista**：理解“视觉上下文中的推理”怎么定义。
- 最后读 **MMBench** + **POPE**：知道综合评测和物体幻觉的具体协议。

## 与本课程的衔接

- 读完这些 benchmark 后，回到自己的项目 A（窄场景 VLM 微调），把测试集按上面的分桶方法重新设计。
- 在 `docs/projects.md` 的评测章节里，至少加入一个 hallucination / refusal 指标，而不仅是准确率。
