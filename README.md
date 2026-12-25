# 多模态算法学习路线（VLM + 全模态选修）

面向多模态 / 视觉语言算法岗的学习仓库。**先补基础，再走 VLM 主线，最后按方向扩展生成、音频、视频、3D、具身和 GUI Agent。**

> 适合有后端工程经验、数学和机器学习基础需要边做边补的人。目标不是背完 64 个课题，而是能读论文、做对照实验、评测模型、解释失败，并把它整理成能讲清楚的项目。

本机硬件：**RTX 5090 32GB**。所有实践按单卡显存设计，机制实验可在 CPU/GPU 运行，真实任务再按权重预算选择。

## 先看这里

- 共 **75** 个主题：**25 门必修**、**27 门选修**、**23 门案例库**。
- **必修**是第 01–25 课（基础诊断 → LLM 基础 → 视觉与跨模态基础 → VLM 架构与训练 → 数据、评测与对齐）；不要跳级刷模型版本。
- **选修**是第 26–52 课（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）；完成主线后先选 1-2 个方向，不要一次铺开所有模态。
- **案例库**是第 53–75 课（模型家族与专题），按需阅读，不进入进度，不要求逐篇精读。
- 第一阶段先做 [第 01 课 · 基础诊断](courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md)；没有通过诊断就先补基础，不必急着读论文。

## 快速开始

1. 按 [RTX 5090 本地环境](docs/rtx5090-setup.md) 配置 WSL2 / PyTorch / 推理环境。
2. 跑 `python scripts/prepare_datasets.py`，准备 Tiny Shakespeare、CIFAR-10 子集等本地小数据。
3. 打开 [课程总览](courses/README.md) 和 [学习路线](docs/learning-path.md)，按阶段前进。
4. 每门课先读课程 README 的“知识点与原理讲解”（源文件 `lecture.md`），再看 `impl/README.md`，跑 `impl/run.py`（第 01 课是 `impl/diagnostic.py`），最后读论文和官方参考代码。
5. 每门课必须完成 `real_practice` 中的真实任务或在自己的项目里做等价实验，然后把证据、命令和指标整理进项目记录，并更新 [学习进度](PROGRESS.md)。

## 路线概览

| 阶段 | 性质 | 数量 | 目标 |
|---|---|---|---|
| P0 · 基础诊断 | 必修 | 1 | 入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。 |
| L · LLM 基础 | 必修 | 6 | 语言侧从 attention 到位置编码、优化器、分布式训练和推理效率，全部是 VLM 的前置。 |
| M1 · 视觉与跨模态基础 | 必修 | 9 | 视觉自监督、稠密视觉任务、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。 |
| M2 · VLM 架构与训练 | 必修 | 5 | 从视觉指令微调到设计空间、数据配方和多任务 VLM。 |
| M3 · 数据、评测、对齐与安全 | 必修 | 4 | 能把模型做出来，也能证明它变好、变得可靠：数据过滤、评测协议、偏好对齐与安全可解释性。 |
| G · 生成模型（选修） | 选修 | 7 | 扩散、可控图像编辑、VQ/自回归、flow matching/DiT 与统一理解生成。 |
| A · 音频与语音（选修） | 选修 | 4 | 语音识别、TTS/音频生成、音频-语言模型与全模态语音对话。 |
| V · 视频（选修） | 选修 | 4 | 视频时序建模、视频生成/世界模型、长视频 token 压缩与视频 VLM。 |
| R · 检索与文档（选修） | 选修 | 3 | 检索/RAG、late interaction 与 OCR/文档理解。 |
| E · 3D、具身与 Agent（选修） | 选修 | 5 | 3D 视觉与生成、VLA、GUI Agent 和多模态工具调用，靠近真实世界的路线。 |
| T · 多模态推理（选修） | 选修 | 1 | 视觉搜索、CoT、自洽投票与测试时扩展。 |
| S · 系统与部署（选修） | 选修 | 1 | VLM 服务、KV cache、continuous batching、视觉 token 预算与部署评测。 |
| D · 领域与多语言（选修） | 选修 | 1 | 垂直领域适配、跨语言迁移、领域数据和评测。 |
| P · 综合项目（选修） | 选修 | 1 | 把数据、模型、训练、评测和部署串成可复现的端到端项目。 |
| C · 模型家族与专题案例库 | 案例库 | 23 | 宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。 |

详细阶段顺序、建议周数和每阶段出口标准见 [docs/learning-path.md](docs/learning-path.md)。

## 必做主线

1. **P0（第 01 课）**：基础诊断。数学、PyTorch、attention、优化和评测，不会的按 [docs/foundations.md](docs/foundations.md) 补；全过则跳过。
2. **L（第 02–06 课）**：Transformer → LLM 组件（Tokenizer / RMSNorm / SwiGLU / 解码）→ 位置编码 → 优化器与训练工程 → 推理效率。
3. **M1（第 07–14 课）**：ViT → 视觉自监督 → CLIP → SigLIP → 多模态融合 → BLIP / BLIP-2 → Flamingo。
4. **M2（第 15–19 课）**：LLaVA → LLaVA-1.5 → 设计空间（Prismatic / What matters）→ LLaVA-OneVision。
5. **M3（第 20–22 课）**：多模态数据 → 评测 → 对齐（DPO / RLHF / GRPO）。

主线的出口不是“读完”，而是至少完成两个可展示的实验：一个 CLIP/SigLIP 或融合机制的对照实验，一个 3B-7B VLM 的数据/微调/评测闭环。

## 选修方向

- **G 生成模型（第 26–32 课）**：DDPM/DDIM → 可控图像编辑 → VQ-VAE/离散 token → Flow Matching/DiT → Florence-2 / Show-o / Janus。
- **A 音频与语音（第 33–36 课）**：Mel/STFT → Whisper 与 wav2vec → Tacotron/TTS → CLAP/Audio LMs → Qwen2.5-Omni。
- **V 视频（第 37–40 课）**：视频时序建模 → 视频生成 → Video-LLaVA → 长视频 token 压缩。
- **R 检索与文档（第 41–43 课）**：DPR/ColBERT → ColPali → OCR-free 文档理解。
- **E 3D、具身与 Agent（第 44–48 课）**：NeRF/3DGS → DreamFusion/SDS → OpenVLA/RT-2 → GUI grounding 与 OSWorld → 多模态 Agent。
- **T 推理（第 49 课）**：V*、视觉搜索、CoT、自洽投票和测试时扩展。
- **S 系统与部署（第 50 课）**：KV cache/PagedAttention、continuous batching、视觉 token 预算与吞吐—延迟。
- **D 领域与多语言（第 51 课）**：垂直领域适配、合成多语言迁移与领域评测。
- **P 综合项目（第 52 课）**：Capstone 端到端闭环（数据、训练、评测、部署与报告）。

## 每门课的固定流程

1. 先读课程 README 的“知识点与原理讲解”（`lecture.md`）和“原始论文详解”（`paper/README.md`），能合上复述核心问题、公式与数据流。
2. 看本课 `impl/README.md`，把数据和张量流画出来。
3. 跑 `impl/run.py` 或 `impl/diagnostic.py`，对照 `impl/results.md` 复现一次。
4. 读论文和扩展论文，把公式、实现、实验三者对齐。
5. 读 `code/` 的本地参考实现，写清它和论文/实现的差异。
6. 做 `real_practice`：真实数据、基线、指标、显存/延迟、失败样例，一个都不能少。

## 参考源码、权重与论文

- 每门课 `code/` 包含官方/社区参考代码或本仓库的离线参考实现；来源、上游链接与许可见 `code/SOURCES.md`。
- 源码快照会裁剪图片、视频、PDF、权重和大体积数据文件；`weights/` 与 `paper/*.pdf` 只保存在本地。
- 本地状态和上游链接：[docs/assets.md](docs/assets.md)。
- 当前环境无法访问 GitHub 时，先用 `impl/` 的离线机制实现和 `code/SOURCES.md` 中的上游链接学习；网络恢复后运行 `python scripts/fetch_assets.py --only <slug> --code --papers` 补抓。

## 目录结构

```text
.
├── README.md                  # 总览
├── PROGRESS.md                # 分层学习进度
├── requirements.txt           # 实验依赖
├── data/                      # 本地小数据与缓存（gitignore）
├── courses/
│   ├── required/              # 必修主线（第 01–25 课）
│   │   ├── 01-basic-diagnostics/
│   │   ├── 02-llm-basics/
│   │   ├── 03-vision-multimodal/
│   │   ├── 04-vlm-training/
│   │   └── 05-data-eval-align/
│   ├── electives/             # 方向选修（第 26–52 课）
│   │   ├── 01-generation/
│   │   ├── 02-audio/
│   │   ├── 03-video/
│   │   ├── 04-retrieval-doc/
│   │   ├── 05-3d-embodied-agent/
│   │   └── 06-reasoning/
│   └── case-library/          # 案例库（第 53–75 课）
│       ├── 01-vision-backbones/
│       ├── 02-vlm-families/
│       └── 03-methods/
│   # 课程目录格式：<类型>/<NN>-<slug>/，例如 required/02-llm-basics/02-transformer/
├── docs/
│   ├── learning-path.md       # 阶段路线、周数和出口标准
│   ├── foundations.md         # P0 诊断与补课清单
│   ├── rtx5090-setup.md       # 本地环境与显存规划
│   ├── paper-reading.md       # 论文阅读方法
│   ├── projects.md            # 求职项目模板
│   ├── benchmarks.md          # 多模态评测基准
│   ├── data.md                # 数据集来源与准备
│   ├── assets.md              # 参考源码/权重/PDF 状态
│   └── sources.md             # 选题来源与版权说明
└── scripts/
    ├── course_catalog.py      # 课程主清单
    ├── course_catalog_*.py    # 基础、方法、方向课程
    ├── curriculum.py          # 分层、先后顺序和必修/选修
    ├── build_course.py        # 生成课程 README/索引/进度
    ├── asset_catalog.py       # 每课源码/权重映射
    ├── fetch_assets.py        # 克隆源码、下载 PDF 与权重
    ├── check_repo.py          # 校验目录、链接、资源与代码注释
    ├── prepare_datasets.py    # 下载/准备本地小数据
    └── check_gpu.py           # 验证 Blackwell/CUDA
```

## 相关文档

- [学习路线与阶段出口](docs/learning-path.md)
- [P0 基础诊断](docs/foundations.md)
- [RTX 5090 本地环境](docs/rtx5090-setup.md)
- [论文阅读方法](docs/paper-reading.md)
- [两个求职项目模板](docs/projects.md)
- [多模态评测基准](docs/benchmarks.md)
- [本地数据集与准备脚本](docs/data.md)
- [参考源码/权重/PDF 状态](docs/assets.md)
- [选题来源与版权说明](docs/sources.md)

## 维护

课程列表在 [`scripts/course_catalog.py`](scripts/course_catalog.py) 及 `course_catalog_*.py` 中；分层和顺序在 [`scripts/curriculum.py`](scripts/curriculum.py) 中。改完后运行：

```bash
python scripts/build_course.py
python scripts/check_repo.py
```

这会重新生成所有课程 README、课程总览和进度表；不会覆盖 `lecture.md`、`paper/README.md` 等课程源文件。

## 资源说明

资料链接均指向原始 arXiv、官方 GitHub、官方文档或公开学习仓库。选题清单参考了 [gelthin 的知乎回答](https://www.zhihu.com/question/647236586/answer/1969190944474628160)，详细说明见 [docs/sources.md](docs/sources.md)。
