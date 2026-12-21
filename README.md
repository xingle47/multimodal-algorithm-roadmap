# 多模态算法学习路线（VLM）

面向多模态 / 视觉语言算法岗的学习仓库。前置 P0 已跳过，直接从 P1 开始。

> 适合有后端工程经验、数学和机器学习基础需要边做边补的人。目标不是“看完所有论文”，而是能读论文、跑模型、做评测、做微调，并把它部署成能讲清楚的项目。

本机硬件：**RTX 5090 32GB**。所有实践任务按单卡显存设计。

## 快速开始

1. 按 [RTX 5090 本地环境](docs/rtx5090-setup.md) 配好 WSL2 / PyTorch / 推理环境；本仓库的 `.venv` 已建立，创建方式见文档。
2. 运行 `.venv\Scripts\python scripts\prepare_datasets.py` 准备 Tiny Shakespeare 和 CIFAR-10 子集。
3. 打开 [课程总览](courses/README.md)，先走主线；每课的简易实现从 `impl/README.md` 开始。
4. 每课按 README 的“读完要能回答”和“RTX 5090 实践任务”执行，笔记写进该课的 `notes.md`。
5. 在 [学习进度](PROGRESS.md) 记录完成情况。

## 参考源码、权重与论文

- 每课 `code/` 已纳入 Git，包含官方或高星 PyTorch 参考源码；来源、commit 与许可同时见各课 `code/SOURCES.md`。
- 为控制仓库体积，源码快照裁剪了图片、视频、PDF、权重和大体积数据文件；第10课为综述，使用 CLIP 作为代表性高星参考实现。
- `weights/` 和 `paper/*.pdf` 仍只保存在本地，不进入 Git。官方无 PyTorch 仓库时，清单会标注原因并改用高 star 的 PyTorch 复刻。
- 本地状态和上游链接：[docs/assets.md](docs/assets.md)。

## 课程地图

### P1 · 基础

[Transformer](courses/01-transformer/README.md) · [ResNet](courses/02-resnet/README.md) · [ViT](courses/03-vit/README.md) · [Swin Transformer](courses/04-swin-transformer/README.md)

### P1 · 跨模态基础

[CLIP](courses/05-clip/README.md) · [BLIP](courses/06-blip/README.md) · [BLIP-2](courses/07-blip-2/README.md)

### P1 · VLM 入门

[LLaVA](courses/08-llava/README.md) · [LLaVA-1.5](courses/09-llava-1.5/README.md) · [VLM 入门综述](courses/10-vlm-survey/README.md)

### P1 · VLM 家族（扩展阅读）

[Qwen-VL](courses/11-qwen-vl/README.md) · [Qwen2-VL](courses/12-qwen2-vl/README.md) · [Qwen2.5-VL](courses/13-qwen2.5-vl/README.md) · [Qwen3-VL](courses/14-qwen3-vl/README.md) · [InternVL](courses/15-internvl/README.md) · [InternVL 1.5](courses/16-internvl-1.5/README.md) · [InternVL 2.5](courses/17-internvl-2.5/README.md) · [InternVL3](courses/18-internvl3/README.md) · [InternVL 3.5](courses/19-internvl-3.5/README.md) · [GLM-4.1V / GLM-4.5V](courses/20-glm-4.1v-4.5v/README.md) · [MiniCPM-V](courses/21-minicpm-v/README.md) · [MiniCPM-V 4.5](courses/22-minicpm-v-4.5/README.md) · [DeepSeek-VL](courses/23-deepseek-vl/README.md) · [PaliGemma](courses/24-paligemma/README.md) · [Seed1.5-VL](courses/25-seed1.5-vl/README.md) · [Kimi-VL](courses/26-kimi-vl/README.md)

### P2 · 架构与对齐

[Flamingo](courses/27-flamingo/README.md) · [SigLIP](courses/28-siglip/README.md) · [ImageBind](courses/29-imagebind/README.md) · [InstructBLIP](courses/30-instructblip/README.md)

### P2 · 设计与训练配方

[Prismatic VLMs](courses/31-prismatic-vlms/README.md) · [What Matters When Building VLMs](courses/32-what-matters-vlm/README.md) · [Cambrian-1](courses/33-cambrian-1/README.md) · [LLaVA-OneVision](courses/34-llava-onevision/README.md) · [Molmo & PixMo](courses/35-molmo/README.md)

### P2 · 统一与全模态

[Florence-2](courses/36-florence-2/README.md) · [Show-o](courses/37-show-o/README.md) · [Janus](courses/38-janus/README.md) · [Qwen2.5-Omni](courses/39-qwen2.5-omni/README.md)

### P2 · 检索与视频

[ColPali](courses/40-colpali/README.md) · [Video-LLaVA](courses/41-video-llava/README.md)

## 推荐阅读顺序

**主线**：Transformer → ResNet → ViT → CLIP → LLaVA → LLaVA-1.5 → VLM 综述。

**穿插**：Swin、BLIP、BLIP-2。Swin 放在 ViT 后；BLIP 系列放在 CLIP 后、LLaVA 前。

**扩展**：Qwen、InternVL、GLM、MiniCPM、DeepSeek、PaliGemma、Seed、Kimi。先挑 2-3 个家族精读，其他泛读。

**进阶**：P2 的 15 篇按“设计空间 → 架构 → 统一/全模态 → 检索/视频”阅读。建议先读 Prismatic、What matters、Cambrian-1 建立设计判断，再读 Flamingo、Show-o、Janus、ColPali。

**评测基准**：MMMU、MathVista、HallusionBench、MMBench、POPE 的用途和官方仓库见 [`docs/benchmarks.md`](docs/benchmarks.md)。

## 每课的固定流程

1. 先看本课 `impl/README.md` 和 `impl/core.py`：理解最小 PyTorch 核心模块、张量形状和数据流。
2. 运行 `impl/run.py`，对照 `impl/results.md` 看实际输出、loss/指标和可复现命令。
3. 看 `paper/bilingual.md` 和论文 PDF：把实现映射回论文方法、实验和局限。
4. 再读 `code/` 里的官方/参考 PyTorch 源码，在 `notes.md` 写下实现差异和可迁移点。

## 目录结构

```text
.
├── README.md                  # 总览
├── PROGRESS.md                # 学习进度
├── requirements.txt           # 实验依赖清单（venv 复用系统 CUDA PyTorch）
├── data/                      # 本地开源数据集与缓存（gitignore）
├── courses/
│   └── <topic>/
│       ├── README.md
│       ├── notes.md
│       ├── impl/              # 手写简易 PyTorch 实现、原理、实验与结果
│       ├── paper/             # 论文 PDF（本地）与中英双语精读
│       ├── code/              # 官方/参考 PyTorch 源码（已纳入 Git；大资产裁剪）
│       └── weights/           # 可用权重（本地，gitignore）
├── docs/
│   ├── rtx5090-setup.md       # 本地环境与显存规划
│   ├── paper-reading.md       # 论文阅读方法
│   ├── projects.md            # 用于求职的两个项目模板
│   ├── github-setup.md        # 本地仓库推送到 GitHub
│   ├── benchmarks.md          # MMMU/MathVista/HallusionBench 等评测基准
│   ├── paper-bilingual-policy.md # 论文原文与中英对照策略
│   ├── data.md                # 本地数据集来源与准备脚本
│   ├── assets.md              # 参考源码/权重/PDF 状态
│   └── sources.md             # 选题来源与版权说明
└── scripts/
    ├── course_catalog.py      # 课程元数据（改这里）
    ├── build_course.py        # 生成 README/索引/进度表
    ├── asset_catalog.py       # 每课源码/权重映射
    ├── fetch_assets.py        # 克隆源码、下载 PDF 与权重
    ├── generate_bilingual.py  # 生成 paper/bilingual.md（中英对照）
    ├── check_repo.py          # 验证课程文件、链接、注释和双语材料
    ├── prepare_datasets.py   # 下载/准备本地小数据集
    └── check_gpu.py           # 验证 Blackwell/CUDA
```

## 相关文档

- [RTX 5090 本地环境](docs/rtx5090-setup.md)
- [论文阅读方法](docs/paper-reading.md)
- [两个求职项目模板](docs/projects.md)
- [GitHub 建库与推送](docs/github-setup.md)
- [多模态评测基准](docs/benchmarks.md)
- [论文原文与中英对照策略](docs/paper-bilingual-policy.md)
- [本地数据集与准备脚本](docs/data.md)
- [参考源码/权重/PDF 状态](docs/assets.md)
- [选题来源与版权说明](docs/sources.md)

## 维护

课程列表在 [`scripts/course_catalog.py`](scripts/course_catalog.py) 中。改完后运行：

```bash
python scripts/build_course.py
```

这会重新生成所有课程 README、课程总览和进度表；不会覆盖已有的 `notes.md` 个人笔记。

## 资源说明

资料链接均指向原始 arXiv、官方 GitHub、官方文档或公开学习仓库。选题清单参考了 [gelthin 的知乎回答](https://www.zhihu.com/question/647236586/answer/1969190944474628160)，详细说明见 [docs/sources.md](docs/sources.md)。
