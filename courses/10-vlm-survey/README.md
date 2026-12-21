# 10 · VLM 入门综述

> P1 · VLM 入门　｜　原始论文：**An Introduction to Vision-Language Modeling**

> **提示**：这是综述，没有独立官方代码仓库。把它当作地图，不要当作逐行复现的论文。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [最小 PyTorch 核心实现（逐行注释）](impl/core.py)
- [可复跑实验](impl/run.py)
- [真实运行结果](impl/results.md)
- [本地官方/参考 PyTorch 源码](code)
- [源码来源、commit 与许可](code/SOURCES.md)
- [论文中英双语精读](paper/bilingual.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

先把领域地图搭起来：有哪些范式、常用任务、数据、训练目标和评测，哪些问题尚未解决。

## 原始论文

- **标题**：An Introduction to Vision-Language Modeling
- **作者**：Florian Bordes, Richard Yuanzhe Pang, Anurag Ajay, Alexander C. Li, Adrien Bardes 等（Meta 及合作机构）
- **发表**：arXiv preprint / 教程综述（2024）
- **arXiv**：[abs/2405.17247](https://arxiv.org/abs/2405.17247)
- **PDF**：[arxiv.org/pdf/2405.17247](https://arxiv.org/pdf/2405.17247)

## 官方资源

- 这个主题没有独立的官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。

## 学习仓库与补充资料

- [Hugging Face Computer Vision Course：Introduction to VLM](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro)
- [Awesome Multimodal Large Language Models（论文/模型清单）](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models)

## 读完要能回答

1. 对比式、掩码式、生成式 VLM 的训练目标分别是什么？
2. 图像-文本预训练、视觉指令微调和多模态 RLHF 的关系是什么？
3. 常见多模态评测集覆盖了哪些能力？
4. VLM 的主要局限有哪些：幻觉、数据泄漏、评测偏差、分辨率？
5. 把 CLIP、BLIP、LLaVA 放进同一条技术演进线里，你能怎么讲？

## RTX 5090 实践任务

用一页纸画一张 VLM 谱系图：CLIP → BLIP → BLIP-2 → LLaVA → Qwen/InternVL。每个节点标注架构、训练目标、数据规模和代表任务。最后挑两个节点写 150 字对比。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLaVA-1.5](../09-llava-1.5/README.md) · [下一站：Qwen-VL →](../11-qwen-vl/README.md)
