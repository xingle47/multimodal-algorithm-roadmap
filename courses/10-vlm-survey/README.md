# 10 · VLM 入门综述

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**An Introduction to Vision-Language Modeling**

> **提示**：这是综述，没有独立官方代码仓库。把它当作地图，不要当作逐行复现的论文。

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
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

- 这个主题没有独立官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。

## 学习仓库与补充资料

- [Hugging Face Computer Vision Course：Introduction to VLM](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro)
- [Awesome Multimodal Large Language Models（论文/模型清单）](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models)

## 读完要能回答

1. 对比式、掩码式、生成式 VLM 的训练目标分别是什么？
2. 图像-文本预训练、视觉指令微调和多模态 RLHF 的关系是什么？
3. 常见多模态评测集覆盖了哪些能力？
4. VLM 的主要局限有哪些：幻觉、数据泄漏、评测偏差、分辨率？
5. 把 CLIP、BLIP、LLaVA 放进同一条技术演进线里，你能怎么讲？

## 机制实验（本地可跑）

用一页纸画一张 VLM 谱系图：CLIP → BLIP → BLIP-2 → LLaVA → Qwen/InternVL。每个节点标注架构、训练目标、数据规模和代表任务。最后挑两个节点写 150 字对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Swin Transformer](../04-swin-transformer/README.md) · [下一站：Qwen-VL →](../11-qwen-vl/README.md)
