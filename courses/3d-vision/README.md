# E1 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis**

> **提示**：本课默认会线性代数和相机投影；若不会，先补 P0 的矩阵部分。3D 生成与视频生成属于后续前沿，不在主课内展开。

## 先修

03 · ViT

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

3D 视觉和 2D 多模态的语言不一样：相机、射线、体积渲染、点云和图结构决定了几何和视角。NeRF 是理解神经隐式表示的经典入口；点云和 3DGS 是另一条重要路线。3D-LLM 则把 3D 场景接到语言模型。

## 原始论文

- **标题**：NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
- **作者**：Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng
- **发表**：ECCV 2020（2020）
- **arXiv**：[abs/2003.08934](https://arxiv.org/abs/2003.08934)
- **PDF**：[arxiv.org/pdf/2003.08934](https://arxiv.org/pdf/2003.08934)

## 扩展论文

- [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space (1706.02413)](https://arxiv.org/abs/1706.02413)
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering (2308.04079)](https://arxiv.org/abs/2308.04079)
- [3D-LLM: Injecting the 3D World into Large Language Models (2307.12981)](https://arxiv.org/abs/2307.12981)
- [DreamFusion: Text-to-3D using 2D Diffusion (2209.14988)](https://arxiv.org/abs/2209.14988)

## 官方资源

- [NeRF 原论文](https://arxiv.org/abs/2003.08934)
- [nerf-pytorch（PyTorch 复现）](https://github.com/yenchenlin/nerf-pytorch)
- [3D Gaussian Splatting 官方仓库](https://github.com/graphdeco-inria/gaussian-splatting)

## 学习仓库与补充资料

- [PointNet++ 官方仓库](https://github.com/charlesq34/pointnet2)
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d)
- [NeRF 项目页](https://www.matthewtancik.com/nerf)

## 读完要能回答

1. 相机内参/外参、像素射线和 3D 点是怎样对应的？
2. NeRF 为什么需要较长的正弦位置编码？体密度和颜色的体积渲染公式是什么？
3. 分层/重要性采样、位置编码和视图依赖颜色各自起什么作用？
4. 点云、体素、mesh、NeRF、3DGS 在存储和渲染速度上怎么比较？
5. 3D 场景如何转成语言模型可读的 token？3D-LLM 的 3D 位置/特征如何进入 LLM？
6. 3D 数据集的坐标系、尺度和相机表示为什么是工程难点？

## 机制实验（本地可跑）

实现 NeRF 的最小核心：相机射线生成、正弦位置编码、MLP（密度+颜色）、沿射线采样和体积渲染；在一个解析球体/小场景的合成多视角数据上训练几十步并检查渲染 shape 和损失下降。再实现点云 MLP 的置换不变池化。

## 真实任务（作品集）

用 nerf-pytorch 在小型合成场景（如 Lego/Blender tiny 采样）训练一个低分辨率 NeRF；或用 3DGS viewer 加载一个公开场景，记录训练时间、PSNR、显存和渲染 FPS。3D-LLM 可选做推理演示，不做完整训练。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：OCR 与文档理解：OCR-free、版面与结构化输出](../ocr-document-understanding/README.md) · [下一站：具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy →](../embodied-vla/README.md)
