# 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`38`
- 阶段/性质：E · 3D、具身与 Agent（选修） / elective
- 先修：07 · ViT
- 主论文：**NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis**（2020）

## 1. 一句话目标

3D 视觉和 2D 多模态的语言不一样：相机、射线、体积渲染、点云和图结构决定了几何和视角。NeRF 是理解神经隐式表示的经典入口；点云和 3DGS 是另一条重要路线。3D-LLM 则把 3D 场景接到语言模型。

## 2. 这节的机制实验做什么

实现 NeRF 的最小核心：相机射线生成、正弦位置编码、MLP（密度+颜色）、沿射线采样和体积渲染；在一个解析球体/小场景的合成多视角数据上训练几十步并检查渲染 shape 和损失下降。再实现点云 MLP 的置换不变池化。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `look_at`：返回 4x4 矩阵，列依次是相机 right、down、forward 与世界坐标。
- `get_rays`：相机坐标下的像素方向经 c2w 旋转到世界坐标，原点为相机中心。
- `sphere_scene`：对每条射线求球面交点，返回颜色和命中 mask，作为 NeRF 的合成监督。
- `positional_encoding`：把坐标映射到多频 sin/cos，帮助 MLP 表达高频几何。
- `NeRF`：位置编码 -> 密度与特征，拼接方向编码后输出 RGB。
- `sample_along_rays`：分层均匀采样，训练时加抖动。
- `volume_render`：alpha = 1-exp(-sigma*delta)，T_i = prod_{j<i}(1-alpha_j)，颜色为权重加权和。
- `render_rays`：内部完成采样、MLP 与体积渲染。
- `make_camera_views`：在半径 radius 的圆周上放置相机，返回每视角的 rays_o、rays_d 和解析颜色。
- `train_nerf`：在合成射线颜色上做 MSE 回归，统计 loss 下降。
- `render_view`：返回 (H,W,3) 的 RGB 图像。
- `make_point_clouds`：一半球面点、一半立方体表面点，标签 0/1。
- `PointNetEncoder`：共享 MLP 处理每个点，再对点维度做 max/mean 池化。
- `PointNetClassifier`：PointNetEncoder + 线性分类头。
- `FlattenClassifier`：直接展平点云，不能处理点的置换。
- `train_point_classifier`：逐点/展平模型都用交叉熵训练。
- `point_accuracy`：返回正确率。
- `permute_point_clouds`：每个样本独立打乱点维度。
- `permutation_error`：比较原顺序与置换顺序的编码最大差异。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\38-3d-vision\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 相机内参/外参、像素射线和 3D 点是怎样对应的？
2. NeRF 为什么需要较长的正弦位置编码？体密度和颜色的体积渲染公式是什么？
3. 分层/重要性采样、位置编码和视图依赖颜色各自起什么作用？
4. 点云、体素、mesh、NeRF、3DGS 在存储和渲染速度上怎么比较？
5. 3D 场景如何转成语言模型可读的 token？3D-LLM 的 3D 位置/特征如何进入 LLM？
6. 3D 数据集的坐标系、尺度和相机表示为什么是工程难点？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
