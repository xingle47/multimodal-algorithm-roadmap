# 38 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis**

> **提示**：本课默认会线性代数和相机投影；若不会，先补 P0 的矩阵部分。3D 生成与视频生成属于后续前沿，不在主课内展开。

## 先修

07 · ViT

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

3D 视觉和 2D 多模态的语言不一样：相机、射线、体积渲染、点云和图结构决定了几何和视角。NeRF 是理解神经隐式表示的经典入口；点云和 3DGS 是另一条重要路线。3D-LLM 则把 3D 场景接到语言模型。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

2D 视觉把图像当向量或 token；3D 视觉必须先回答“相机在哪、像素对应哪条射线、点是什么、怎么渲染、怎么把 3D 场景给语言模型”。NeRF 用神经隐式场表示场景，是理解体积渲染、位置编码和可微渲染的经典入口；点云是稀疏几何的常见格式；3DGS 用显式高斯体实现实时渲染；3D-LLM 则试图把 3D 特征接入语言模型。本课不追求生成前沿，而是把几何与渲染这条主线走通。

## 2. 前置知识

- 线性代数：向量、内积、叉积、旋转矩阵、齐次坐标。
- 相机模型：内参（焦距等）、外参（c2w 旋转平移）、像素到射线。
- 光线与球/三角面求交。
- 体积渲染积分、采样、alpha 合成。
- MLP、位置编码、集合函数与置换不变性。

## 3. 核心概念与公式

相机：像素坐标经内参归一化后得到相机坐标方向 $d_{\text{cam}}$，经 c2w 旋转到世界坐标 $d_w=R\cdot d_{\text{cam}}$，射线为 $x(t)=o+t d$。NeRF 定义 $F_\Theta(x,d)=(\sigma,c)$，$\sigma$ 是体积密度，$c$ 是视图相关颜色；位置编码 $\gamma(x)=[x,\sin(2^k x),\cos(2^k x)]$（$k=0,\dots,L-1$），方向同理。沿射线采样 $t_1<\cdots<t_N$，$\delta_i=t_{i+1}-t_i$。体积渲染为：

$$
\alpha_i=1-\exp(-\sigma_i\delta_i),\qquad T_i=\prod_{j<i}(1-\alpha_j),\qquad w_i=T_i\alpha_i
$$

$$
C=\sum_i w_i c_i,\qquad \text{深度}=\sum_i w_i t_i
$$

训练时最小化渲染颜色与真值的 MSE。分层/重要性采样先用粗网络定位密度，再在重要区间加密，减少浪费。

点云：点集无序，PointNet 对每点过共享 MLP $h$，再对点维做 max/mean 池化，$f(\{p_i\})=\gamma(\mathrm{pool}_i\,h(p_i))$，因此置换不变。3DGS 用显式 3D 高斯（位置、协方差、不透明度、球谐颜色）并通过可微光栅化渲染，比 NeRF 的逐点 MLP 查询快，但显式存储更大、初始化更敏感。3D-LLM 通常把 3D 场景/点特征与位置编码转成 token，通过投影器送入 LLM。

## 4. 模型结构 / 算法流程与数据流

look_at 返回 $4\times4$ 的 c2w，列依次为 right、down、forward 和相机中心；get_rays 把像素方向旋转到世界坐标并单位化，输出 rays_o、rays_d（本课 $16\times16$、6 视角时共 1536 条）。解析球体给每条射线返回颜色与命中 mask，作为监督。NeRF 中位置编码维数为 $3+6L$；本课 pos_levels=6、dir_levels=4，主干为 Linear-ReLU-Linear-ReLU，密度头用 softplus，颜色头拼接方向编码后 sigmoid 输出 RGB。sample_along_rays 生成 $(B,N,3)$ 采样点，volume_render 输出颜色 $(B,3)$、权重、深度。render_view 还原为 $(16,16,3)$。

点云部分：make_point_clouds 生成球面/立方体表面点，形状 $(N,64,3)$；PointNetEncoder 输出 $(B,H)$，PointNetClassifier 接二分类头；FlattenClassifier 直接展平，依赖固定点顺序。

## 5. 训练目标与推理流程

NeRF 在合成解析场景上做 MSE，batch=512、200 步、Adam lr=5e-4、n_samples=48、near=1.5、far=4.5。结果 loss 从 0.1707 降到 0.0046，渲染 MSE=0.0135、PSNR=18.70dB；这是 6 个视角、低分辨率、解析球体的玩具实验。真实 NeRF 还要相机位姿、更大训练集和分层采样。点云分类用交叉熵，150 步；max/mean 池化 acc 都为 1.000，固定顺序展平为 0.505，置换误差 max 为 0（max/mean）与 4.29（flatten），验证了置换不变性在架构层的作用。

## 6. 关键设计取舍与常见误区

NeRF 隐式、连续、显存占用可忽略，但每条射线都要 query MLP，渲染慢、每个场景要重训；3DGS 显式、渲染快，但存储与工程复杂度高；点云稀疏、无序、易受遮挡和密度影响；体素规则但立方级内存；mesh 需要拓扑与纹理。位置编码提高高频表达能力，但频率与场景尺度要匹配，过高会引入噪声/混叠；只截断位置编码或只用方向会有不同影响。视图依赖颜色有助于高光，但可能把视角偏差学进几何。常见误区：相机坐标系与 OpenGL/COLMAP 的轴定义混淆；射线方向不归一化导致 $\delta$ 尺度错误；$\alpha/T$ 的下标错位；认为“NeRF 就是 3DGS”；只在 6 个视角上比较 PSNR；忽略数据集尺度、坐标归一化和相机位姿误差；3D-LLM 的 token 数可能爆炸，需要采样或压缩。

## 7. 与本课机制实验的对应

core.py 提供 look_at、get_rays、sphere_scene、positional_encoding、NeRF、sample_along_rays、volume_render、render_rays、make_camera_views、train_nerf、render_view、make_point_clouds、PointNetEncoder、PointNetClassifier、FlattenClassifier、train_point_classifier、point_accuracy、permute_point_clouds、permutation_error。run.py 打印 rays=$(1536,3)$、samples=48、nerf params=10,884、render shape=$(16,16,3)$，并比较 max/mean/flatten 的准确率与置换误差。可做的消融：去掉位置编码；去掉方向编码；关掉抖动；减少或增加采样数；换球体场景与真值颜色；把池化换成 sum。

## 8. 自测与论文阅读提示

回答：内参/外参、像素射线与 3D 点如何对应；位置编码为何有用；体密度/颜色和渲染公式；分层采样起什么作用；点云/体素/mesh/NeRF/3DGS 的存储与渲染权衡；3D-LLM 如何把 3D 特征交给 LLM；坐标系和尺度为什么是工程难点。阅读 NeRF（arXiv:2003.08934）重点看体积渲染公式、位置编码和视图依赖、分层采样；配套读 PointNet++（1706.02413）、3DGS（2308.04079）、3D-LLM（2307.12981）和 DreamFusion（2209.14988）。注意把“可微渲染”和“生成模型”分清。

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

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：37 · OCR 与文档理解：OCR-free、版面与结构化输出](../../04-retrieval-doc/37-ocr-document-understanding/README.md) · [下一站：39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy →](../39-embodied-vla/README.md)
