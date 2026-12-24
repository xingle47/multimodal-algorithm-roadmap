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
- [原始论文详解](paper/README.md)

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
- 作者：Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng
- 发表：ECCV 2020（2020）
- arXiv：<https://arxiv.org/abs/2003.08934>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only 3d-vision --papers`）

### 1. 研究背景与问题

新视角合成（novel view synthesis）的目标是：给定一组场景的多视角图像，生成从未见过的视角的图像。传统方法包括基于几何重建的 mesh/点云渲染、基于图像的光场插值、以及基于体素的表示。这些方法各有问题：mesh 需要准确的几何和纹理，点云稀疏且难以处理遮挡，体素受分辨率限制，光场插值难以处理复杂视角变化。NeRF（Neural Radiance Fields）提出用神经隐式场表示场景：用一个 MLP 把空间位置和观察方向映射为体积密度和颜色，再通过可微的体积渲染合成图像。论文要回答的是：能否用一个连续的神经表示，从少量多视角图像中学习场景，并合成高质量的新视角？如何让 MLP 表达高频细节？如何高效地沿射线采样？如何把视图依赖的颜色（如高光）建模进去？NeRF 的答案是：位置编码 + 体积渲染 + 分层采样。它把场景表示为一个连续函数 $F_\Theta(x,d)=(\sigma,c)$，其中 $x$ 是 3D 位置，$d$ 是观察方向，$\sigma$ 是体积密度，$c$ 是颜色。训练时最小化渲染图像与真实图像的差异，整个渲染过程可微，因此可以用梯度下降优化 MLP。

### 2. 核心贡献

- 提出 NeRF：用 MLP 表示场景的神经辐射场，输入 3D 位置和观察方向，输出体积密度和视图相关颜色。
- 设计可微的体积渲染公式，把沿射线的密度和颜色积分成像素颜色，使整个渲染过程可端到端训练。
- 引入位置编码（positional encoding），把坐标和方向映射到高频基函数，提升 MLP 表达高频细节的能力。
- 提出分层采样（hierarchical sampling）：先用粗网络估计密度分布，再在重要区域加密采样，提高效率。
- 在合成和真实场景上展示高质量新视角合成，并通过消融分析位置编码、视图依赖和分层采样的作用。

### 3. 方法与结构

NeRF 的核心是一个 MLP $F_\Theta$。给定相机射线 $x(t)=o+t d$，沿射线采样 $N$ 个点 $x_i$，对每个点查询 MLP 得到 $(\sigma_i,c_i)$。位置编码把 $x$ 映射为：

$$
\gamma(x) = [x, \sin(2^0 x), \cos(2^0 x), \dots, \sin(2^{L-1}x), \cos(2^{L-1}x)]
$$

方向 $d$ 也做类似编码。体积渲染把沿射线的颜色积分成像素颜色：

$$
\alpha_i = 1-\exp(-\sigma_i \delta_i), \qquad T_i = \prod_{j<i}(1-\alpha_j), \qquad w_i = T_i \alpha_i
$$

$$
C = \sum_{i=1}^{N} w_i c_i
$$

其中 $\delta_i=t_{i+1}-t_i$ 是采样间隔，$T_i$ 是透射率，$w_i$ 是权重。训练损失是渲染颜色与真实颜色的 MSE：

$$
\mathcal{L} = \sum_{r\in\mathcal{R}} \left\| C(r) - C_{\mathrm{gt}}(r) \right\|_2^2
$$

分层采样先用粗网络在 $[t_{\mathrm{near}},t_{\mathrm{far}}]$ 上均匀采样，得到密度分布，再在密度高的区域采样更多点，送入细网络。这样可以在不增加太多采样点的情况下提高渲染质量。视图依赖颜色通过把方向编码拼接到 MLP 的中间特征实现：同一个 3D 点在不同观察方向下可以有不同的颜色，从而建模高光等效果。数据流上，训练时从图像中随机采样像素，生成对应射线，沿射线采样、查询 MLP、体积渲染、计算损失并反向传播；推理时对每个像素重复渲染，生成新视角图像。NeRF 的表示是隐式的、连续的，场景存储在 MLP 参数中，不需要显式 mesh 或体素；代价是每个场景需要单独训练一个 MLP，渲染时需要大量 MLP 查询。

### 4. 数据、训练与实验设置

NeRF 的实验使用两类数据：合成场景（如 Blender 渲染的物体，包含 100 个视角）和真实场景（如 LLFF 的前向场景，每个场景约 20 到 30 张图像）。训练时从图像中采样射线，每个 batch 约 4096 条射线；使用 Adam 优化器，学习率约 $5\times 10^{-4}$，训练约 100K 到 300K 次迭代。粗网络采样约 64 个点，细网络再采样约 128 个点；位置编码的位置层数 $L=10$，方向层数 $L=4$。基线包括：基于 mesh 的重建、基于体素的方法、基于图像的光场方法、以及当时的神经渲染方法。评测指标是 PSNR、SSIM 和 LPIPS，比较新视角合成质量。论文还做了消融：去掉位置编码、去掉视图依赖、去掉分层采样、改变网络深度和宽度、改变采样点数。实验设置上，NeRF 需要已知相机位姿；合成场景的位姿由渲染器给出，真实场景的位姿由 COLMAP 等工具估计。训练和渲染都比较慢：每个场景需要数小时训练，渲染一张图像需要数秒到数十秒。论文还展示了 NeRF 在场景几何、视图依赖效果和细节重建上的定性结果。

### 5. 主要结果与证据

论文报告 NeRF 在合成和真实场景上的新视角合成质量优于当时的基线，PSNR、SSIM 和 LPIPS 都有改善。定性结果展示了 NeRF 能够重建复杂几何、细纹理、透明/半透明效果和视图依赖的高光；在真实场景中，NeRF 也能从少量图像中合成连贯的新视角。消融实验显示：位置编码对高频细节至关重要，去掉后图像明显模糊；视图依赖颜色对高光等效果有帮助；分层采样在相同采样预算下提升质量；网络深度和宽度、采样点数也会影响结果。论文还比较了不同训练图像数量和不同视角分布下的表现，说明 NeRF 对视角覆盖有一定要求。需要强调，NeRF 的“好结果”是在每个场景单独训练、相机位姿已知、训练时间较长的设置下取得的；它不是通用的 3D 生成模型，也不能直接处理动态场景。论文的贡献不仅是结果，还包括一套可复现的表示和渲染公式，使后续工作可以在其上做加速、泛化和编辑。课程 `impl/` 中的 NeRF 用解析球体和 6 个视角做 toy 实验，PSNR 和训练步数都远小于论文，不能把 toy 指标当作论文结果。

### 6. 局限与影响

NeRF 的局限包括：第一，训练和渲染慢：每个场景需要单独优化 MLP，渲染时每条射线要查询大量点，难以实时；第二，需要已知相机位姿，位姿估计误差会影响重建；第三，假设场景是静态的，难以处理动态物体、变形和光照变化；第四，表示是隐式的，难以直接编辑几何或纹理；第五，对稀疏视角、无纹理区域和复杂反射的处理仍有限。影响方面，NeRF 开创了神经辐射场这一方向，后续工作从多个角度改进：Instant-NGP 用哈希网格加速训练和渲染，mip-NeRF 处理多尺度采样，NeRF-W 处理光照变化，DreamFusion 把 NeRF 用于文本到 3D 生成，3D Gaussian Splatting 用显式高斯实现实时渲染。NeRF 也让“可微渲染”成为 3D 视觉的核心工具：通过渲染损失反传梯度，可以从图像中学习几何、材质和相机。对课程而言，NeRF 是理解体积渲染、位置编码和可微渲染的入口；它和点云、3DGS、3D-LLM 一起，构成 3D 视觉从表示到渲染再到语言接口的主线。需要区分“可微渲染”和“生成模型”：NeRF 本身是场景表示和重建方法，不是文本生成 3D 的模型。

### 7. 阅读路线与思考题

建议先读摘要和引言，理解新视角合成的问题和 NeRF 的表示；再读方法部分，写出位置编码、体积渲染和分层采样公式；然后看训练设置和消融实验，最后对照合成/真实场景的结果。阅读时把 NeRF 与点云、体素、mesh、3DGS 对照：NeRF 是隐式连续表示，3DGS 是显式高斯表示，点云是稀疏几何，mesh 需要拓扑。思考题：为什么位置编码能提升高频细节？体积渲染中的 $\alpha_i$、$T_i$、$w_i$ 分别是什么？分层采样如何减少浪费？视图依赖颜色为什么有助于高光，又可能带来什么问题？NeRF 为什么需要每个场景单独训练？它和 3DGS 的存储、渲染速度、可编辑性如何比较？把这些问题与课程 `impl/` 中的 `get_rays`、`positional_encoding`、`volume_render`、`sample_along_rays` 和 `train_nerf` 对应起来，观察射线、采样点、权重和颜色的形状变化。扩展阅读见课程 README 的“扩展论文”和“官方资源”。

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：37 · OCR 与文档理解：OCR-free、版面与结构化输出](../../04-retrieval-doc/37-ocr-document-understanding/README.md) · [下一站：39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy →](../39-embodied-vla/README.md)
