# 视频时序建模：Tubelet、时空 Attention、VideoMAE · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`32`
- 阶段/性质：V · 视频（选修） / elective
- 先修：08 · 视觉自监督：对比学习与掩码建模、07 · ViT
- 主论文：**VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training**（2022）

## 1. 一句话目标

视频不是“多帧图像分类”。时间因果、运动、长短期依赖、采样 FPS 和 token 数都决定模型能不能看懂“发生了什么”。VideoMAE 的 tube masking 也是理解视频自监督和高压缩率预训练的入口。

## 2. 这节的机制实验做什么

实现 tubelet embedding、帧/时间位置编码、时空 attention 和 mask reconstruction loss；用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合对动作分类的影响，并做 mask ratio 消融。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_video_dataset`：返回视频 (N,1,T,H,W) 与方向×速度类别 (N,)。
- `sinusoidal_positions`：返回 (length,dim) 的 sin/cos 位置编码。
- `AttentionBlock`：多头自注意力 + 前馈网络，输入输出均为 (B,N,D)。
- `add_st_positions`：tokens (B,TG*P,D) 重塑为 (B,TG,P,D) 后加空间与时间位置编码。
- `FrameAverageClassifier`：逐帧 2D patch 嵌入，对时间维取平均后线性分类。
- `TemporalConvClassifier`：逐帧 2D patch 嵌入，沿时间做 1D 卷积后全局平均池化。
- `JointAttentionClassifier`：tubelet 嵌入后对全部时空 token 做联合自注意力。
- `DividedAttentionClassifier`：先按时间轴做注意力，再按空间轴做注意力（ViViT 式分解）。
- `patchify`：返回 (B,TG*P,PATCH_DIM) 的 tubelet 像素块。
- `MaskedAutoencoder`：tube masking 后只编码可见 token，解码器在完整序列上重建被 mask 的像素块。
- `masked_recon_mse`：固定 mask 随机种子，在若干 batch 上平均 masked token 重建 MSE。
- `linear_probe_accuracy`：在冻结特征上训练线性分类器，返回测试准确率。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\03-video\32-video-temporal-modeling\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 3D patch/tubelet 相比逐帧 2D patch 多了什么时间信息？
2. joint space-time attention、divided space-time attention、factorized attention 的成本有什么不同？
3. 视频 MAE 为什么需要 tube masking？随机帧和时空块 mask 有什么区别？
4. 帧采样率/帧数和时间感受野如何权衡？
5. SlowFast 的双路径分别关注什么？
6. 视频分类/检测/时序定位的指标和误差分析有什么不同？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
