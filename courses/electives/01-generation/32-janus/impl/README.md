# Janus 最小实现：解耦视觉编码器 + 共享 Transformer

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Janus 认为“理解”和“生成”需要的视觉表征不同，因此使用两条视觉编码路径；两条路径的 token 随后进入同一个共享 Transformer。本课在 CIFAR-10 上用分类分支和重建分支验证这套结构。

## 1. 一句话理解

同一张图分别送入 understanding encoder 和 generation encoder；两路 token 拼接后由共享 Transformer 联合处理，再分别用于分类和图像重建。

## 2. 数据流

```text
图像 (B,3,32,32)
  ├─ UnderstandingEncoder → 64 semantic tokens (B,64,64)
  └─ GenerationEncoder    → 64 generation tokens (B,64,64)
                 ↓
      concat + type_embedding + pos_embedding
                 ↓
          Shared Transformer × 2  (B,128,64)
                 ├─ 前 64 token → mean pool → Linear → 10 类
                 └─ 后 64 token → GenerationDecoder → (B,3,32,32)
```

两条编码器的卷积结构不同：understanding 路径用 4×4 patch 卷积；generation 路径用两层 strided convolution。它们不共享权重。

## 3. 为什么要解耦

- 理解需要语义、类别和全局信息；
- 生成需要保留颜色、纹理、位置等可用于还原图像的细节；
- 一个视觉 encoder 同时服务两种目标存在表示冲突；
- 解耦 encoder 但保留共享 Transformer，可以在统一序列建模的同时保留不同视觉表征。

## 4. 核心函数

### 4.1 `UnderstandingEncoder`

`Conv2d(3→64, kernel=4, stride=4)`，把 32×32 图像变成 8×8 的 64 个语义 token。

### 4.2 `GenerationEncoder` / `GenerationDecoder`

- GenerationEncoder：stride-2 卷积降采样到 8×8，输出 64 个生成 token；
- GenerationDecoder：转置卷积 8×8 → 16×16 → 32×32，把生成 token 变回图像。

### 4.3 `MiniJanus`

将两路 token 拼接，加 type embedding 和 position embedding，送入两层共享 Transformer，再分到 cls head 和 generation decoder。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test；图像做了标准化。
- 模型：`MiniJanus(d_model=64, n_heads=4, n_layers=2)`，133,357 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3，`loss = cross_entropy + MSE`。
- 输出 shape 检查：`u_tokens=(2,64,64)`、`g_tokens=(2,64,64)`、`merged=(2,128,64)`、`cls=(2,10)`、`recon=(2,3,32,32)`。
- 梯度检查（第一步）：
  - 分类 loss 对共享 Transformer 参数的梯度范数：`0.101504`；
  - 重建 loss 对同一共享参数的梯度范数：`0.016581`；
  - 理解编码器参数梯度范数：`0.443567`；
  - 生成编码器参数梯度范数：`0.341467`。
- 最终：`test_acc=0.3984`，`test_mse=0.0757`，耗时 2.24s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 两条分支的 loss 都对共享 Transformer 产生了梯度，说明共享参数同时被理解和生成任务训练；
- 两个 encoder 都收到梯度，解耦结构和梯度通路成立；
- 分类 39.84% 高于随机 10%；重建 MSE 0.0757 说明生成分支确实能恢复图像；
- 这里的“生成”是连续图像 MSE 重建，不是 Janus 的离散 visual tokenizer 自回归/生成解码。

## 7. 与官方实现的差异

- 官方 Janus 使用真实理解 encoder（如 SigLIP）和生成 tokenizer（如 VQ）及大规模多模态训练；
- 本课用两个小卷积 encoder 和重建 decoder 代替真实 tokenizer；
- 共享 Transformer 仅 2 层 64 维；没有文本理解、指令生成和真实图像生成；
- 本课目标是验证双路编码 + 共享 Transformer 的梯度与形状。

本地官方代码：`courses/electives/01-generation/32-janus/code/Janus/`；项目：<https://github.com/deepseek-ai/Janus>。

## 8. 自测问题

1. Janus 为什么需要两条视觉 encoder？
2. 两路 token 为什么可以再进入同一个 Transformer？
3. type embedding 在这里作用是什么？
4. 如何验证理解和生成两路都训练了共享参数？
5. 为什么本课重建 MSE 不能代表真实图像生成质量？
6. 若换成 VQ tokenizer，generation encoder 和解码器会怎么变化？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\32-janus\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Show-o](../../31-show-o/README.md) · [下一课 Qwen2.5-Omni](../../../02-audio/36-qwen2.5-omni/README.md)。
