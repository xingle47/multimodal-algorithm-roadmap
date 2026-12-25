# InstructBLIP 最小实现：指令感知 Q-Former + 双任务

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课把 BLIP-2 的 Q-Former 改成 InstructBLIP 的 instruction-aware 版本：query 除了看图像 token，还看指令 token；并用同一图像测试两条不同指令产生的 query 是否不同。

## 1. 一句话理解

BLIP-2 的 Q-Former 只从图像抽取信息。InstructBLIP 让指令也进入 Q-Former：query 同时 attend 图像和指令，所以同一条图像面对不同任务会产生不同的视觉 query。

## 2. 数据流

```text
图像 → PatchEmbed(4x4) → 64 个图像 token
指令 → 字符 embedding → 指令 token
可学习 query (8 个)
   → query 自注意力
   → query 看图像 token
   → query 看指令 token（屏蔽 padding）
   → FFN
   → 8 个 instruction-aware query
     → mean → 10 类 head / 2 类 head
```

## 3. 为什么需要 instruction-aware Q-Former

### 3.1 BLIP-2 的限制

BLIP-2 的 Q-Former 对所有下游任务生成同样的视觉 token；任务信息只在 LLM 端出现。Q-Former 不能按任务“有选择地看”图像。

### 3.2 InstructBLIP 的设计

InstructBLIP 让 Q-Former 的 query 读取指令，使 Q-Former 根据任务选择视觉信息（例如 VQA 需要场景，定位/检测需要空间细节）。

### 3.3 本课的实验

同一图像分别配：
- 任务 0：`what is the exact class?` → 10 类；
- 任务 1：`is this an animal or a vehicle?` → 2 类。

训练时交替两个任务，最后比较同一批图在两条指令下 query 的差异。

## 4. 核心函数

### 4.1 `InstructionAwareBlock`

含 query 自注意力、query→图像交叉注意力、query→指令交叉注意力，最后是 FFN 残差。

### 4.2 `InstructionAwareQFormer`

8 个可学习 query，经过两层 block，输出 8 个 instruction-aware 视觉 query。

### 4.3 `MiniInstructBLIP`

PatchEmbed + 指令 embedding + Q-Former + 10 类 head + 2 类 head。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniInstructBLIP(d_model=64, n_heads=4, num_queries=8, num_layers=2)`，139,724 参数。
- 训练：600 steps，每步交替任务，AdamW lr=2e-3。
- 结果：
  - 10 类准确率：`0.3633`
  - animal/vehicle 二分类准确率：`0.8320`
  - 同一批 64 张图、两条指令的 query 平均绝对差：`0.037232`
- 完整输出：[results.md](results.md)。

## 6. 如何解释结果

- `query_diff > 0` 说明指令确实改变了 Q-Former 输出的 query，不只是改变了最后分类头。
- 同一图像在两条指令下产生不同 query，符合 InstructBLIP 的 instruction-aware 设计。
- 二分类准确率 83.2% 高于 10 类；二分类本身更简单，且动物类占多数。
- 10 类准确率 36.3% 受限于小数据、小模型、字符级指令和从零训练。

## 7. 与官方实现的差异

- 官方使用 LAVIS、BLIP-2 初始化的 Q-Former、T5/Vicuna 和大规模指令数据；
- 本课用字符级指令 embedding、小型 Q-Former 和两个分类头代替生成式 LLM；
- 没有实现完整的 InstructBLIP 多任务指令调优和 LAVIS 配置系统；
- 但保留了“指令 token 参与 Q-Former”的最关键结构。

本地官方代码：`courses/case-library/03-methods/73-instructblip/code/LAVIS/`；项目：<https://github.com/salesforce/LAVIS/tree/main/projects/instructblip>。

## 8. 自测问题

1. BLIP-2 Q-Former 和 InstructBLIP Q-Former 的区别是什么？
2. 指令在 Q-Former 中通过哪一次注意力影响 query？
3. 如果去掉 instruction cross-attention，query 还会随指令变化吗？
4. 为什么同一张图不同指令应该产生不同 query？
5. 双任务实验如何证明指令确实被使用？
6. 真实的 InstructBLIP 为什么要冻结图像编码器和 LLM？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\73-instructblip\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 ImageBind](../../72-imagebind/README.md) · [下一课 Prismatic VLMs](../../../../required/04-vlm-training/19-prismatic-vlms/README.md)。
