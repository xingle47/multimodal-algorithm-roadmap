# Florence-2 最小实现：任务 prompt token + 统一 seq2seq 头

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Florence-2 用一个 seq2seq 模型和文本任务 prompt 处理 caption、检测、分割、OCR 等任务。本课在 CIFAR-10 上实现最小任务 token 路由：同一个 decoder 根据 `<CLS>` / `<DESC>` 输出不同长度的 token 序列。

## 1. 一句话理解

不是为每个任务单独接一个分类头，而是把“任务”也编码成 token：decoder 的输入只给任务 token，随后自回归生成对应任务的输出序列。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEncoder(4x4) → 64 个视觉 token (B,64,D)
  → TransformerDecoder cross-attention memory
任务 token
  ├─ <CLS>  → 生成 [class_word, EOS]
  └─ <DESC> → 生成 [group_word, class_word, EOS]
→ 统一词表输出头
```

本课用词级 token 表示 10 个类别（4..13）、animal/vehicle 两个 group token（14/15）以及 `<CLS>`/`<DESC>` 任务 token。

## 3. 为什么用统一 seq2seq 头

- caption、检测框、OCR 等任务都可以表示成 token 序列，只是任务 prompt 和输出格式不同；
- 一个 decoder 共享视觉表示和语言生成能力，避免为每个任务造专用头；
- 任务切换由输入序列的 task token 完成，而不是由外部开关切换网络分支。

## 4. 核心函数

### 4.1 `PatchEncoder`

4×4 卷积 patch embedding，得到 64 个视觉 token，作为 decoder 的 cross-attention memory。

### 4.2 `MiniFlorence2`

- `token_embedding`：任务 token、输出 token 共用；
- `TransformerDecoder`：2 层，因果 `tgt_mask` 保证自回归；
- `generate`：从任务 token 开始贪心生成固定步数。

### 4.3 `make_task_batch`

- `<CLS>`：decoder 输入 `[CLS, class]`，目标 `[class, EOS]`；
- `<DESC>`：decoder 输入 `[DESC, group, class]`，目标 `[group, class, EOS]`。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniFlorence2(vocab_size=16, d_model=64, n_heads=4, max_len=8)`，106,448 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3，交替训练两个任务。
- 评估：
  - `class_acc`：`<CLS>` 第一生成 token 是否为正确类 token；
  - `class_seq`：是否生成 `[class, EOS]`；
  - `desc_pair`：`<DESC>` 是否生成 `[correct_group, correct_class]`；
  - `desc_seq`：是否完整生成 `[group, class, EOS]`。

| 指标 | 结果 |
|---|---:|
| class_acc | 0.3203 |
| class_seq | 0.3203 |
| desc_pair | 0.3340 |
| desc_seq | 0.3340 |

- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 同一个 decoder 在 `<CLS>` 和 `<DESC>` 两种任务 token 下产生不同长度和结构的序列，说明任务切换有效。
- desc 的首个 token 预测 group（2 类），相对更容易；class token 仍是 10 类难点。
- 训练到第 8 个 epoch 任务仍在小模型和 2048 张 CIFAR 子集上拟合，准确率有限。
- 词级描述 `[group, class]` 是结构化描述，不是自然语言句子。

## 7. 与官方实现的差异

- Florence-2 使用大规模视觉 backbone、统一 seq2seq、任务 prompt 和完整 caption/box/OCR 词表；
- 本课用小型 PatchEncoder、词级输出 token 和 16 词表；
- 没有检测框坐标、分割 mask、OCR 字符和多任务真实数据；
- 任务序列长度和词级描述均为教学简化。

本地官方实现：`courses/electives/01-generation/26-florence-2/code/transformers-florence2/`。官方文档：<https://huggingface.co/docs/transformers/en/model_doc/florence2>。

## 8. 自测问题

1. 任务 token 如何替代多个任务专用头？
2. Florence-2 的统一输出序列如何编码检测框或分割？
3. 因果 `tgt_mask` 为什么必要？
4. decoder 的 cross-attention 在图像和任务序列中分别看什么？
5. 本课 `[group, class]` 描述与自然语言 caption 有什么区别？
6. 如果词表扩大，任务切换会遇到什么新问题？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\26-florence-2\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Molmo & PixMo](../../../../case-library/03-methods/64-molmo/README.md) · [下一课 Show-o](../../27-show-o/README.md)。
