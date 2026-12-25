# PaliGemma 最小实现：Prefix-LM 注意力掩码

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> PaliGemma 的结构是 SigLIP 视觉编码器 + Gemma-2B，训练目标是 prefix-LM。本课用字符 prompt、64 个图像 token 和 1 个 `[ANSWER]` token 实现 prefix-LM 的掩码逻辑。

## 1. 一句话理解

Prefix-LM 把“图像 + 提示文本”当作 prefix，prefix 内部可以双向注意；后续回答 token 只能看到 prefix 和自己的历史。本课用 1 个 `[ANSWER]` token 做 10 类分类，验证这条掩码数据流。

## 2. Prefix-LM 的注意力掩码

序列顺序：

```text
[图像 token ×64] [prompt 字符 token ×L] [ANSWER]
|<---------- prefix ---------->|   |answer|
```

允许的注意力：

- prefix 内部：任意 token 可以看任意 prefix token；
- ANSWER：可以看全部 prefix 和自己；
- prefix token：不能看 ANSWER。

用 bool `src_mask` 实现：True 表示屏蔽。K/Q 中 padding 的文本位置另用 `src_key_padding_mask` 屏蔽。

## 3. 为什么 PaliGemma 用 prefix-LM

- prefix 内部双向注意力可以让图像 token 和提示文本充分交换信息；
- 回答部分按因果生成，适合多任务输出（caption、VQA、检测框、分割 token）；
- PaliGemma 同一套结构可以 transfer 到很多下游任务。

## 4. 数据流与形状

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)              (B,64,64)
prompt (B,L)
  → char embedding               (B,L,64)
ANSWER token                     (B,1,64)
  → concat: (B,64+L+1,64)
  → 加位置编码
  → prefix-LM Transformer ×2
  → 取最后 ANSWER 输出 → Linear(64,10)
```

## 5. 核心函数

### 5.1 `MiniPaliGemma.prefix_mask`

构造 `(S,S)` bool 注意力矩阵：

- 前 `prefix_len` 行，前 `prefix_len` 列设为 False；
- 回答区间按 causal 方式逐行设置。

### 5.2 `forward`

- 图像 patch、prompt 字符 embedding、可学习 ANSWER token 拼接；
- 结合 `src_mask` 和 `src_key_padding_mask` 送入 TransformerEncoderLayer；
- 用 ANSWER 位置分类。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- prompt：`what is in this image?`（字符级，最长 32）。
- 模型：`MiniPaliGemma(d_model=64, n_heads=4, n_layers=2)`，77,962 参数。
- 训练：AdamW，lr=2e-3，batch=64，10 epochs。
- 结果：最终 `test_acc=0.3496`，`test_loss=1.8301`，耗时 16.95s；最高单轮 test accuracy 是 epoch 6 的 0.3711。
- 完整日志：[results.md](results.md)。

## 7. 如何解释结果

- prefix-LM 掩码路径能正常训练和反向传播。
- 分类准确率 34.96%，与之前的小 VLM 实验处于同一量级；该实验的目标不是刷分类精度。
- PaliGemma 的强能力来自 3B 参数、SigLIP 预训练视觉编码器、Gemma LLM 和大规模多任务数据；本课只验证 prefix-LM 注意力结构。

## 8. 与官方实现的差异

- 官方使用 SigLIP + Gemma-2B；
- 官方有 location token（4 个坐标 token）、segmentation token 和检测/分割微调；
- 本课只实现 prefix-LM 掩码、图像 token、字符 prompt 和 ANSWER 分类 token；
- 没有真实文本生成、检测框/掩码监督和大规模训练。

本地代码：`courses/case-library/02-vlm-families/69-paligemma/code/transformers-paligemma/` 和 `pytorch-paligemma/`；官方项目：<https://github.com/google-research/big_vision>。

## 9. 自测问题

1. Prefix-LM 和 causal LM 的 mask 有什么区别？
2. 为什么 prefix 内部允许双向注意力？
3. 为什么 ANSWER token 需要独立位置？
4. PaliGemma 怎样用 location token 表示检测框？
5. SigLIP 和 CLIP 的损失有什么不同？
6. 本课的 ANSWER 分类器如何推广成真正的文本生成？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\69-paligemma\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 DeepSeek-VL](../../68-deepseek-vl/README.md) · [下一课 Seed1.5-VL](../../70-seed1.5-vl/README.md)。
