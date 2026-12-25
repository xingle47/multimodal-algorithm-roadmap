# Capstone 最小实现运行结果

## 运行环境

- 项目：`E:\proj\llm`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- NumPy：2.4.4
- 设备：CPU（强制单线程，`torch.set_num_threads(1)`）
- 随机种子：42
- 任务：合成 4 色 4 形状场景中的“查询颜色 → 形状”分类
- 训练配置：20 epochs，batch size 64，AdamW，学习率 $3\times10^{-3}$，权重衰减 $10^{-4}$
- 数据：训练 / 验证 / 测试 = 1536 / 256 / 512；图像 $16\times16$，2×2 个 $8\times8$ 物体格子，噪声标准差 0.015
- 主模型：76,484 个可训练参数（`TinyVLM`）

## 复现命令

实际运行（Git Bash）：

```bash
PYTHONUTF8=1 .venv/Scripts/python.exe courses/electives/09-capstone/52-capstone/impl/run.py
```

在 Windows 命令行环境中也可以使用仓库约定的写法：

```text
.venv\Scripts\python.exe courses\electives\09-capstone\52-capstone\impl\run.py
```

## 实际输出

```text
device=cpu seed=42 torch=2.10.0+cu130
train=1536 val=256 test=512
image_shape=(1536, 3, 16, 16) text_shape=(1536, 2) vocab=5
train_label_counts=[376, 365, 372, 423]
[main] params=76,484
epoch=01 train_loss=1.3751 val_loss=1.2800 val_acc=0.3555
epoch=02 train_loss=1.0532 val_loss=0.7943 val_acc=0.6992
epoch=03 train_loss=0.5252 val_loss=0.3186 val_acc=0.9023
epoch=04 train_loss=0.1900 val_loss=0.0391 val_acc=1.0000
epoch=05 train_loss=0.0160 val_loss=0.0034 val_acc=1.0000
epoch=06 train_loss=0.0015 val_loss=0.0009 val_acc=1.0000
epoch=07 train_loss=0.0008 val_loss=0.0006 val_acc=1.0000
epoch=08 train_loss=0.0006 val_loss=0.0005 val_acc=1.0000
epoch=09 train_loss=0.0004 val_loss=0.0004 val_acc=1.0000
epoch=10 train_loss=0.0004 val_loss=0.0004 val_acc=1.0000
epoch=11 train_loss=0.0003 val_loss=0.0003 val_acc=1.0000
epoch=12 train_loss=0.0003 val_loss=0.0003 val_acc=1.0000
epoch=13 train_loss=0.0002 val_loss=0.0002 val_acc=1.0000
epoch=14 train_loss=0.0002 val_loss=0.0002 val_acc=1.0000
epoch=15 train_loss=0.0002 val_loss=0.0002 val_acc=1.0000
epoch=16 train_loss=0.0002 val_loss=0.0002 val_acc=1.0000
epoch=17 train_loss=0.0002 val_loss=0.0002 val_acc=1.0000
epoch=18 train_loss=0.0001 val_loss=0.0001 val_acc=1.0000
epoch=19 train_loss=0.0001 val_loss=0.0001 val_acc=1.0000
epoch=20 train_loss=0.0001 val_loss=0.0001 val_acc=1.0000
[main] best_epoch=20 test_acc=1.0000 macro_f1=1.0000 ci95=[1.0, 1.0]
[text_only] params=9,156 test_acc=0.2324 macro_f1=0.0943 best_epoch=4
[vision_only] params=38,276 test_acc=0.2539 macro_f1=0.1647 best_epoch=20
[scale 0.05] train_n=77 test_acc=0.6465 macro_f1=0.6777
[scale 0.10] train_n=153 test_acc=1.0000 macro_f1=1.0000
[scale 0.25] train_n=384 test_acc=1.0000 macro_f1=1.0000
[swap] query_acc=0.2812 image_acc=0.2188
latency_ms_per_sample=0.217 runtime_seconds=5.75
artifacts=E:\proj\llm\courses\electives\09-capstone\52-capstone\impl\artifacts
```

## 结果摘要

| 模型 | 参数量 | 测试准确率 | 宏平均 F1 |
|---|---:|---:|---:|
| `TinyVLM`（视觉 token + 文本查询 + 交叉注意力） | 76,484 | 1.0000 | 1.0000 |
| 仅文本基线 | 9,156 | 0.2324 | 0.0943 |
| 仅视觉基线 | 38,276 | 0.2539 | 0.1647 |

主模型测试集准确率和宏平均 F1 均为 1.0000，bootstrap 95% 区间为 [1.0000, 1.0000]。这个区间退化为一个点，因为 512 条测试样本全部预测正确，bootstrap 重采样无法给出更宽的区间；它只描述当前测试集的抽样波动，不代表真实世界鲁棒性。

数据规模消融：5% 训练数据（77 条，按类别分层抽取）准确率为 0.6465，10%（153 条）及更高比例为 1.0000。说明这个合成任务在 10% 数据后已经饱和，数据规模曲线只能验证流程，不能用于推断真实 VLM 的数据效率。

输入依赖检查：打乱测试集查询 token 后准确率为 0.2812，打乱测试集图像后为 0.2188，均接近 4 类任务的随机水平 0.25。这支持“模型同时使用查询和图像”的解释，但不能替代对真实分布偏移的鲁棒性评测。

## 验证了什么

- 数据生成与张量形状正确：图像 `(1536, 3, 16, 16)`、查询 `(1536, 2)`、词表大小为 5。
- 训练、验证、测试流程可运行：20 轮训练后验证集达到 1.0000，测试集只用于最终评估。
- 两个单模态基线和主模型确实不同：主模型明显高于文本/视觉单模态基线。
- 数据规模消融、输入置换检查和延迟测量都实际执行。
- 已保存可审计产物：`artifacts/config.json`、`artifacts/metrics.json`、`artifacts/predictions.jsonl`、`artifacts/report.md`。
- 全流程在 CPU 上约 5.75 秒完成，单样本延迟约 0.217 ms。

## 如何解释

这是一个刻意简化的合成多模态任务。每个场景只有四个物体、四种颜色和四种形状，颜色与形状一一对应且没有遮挡、旋转或分布偏移；小模型足以在少量数据后达到测试集上限。因此 1.0000 不能证明真实 VLM 的能力，也不能与 VILA 论文的基准结果比较。

主模型的参数量、精度和延迟都是机制实验口径。VILA 的视觉编码器是 CLIP ViT-L/14-336 的 576 个视觉 token，语言模型是 Llama-2 7B/13B，训练包含投影器初始化、交错图文预训练和视觉指令微调；本实验没有这些组件、数据或阶段。

## 复现边界与局限

- 合成数据与真实视觉数据分布差距很大；结果只证明数据流、输入交互和工程闭环成立。
- 合成任务容易饱和：准确率 1.0000 使准确率/宏 F1 无法区分 10%、25% 和 100% 数据规模，也无法评估真实模型对数据量的敏感度。
- 没有多随机种子重复；bootstrap 区间只覆盖测试集抽样不确定性，不覆盖训练初始化和数据划分带来的波动。
- 没有真实 VLM 的预训练、指令微调、文本生成、多图/视频输入、量化或服务化部署，相关结论见课程的真实任务说明。
- 训练和推理时间受机器负载、线程设置和 PyTorch 版本影响，可复现指标是准确率、参数量和确定性数据生成结果。
