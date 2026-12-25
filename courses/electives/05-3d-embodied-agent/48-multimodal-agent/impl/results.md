# 多模态 Agent 机制实验运行结果

## 1. 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`，Python 3.13.3，PyTorch `2.10.0+cu130`
- 设备：NVIDIA GeForce RTX 5090（主运行）；CPU（8 线程）复跑
- 数据：均为 run.py 内合成，不下载数据、不访问网络
  - 训练集 4,000 个任务，测试集 600 个任务（独立随机种子生成）
  - 每个任务：1 个搜索关键词（6 选 1）、1 个目标颜色（4 选 1）、1 个目标形状（3 选 1）、4 个结果槽位
  - 视觉输入：4 个 16×16 RGB 图块，每块由颜色 + 形状渲染
- 模型：`AgentPolicy`，52,442 个参数（文本嵌入 + 图块 CNN + 类型头 + 工具头 + 点击头）
- 训练：行为克隆，250 步 Adam，batch size 128，学习率 `1e-3`，种子 `2024`
- 评测：贪心动作，单回合最多 4 步
- 条件：`full`、`no_vision`、`no_tools`、`no_vision_no_tools`
- 复现性设置：固定种子；CUDA 下设置 `torch.backends.cudnn.deterministic = True`、`torch.backends.cudnn.benchmark = False`

## 2. 复现命令

```bash
.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\48-multimodal-agent\impl\run.py
```

CPU 复跑命令：

```bash
CUDA_VISIBLE_DEVICES=-1 .venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\48-multimodal-agent\impl\run.py
```

## 3. 实际输出（CUDA）

```text
device=cuda seed=2024 torch=2.10.0+cu130
train_tasks=4000 keywords=6 slots=4 tokens=(4000, 3) images=(4000, 4, 3, 16, 16)
test_tasks=600 tokens=(600, 3) images=(600, 4, 3, 16, 16)
params=52,442
type_logits=(4, 3) tool_logits=(4, 6) click_logits=(4, 4)
[full] vision=True tools=True
    step=000 loss=5.3943
    step=050 loss=3.1481
    step=100 loss=1.6351
    step=150 loss=0.8924
    step=200 loss=0.5841
    step=249 loss=0.3810
[no_vision] vision=False tools=True
    step=000 loss=5.3947
    step=050 loss=3.2234
    step=100 loss=2.5223
    step=150 loss=2.1995
    step=200 loss=1.9289
    step=249 loss=1.7121
[no_tools] vision=True tools=False
    step=000 loss=3.5232
    step=050 loss=2.5667
    step=100 loss=1.4017
    step=150 loss=0.8340
    step=200 loss=0.5389
    step=249 loss=0.3378
[no_vision_no_tools] vision=False tools=False
    step=000 loss=3.5235
    step=050 loss=2.6711
    step=100 loss=2.4700
    step=150 loss=2.2050
    step=200 loss=1.9506
    step=249 loss=1.7293
condition            vision  tools   success  reached  tool_acc  click_acc  avg_steps
full                 True    True    1.000    1.000    1.000     1.000      2.00
no_vision            False   True    0.267    1.000    1.000     0.267      2.00
no_tools             True    False   0.000    0.000    n/a       n/a        1.00
no_vision_no_tools   False   False   0.000    0.000    n/a       n/a        1.00
elapsed=27.7s
```

## 4. CPU 复跑（节选）

同一条命令加 `CUDA_VISIBLE_DEVICES=-1`，得到 `device=cpu`。训练曲线与 CUDA 略有差异，最终指标为：

```text
device=cpu seed=2024 torch=2.10.0+cu130
train_tasks=4000 keywords=6 slots=4 tokens=(4000, 3) images=(4000, 4, 3, 16, 16)
test_tasks=600 tokens=(600, 3) images=(600, 4, 3, 16, 16)
params=52,442
...
condition            vision  tools   success  reached  tool_acc  click_acc  avg_steps
full                 True    True    1.000    1.000    1.000     1.000      2.00
no_vision            False   True    0.258    1.000    1.000     0.258      2.00
no_tools             True    False   0.000    0.000    n/a       n/a        1.00
no_vision_no_tools   False   False   0.000    0.000    n/a       n/a        1.00
elapsed=16.0s
```

两次 CPU/CUDA 复跑都在 60 秒以内，并确认了固定种子下的结果稳定（CPU 与 CPU 之间、GPU 与 GPU 之间的指标一致；CPU 与 GPU 之间因浮点实现不同，`no_vision` 为 0.258 与 0.267，均接近 1/4）。

## 5. 结果如何解释

- **形状通路正确**：指令 token 形状 `(B,3)`，图块图像 `(B,4,3,16,16)`，文本特征 `(B,64)`，图块特征 `(B,4,64)`，三类动作输出为 `(B,3)`、`(B,6)`、`(B,4)`。这说明文本编码、CNN 视觉编码、动作分解和点击打分的维度都对上了。
- **`full` 达到 1.000**：类型头在首页选择 tool、结果页选择 click；工具头学会从指令中复制关键词；点击头学会把“目标颜色/形状”和四个图块视觉特征对齐。平均 2 步（搜索 + 点击）完成。
- **`no_vision` 的点击正确率为 0.267（CPU 0.258）**：无视觉时，工具调用仍为 1.000（关键词可从文本读取），但点击头只能依赖文本特征和槽位嵌入，无法判断哪个图块是目标，接近 4 选 1 的随机水平。注意这是“目标槽位在 4 个位置中均匀随机、干扰项分别只共享颜色、只共享形状、两者都不共享”的结果，单看颜色或形状都不够。
- **`no_tools` 为 0.000**：这个合成环境里，首页只有工具调用和 stop 是合法动作，结果页只能通过正确调用 `search` 到达。没有工具时，第一步只能 stop，所以结构化地不可能成功；这验证了动作掩码和工具门控，但不能外推为“真实网页上工具永远必要”。
- **训练损失下降**：`full` 的总损失从 5.3943 降到 0.3810，`no_tools` 从 3.5232 降到 0.3378（只有两阶段点击/类型损失），说明策略确实在学习；`no_vision` 的损失降到 1.7121 后卡住，符合“缺少视觉线索”的预期。

## 6. 局限

1. 这是合成环境，不是 VisualWebArena 的复现。没有真实网站、真实截图、VLM/LLM、SoM 标注、OCR、执行式奖励和开放动作空间；指标不能与论文的 16.37% 或任何真实模型结果比较。
2. `no_tools` 的 0 由环境设计造成（缺少工具就没有进入结果页的合法路径），属于结构性消融，不能说明工具在所有网页任务中都是必需的；同样，`no_vision` 的接近随机也只说明在这个小型视觉识别任务里视觉是必要的。
3. 训练只用了行为克隆，没有评测分布偏移、长轨迹、稀疏奖励或工具返回错误；测试集与训练集同分布，600 个测试任务只够做机制验证，不足以给出带置信区间的性能估计。
4. 固定种子保证同一设备上的可复现性，但 CPU 与 GPU 的浮点实现不同，结果有细微差别；换硬件或 PyTorch 版本时以实际重跑为准。
