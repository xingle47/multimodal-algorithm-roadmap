# 语音合成最小实现运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`，复用宿主机已验证的 CUDA PyTorch
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备：标准命令自动选择 CUDA；另用 `CUDA_VISIBLE_DEVICES=-1` 做 CPU 复核
- seed：1337（模型初始化、dropout 与数据生成器种子）
- 数据：完全合成的音素序列与 toy 频谱帧；12 个音素原型、8 维频谱、每个音素固定 2 帧、最大长度 16，不下载任何外部数据
- 模型：`TinyAttentionTTS`，121,330 个参数
- 配置：`train_steps=300, batch_size=32, lr=0.002, dropout=0.1`，评测 256 条合成样本

## 复现命令

```bash
# 标准命令：自动选择设备（本机为 CUDA）
.venv\Scripts\python.exe courses\electives\02-audio\34-speech-audio-generation\impl\run.py

# CPU 复核
CUDA_VISIBLE_DEVICES=-1 .venv\Scripts\python.exe courses\electives\02-audio\34-speech-audio-generation\impl\run.py
```

## 标准命令（自动选择 CUDA）的实际输出

```text
device=cuda seed=1337 params=121,330
task=toy_phoneme_to_spectrum n_phonemes=12 n_mels=8 frames_per_step=2 max_len=16
train_steps=300 batch_size=32 lr=0.002 dropout=0.1
src=(32, 16) target=(32, 16, 2, 8) lengths=(32,) teacher_inputs=(32, 16, 8)
step=0000 total=0.6087 frame_l1=0.2471 stop_bce=0.7231
step=0099 total=0.2727 frame_l1=0.1699 stop_bce=0.2057
step=0199 total=0.1621 frame_l1=0.0853 stop_bce=0.1537
step=0299 total=0.0836 frame_l1=0.0547 stop_bce=0.0578
eval src=(256, 16) target=(256, 16, 2, 8) tf_frames=(256, 16, 2, 8) ar_frames=(256, 16, 2, 8)
sample_true_steps=11 sample_pred_steps=11
sample_attention_argmax=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
--- evaluation ---
zero_baseline_mse=0.0673
teacher_forced_mse=0.0048 teacher_forced_mae=0.0461
autoregressive_mse=0.0068 autoregressive_mae=0.0524
alignment_accuracy=0.9473
stop_prob_at_last=0.5723 length_mae=0.6016 exact_length=0.7109
elapsed_s=30.88
```

## CPU 复核实际输出

```text
device=cpu seed=1337 params=121,330
task=toy_phoneme_to_spectrum n_phonemes=12 n_mels=8 frames_per_step=2 max_len=16
train_steps=300 batch_size=32 lr=0.002 dropout=0.1
src=(32, 16) target=(32, 16, 2, 8) lengths=(32,) teacher_inputs=(32, 16, 8)
step=0000 total=0.6086 frame_l1=0.2471 stop_bce=0.7230
step=0099 total=0.2706 frame_l1=0.1695 stop_bce=0.2022
step=0199 total=0.1441 frame_l1=0.0783 stop_bce=0.1314
step=0299 total=0.0623 frame_l1=0.0486 stop_bce=0.0275
eval src=(256, 16) target=(256, 16, 2, 8) tf_frames=(256, 16, 2, 8) ar_frames=(256, 16, 2, 8)
sample_true_steps=11 sample_pred_steps=11
sample_attention_argmax=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
--- evaluation ---
zero_baseline_mse=0.0673
teacher_forced_mse=0.0039 teacher_forced_mae=0.0434
autoregressive_mse=0.0047 autoregressive_mae=0.0459
alignment_accuracy=0.9734
stop_prob_at_last=0.7675 length_mae=0.1211 exact_length=0.8945
elapsed_s=32.98
```

## 结果如何解释

- **张量流是通的**：`src=(32,16)` 进入编码器，`target=(32,16,2,8)` 与 `teacher_inputs=(32,16,8)` 对齐，模型输出同样形状的 `tf_frames` 和 `ar_frames`；注意力权重在每个解码步给出 16 个源位置上的分布。
- **教师强制与自回归的差距**：标准 CUDA 运行中教师强制 MSE 为 0.0048，自回归为 0.0068，后者约高 42%；CPU 复核为 0.0039 对 0.0047。两者都远低于预测全零的基线 0.0673。自回归误差更高符合曝光偏差的机制：训练时每一步看到真实帧，推理时看到自己的预测，误差会沿时间累积。但差距不大，说明这个 toy 任务相对简单，模型在 300 步后已能学到大部分映射。
- **注意力对齐**：教师强制下的硬对齐准确率在 0.947–0.973；样本的注意力最大位置是 `[0,1,...,10]`，说明注意力大体按音素顺序移动。这里的“对齐准确率”把第 $t$ 个解码步应关注第 $t$ 个音素当作理想情况，是本 toy 数据的定义，不是真实 Tacotron 的训练指标。
- **停止头**：标准 CUDA 运行中 `stop_prob_at_last=0.5723`、`length_mae=0.6016`、`exact_length=0.7109`，说明停止头尚未完全收敛；CPU 复核的结果更好。停止头只是本实验的附加观察项，主要比较对象仍是帧级重建与生成误差。
- **设备差异**：CUDA 与 CPU 在同一 seed 下指标不同，原因是 dropout 的随机数流、浮点运算顺序和设备实现不同；两者都使用固定的数据生成器与评测生成器种子。同一设备上重跑可以复现该设备的数值趋势，但不要期望跨设备逐位一致。

## 与论文结果的关系

这不是 Tacotron 的语音结果。实验只验证机制：小序列到序列模型能否在合成数据上学习音素到多帧频谱的映射、注意力是否向下一个音素移动、教师强制与自回归的误差关系，以及停止头如何训练。它没有真实梅尔频谱、没有 80 带输入、没有 CBHG/后处理网络、没有 Griffin-Lim 或神经声码器，因此 MSE 只在 toy 特征空间内有意义，不能与论文的 MOS 或真实语音指标比较。

## 局限

1. 合成数据的映射过于简单、确定性强，且没有音频噪声与说话人变化，教师强制与自回归的差距可能被低估；真实 TTS 中曝光偏差、停止错误和长序列漂移通常更明显。
2. 停止头只训练 300 步，标准运行中的长度预测仍不稳定；这正好说明“重建误差低”不等于“能可靠结束生成”。
3. 每个音素固定 2 帧，没有真实的时长变化，也没有对注意力单调性做强约束；因此该实验不覆盖变长对齐和跳帧问题。
