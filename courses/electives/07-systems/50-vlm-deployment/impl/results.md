# PagedAttention 与 VLM 服务实验运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 解释器：PATH 上的 `python` 与项目 `.venv\Scripts\python` 均为 Python 3.13.3；两者运行输出一致
- PyTorch：`2.10.0+cu130`
- 设备：CPU（`device=cpu`）
- 随机种子：`torch.manual_seed(2023)`；分页注意力实验的 `torch.Generator` 种子为 11，调度 trace 的种子为 7
- 数据：无外部数据、无权重下载；请求与长度均为固定 seed 的合成数据
- 规模：本实验没有可训练参数。显存与计算估算采用 7B 级 GQA LLM 形状（32 层、8 个 KV 头、`head_dim=128`、FP16），`bytes_per_token=131072`；prefill 估算假设 7B 参数、32 层、32 个查询头、`head_dim=128`

## 复现命令

在仓库根目录执行：

```bash
python courses\electives\07-systems\50-vlm-deployment\impl\run.py
```

等价的规范命令（使用项目虚拟环境）：

```bash
.venv\Scripts\python courses\electives\07-systems\50-vlm-deployment\impl\run.py
```

两条命令均以 exit code 0 结束，输出逐字节一致。

## 实际输出

```text
device=cpu torch=2.10.0+cu130 seed=2023
== 1. PagedAttention block table 与数学等价性 ==
block_size=4 A_block_table=[0, 1, 4, 5] A_len=13
read_K_shape=(13, 3, 8) read_V_shape=(13, 3, 8) out_shape=(3, 1, 8)
max_abs_diff_paged_vs_dense=0.00e+00
== 2. 连续预留 vs 分页分配 ==
requests=64 actual_tokens=13616 naive_reserved=65536 paged_slots=14096
bytes_per_token=131072 naive_GiB=8.00 paged_GiB=1.72
naive_waste_ratio=0.792 paged_internal_frag=0.034
== 3. 连续批处理 vs 静态批处理 ==
requests=48 block_size=16 num_blocks=128 max_batch=8 prefill_per_step=64
policy               finished  steps throughput  avg_ttft avg_latency  peak_blocks
continuous_batching        48    265      6.823     62.90      100.56           78
static_batching            48    388      4.660    128.35      186.69           82
throughput_ratio_continuous_over_static=1.46 ttft_ratio=0.49
== 4. 视觉 token 预算、KV 显存与 prefill 计算量 ==
text_tokens=128 kv_budget_GiB=8.0 bytes_per_token=131072 model_params=7B
note: 这是解析估算，不是 GPU 实测；max_images 按固定 KV 预算计算
Qwen2-VL 224    224x224 visual=  64 total= 192 kv_MiB=   24.0 max_images=341 prefill_GFLOPs=   2707.3 relative=1.00x
Qwen2-VL 448    448x448 visual= 256 total= 384 kv_MiB=   48.0 max_images=170 prefill_GFLOPs=   5453.3 relative=2.01x
Qwen2-VL 896    896x896 visual=1024 total=1152 kv_MiB=  144.0 max_images= 56 prefill_GFLOPs=  16823.8 relative=6.21x
LLaVA-like 336  336x336 visual= 576 total= 704 kv_MiB=   88.0 max_images= 93 prefill_GFLOPs=  10115.8 relative=3.74x
```

## 验证了什么

- 实验 1 让序列 A 的 block table 变成非连续的 `[0, 1, 4, 5]`，读回 K/V 形状为 `(13, 3, 8)`，对单查询的分页注意力输出与连续存储参考结果的最大绝对差为 `0.00e+00`，验证了 block table 寻址与数学等价性。
- 实验 2 在 64 个请求、真实总长 13,616 个 token 的设置下，把连续预留的 65,536 个 token 槽位（8.00 GiB）降到分页的 14,096 个槽位（1.72 GiB）；朴素预留浪费比例为 0.792，分页块内碎片为 0.034。
- 实验 3 在同一批 48 个请求上，连续批处理用 265 步，吞吐 6.823 token/步，平均 TTFT 62.90，平均端到端延迟 100.56，峰值占用 78 块；静态批处理用 388 步，吞吐 4.660，TTFT 128.35，延迟 186.69，峰值 82 块。连续批处理的吞吐是静态的 1.46 倍，平均 TTFT 是静态的 0.49 倍。
- 实验 4 把图像分辨率从 224 提高到 896，视觉 token 从 64 增加到 1024，单请求 KV cache 从 24.0 MiB 增加到 144.0 MiB，固定 8 GiB KV 预算下的并发图片上限从 341 降到 56，prefill 估算从 2707.3 GFLOPs 增加到 16823.8 GFLOPs。该组同时说明空间合并（merge）对 token 预算的影响：336 像素、不合并时反而有 576 个视觉 token。

## 结果如何解释

**分页的正确性**：分页不是近似算法。block table 只是把逻辑位置翻译成物理槽位，K、V 的数值以及 softmax 的归一化都没有改变，所以与连续存储路径的结果应完全一致；`0.00e+00` 的误差说明在这个小规模检查中没有写入或读回错误。

**显存浪费**：朴素方案按最大长度 1024 为每个请求预留，而请求平均长度远小于 1024，因此约 79.2% 的槽位在统计上没有被真实 token 使用；分页方案只按块向上取整，每条请求最多浪费一个块，所以碎片降到 3.4%。这对应论文的核心观察：连续预分配把大量显存锁在“预留但暂时用不上”的空间里。

**调度差异**：连续批处理允许短请求在长请求结束前离开，也允许新请求在当前 batch 结束前加入，因此在相同请求 trace 下减少了长请求造成的等待和空转；本实验得到 1.46 倍吞吐和更低的 TTFT。这个倍数依赖具体的请求长度、到达率、`max_batch` 和 `prefill_per_step`，不是普适常数。

**视觉 token 预算**：在该设置中，224 配置的总 token 为 192，896 配置的总 token 为 1152，正好是 6 倍；prefill FLOPs 约为 6.21 倍，因为此长度下线性项 $2N_{\text{param}}N_{\text{tok}}$ 仍占主导，二次注意力项尚未压倒线性项。随着序列继续变长，$N_{\text{tok}}^2$ 项的相对权重会增加。并发图片数则近似按单请求 KV 字节数成反比下降。

## 局限

1. **这是 CPU 上的机制模拟，不是 GPU/vLLM 基准。** 没有 CUDA PagedAttention kernel、真实显存带宽、kernel 启动开销或分布式 worker；attention 使用 PyTorch dense 运算先 gather 后计算。因此它验证的是索引与公式，不是系统吞吐。
2. **完整系统的关键机制没有实现。** 没有引用计数与 copy-on-write、beam search/parallel sampling 的共享、抢占与 swapping/recomputation、chunked prefill、视觉编码器和视觉 token 压缩，也没有实现权重/KV 量化。第四组的 `max_images` 只按 LLM 侧 KV 预算计算，忽略了模型权重、视觉编码器、激活和性能要求；`prefill_flops` 只是解析近似，不是实测。

## 与论文数字的关系

论文报告的是真实 GPU 系统在特定模型、负载和延迟约束下的结果，例如现有系统 KV cache 的有效利用率只有 20.4%–38.2%（即约 60%–80% 浪费），以及 vLLM 在相同延迟下相对 FasterTransformer、Orca 等系统最高 2–4 倍的吞吐提升。本课的 0.792 浪费比例、0.034 块内碎片和 1.46 倍调度吞吐比来自合成 trace 与解析模型，**不能**当作论文结果的复现；两者的对照见 [原始论文详解](../paper/README.md)。

真实 GPU 实验应使用 `real_practice` 中的 vLLM + VLM 任务，报告中同时给出模型版本、硬件、精度、请求 trace、TTFT/TPOT、吞吐、显存峰值和失败样例。
