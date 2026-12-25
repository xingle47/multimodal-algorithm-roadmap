# PagedAttention 与 VLM 服务最小机制实现

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课不是复刻 vLLM 的全部工程，而是在 CPU 上实现 PagedAttention 与连续批处理最核心的一小块：**block table 管理的分页 KV cache、注意力数值等价、调度模拟，以及视觉 token 预算的解析估算**。

## 1. 一句话理解

把每个请求的 KV cache 切成固定大小的块，用 block table 把逻辑位置映射到不连续的物理槽位；调度器每个迭代动态增删请求，再对比分页/连续预留、连续/静态批处理以及不同图像分辨率下的显存和计算量。

## 2. 论文/方法是什么

原始论文 *Efficient Memory Management for Large Language Model Serving with PagedAttention*（SOSP 2023）研究 LLM 服务的显存管理。它指出：自回归推理的 KV cache 随序列长度增长，而输出长度事先未知；现有系统按最大长度预分配连续显存，造成大量内部碎片、外部碎片和预留浪费，限制了能同时处理的请求数（batch size），进而限制吞吐。

论文提出的 PagedAttention 借用操作系统虚拟内存分页的思想：把 KV cache 划成固定大小的块，每个序列维护 block table，把逻辑块映射到任意物理块；注意力 kernel 按块读取 K、V。因为分页不改变注意力的数学计算，模型精度不变；但显存浪费被限制在每条序列的最后一个块，物理块还可以被多个序列共享。论文在此基础上实现 vLLM，结合迭代级调度（continuous batching）、引用计数与 copy-on-write、抢占和重算，报告在相同延迟下相对 FasterTransformer 和 Orca 的吞吐提升。

本课保留三个核心思想：

1. **分页 KV cache**：逻辑 token 位置通过 block table 映射到物理块，块不需要连续。
2. **连续批处理**：调度发生在迭代（step）级别，完成的请求离开，符合显存条件的新请求加入。
3. **视觉 token 预算**：对 VLM 而言，图像分辨率和空间合并决定视觉 token 数，从而决定 KV 显存、并发图片数与 prefill 计算量。

## 3. 为什么这样设计

### 3.1 为什么不能直接按最大长度预留

LLM 服务不知道请求最终会生成多少 token，也不知道一条请求何时结束。若每个请求按最大长度 $L_{\max}$ 预留连续显存，短请求会长期占着大量永不使用的槽位；不同请求预留大小不同，请求结束后的空洞还会形成外部碎片。实现上虽然简单，但在并发高时会把本来可以给新请求的显存锁死。连续存储还让多个样本共享 prompt 的 KV 变得困难。

### 3.2 为什么要分页

分页把分配单位从“整条序列”降为“固定大小的块”。块大小 $B$ 固定后，外部碎片消失了；内部碎片最多是每条序列最后一个未填满的块。按需分配意味着 prompt 只申请实际需要的块，decode 每跨过一个块边界才再申请；请求结束后块被回收。块表允许逻辑连续的 token 分散在物理显存任意位置，为共享（copy-on-write）和更灵活的批处理提供了基础。

### 3.3 为什么连续批处理能提高吞吐

静态批处理把一批请求放在一起，等批内最长的请求完成才换下一批，短请求必须等待长请求，batch 内还会出现填充和空转。连续批处理在每次迭代后重新组批：完成的请求立即离开，新请求在显存允许时立即加入。这样 GPU 上同时工作的请求更多，批次平均利用率更高，短请求也不用等整批结束。代价是调度逻辑更复杂，显存不足时还要处理抢占、换出和重算。

### 3.4 为什么 VLM 需要视觉 token 预算

只看语言模型，序列长度由文本 prompt 决定；对 VLM，图像经 patch 切分和投影后也会变成 token。若图像分辨率为 $H \times W$、patch 边长为 $P$、空间合并倍率为 $m$，视觉 token 数为

$$
N_{\text{vis}} = \left\lceil \frac{\lceil H/P \rceil \lceil W/P \rceil}{m^2} \right\rceil.
$$

视觉 token 既会增加 KV cache，也会增加 prefill 计算量。高分辨率能保留更多细节，却会成倍消耗 token 预算。因此部署 VLM 不能只问“模型能不能读这张图”，还要问“在这个分辨率和并发数下，KV 显存和延迟预算是多少”。

### 3.5 为什么本课不实现量化与真实 kernel

本课的目标是**机制级验证**：分页映射是否正确、显存浪费如何变化、调度差异有多大、视觉 token 如何换算成资源。用 PyTorch 张量模拟 KV 存储、用 dense attention 先 gather 再计算，就能验证 block table 的数学等价性，避免引入 CUDA 和 GPU 依赖。量化、PagedAttention CUDA kernel、引用计数与 copy-on-write 属于真实系统实现，在 [impl/README.md](README.md) 与 `real_practice` 中讨论，而不是在这个 toy 里伪造。

## 4. 数据流与张量形状

设：

- $L$：层数；$H_{\text{kv}}$：KV 头数；$D$：每个头的维度；$b$：每个元素的字节数；
- $B$：block size；$N_{\text{blocks}}$：物理块总数；$S = N_{\text{blocks}} B$：总槽位数；
- $N_{\text{tok}}$：请求的 token 数（prompt + 已生成）。

物理 KV 存储形状：

```text
storage: (L, 2, S, H_kv, D)
         层  K/V 槽位  KV头  头维度
```

`2` 表示 K 和 V 各一份。读回一个序列时，按 block table 取槽位，再变成：

```text
K/V: (N_tok, H_kv, D) -> transpose -> (H_kv, N_tok, D)
query: (H_kv, n_q, D)
scores: (H_kv, n_q, N_tok)
out: (H_kv, n_q, D)
```

在调度实验中，每个请求由 `Request(req_id, arrival, prompt_len, max_new_tokens)` 描述；模拟器维护 `_SeqState`（已占块数、剩余 prefill token 数、已生成数、TTFT），每一步推进 prefill 或 decode，记录 `Completion`。视觉预算实验不创建真实图像，而是用图像分辨率、patch 大小和 merge 大小计算 token 数，再用 `bytes_per_token` 和 FLOPs 公式做解析估算。

## 5. 核心函数（是什么 / 为什么 / 怎么做）

### 5.1 `CacheConfig.bytes_per_token`

- **是什么**：返回每个 token 在所有层上的 K+V 字节数。
- **为什么**：KV 显存和并发上限先由“每 token 多少字节”决定，必须先把这个基础量算对。
- **怎么做**：`per_layer = 2 * num_kv_heads * head_dim * dtype_bytes`，再乘 `num_layers`；注意因子 `2` 来自 K 和 V。

### 5.2 `PagedKVCache.allocate` / `ensure_capacity`

- **是什么**：为新序列申请初始物理块；在序列增长越过块边界时补块。
- **为什么**：分页的核心是“按需分配”，不能为未来最大长度一次性预留。
- **怎么做**：`math.ceil(num_tokens / block_size)` 计算所需块数；从 `free_blocks` 取块，建立或追加 `block_tables[seq_id]`；块不够时抛出错误。

### 5.3 `PagedKVCache._slots`

- **是什么**：把逻辑 token 位置区间映射成物理槽位张量。
- **为什么**：这是分页寻址的关键，后面的写入和读取都依赖它。
- **怎么做**：对 `positions` 做整除得到逻辑块号、取模得到块内偏移，再用 `table[block_idx] * block_size + offset` 得到物理槽位。

### 5.4 `PagedKVCache.write` / `read`

- **是什么**：按物理槽位写入或读出全部层的 K、V。
- **为什么**：验证同一个序列可跨多个非连续块读写，且逻辑顺序不丢。
- **怎么做**：`write` 先确保容量，再对每一层用高级索引 `storage[layer, 0, slots] = keys[layer]` 写入 K，V 同理；`read` 取出某层全部槽位的 K/V，形状为 `(N_tok, H_kv, D)`。

### 5.5 `paged_attention`

- **是什么**：在分页缓存上计算一次注意力。
- **为什么**：要验证“先按 block table gather，再做注意力”与连续存储路径数值一致。
- **怎么做**：`read` 得到 K、V，转置成 `(H, N_tok, D)`；用 `query @ K^T / sqrt(D)` 得到分数，softmax 后乘 V。这里用 dense 运算模拟 kernel，不实现 CUDA 的分块并行。

### 5.6 `compare_allocation`

- **是什么**：汇总连续预留与分页分配的 token 占用和浪费比例。
- **为什么**：量化“按最大长度预留”和“按块分配”的差别。
- **怎么做**：实际 token 为 `sum(lengths)`；连续方案为 `len(lengths) * max_len`；分页方案为 `sum(ceil(n / B) * B)`；分别计算浪费比例和字节数。

### 5.7 `continuous_batching` / `static_batching`

- **是什么**：两个离散时间调度模拟器。
- **为什么**：在相同请求 trace 和显存预算下比较两种组批方式。
- **怎么做**：`continuous_batching` 在每个 step 中接入已到达且显存足够的请求、推进 prefill、对 decode 序列尝试扩展块、完成时归还块并记录 TTFT/延迟；`static_batching` 按 `max_batch` 分批，等整批最长请求结束才换下一批，按整批最大 prefill 步数和最大生成长度计算时间。

### 5.8 `visual_token_count` / `prefill_flops` / `max_concurrent_images`

- **是什么**：图像 token 数与资源估算的三个辅助函数。
- **为什么**：把 VLM 的图像输入转换成 KV 显存、并发数和 prefill 计算量。
- **怎么做**：`visual_token_count` 按 patch 数与空间合并倍率计算；`prefill_flops` 用“线性层 + 注意力二次项”的粗略公式；`max_concurrent_images` 用固定 KV 预算除以单请求字节数并向下取整。三者都只做解析估算，不含视觉编码器。

## 6. 实验设置与真实结果

**运行环境**：项目 `E:\proj\llm`，`.venv` 虚拟环境，Python 3.13.3，PyTorch `2.10.0+cu130`，设备 CPU；`torch.manual_seed(2023)`，分页注意力实验的生成器种子为 11，调度 trace 的种子为 7。

**复现命令**：

```bash
.venv\Scripts\python courses\electives\07-systems\50-vlm-deployment\impl\run.py
```

**配置与结果**（完整 stdout 见 [results.md](results.md)）：

| 实验 | 配置 | 关键结果 |
|---|---|---|
| 1. 分页注意力等价性 | `block_size=4`, 2 层, 3 个 KV 头, `head_dim=8`, 24 个块；A 先占 6 个 token，B 占 8 个，A 再扩展到 13 | A 的 block table `[0, 1, 4, 5]`；读回 `(13, 3, 8)`；分页与 dense 的最大绝对差 `0.00e+00` |
| 2. 连续预留 vs 分页 | 64 个请求，长度 `16 + (i*37) % 400`，`max_len=1024`，7B 级 GQA KV 形状 | 实际 13,616 token；连续预留 65,536 token（8.00 GiB），分页 14,096 槽位（1.72 GiB）；浪费比例 0.792 vs 块内碎片 0.034 |
| 3. 连续 vs 静态批处理 | 48 个请求，prompt 32–192，生成 8–64，到达 0–95；`block_size=16`，`num_blocks=128`，`max_batch=8`，prefill 64 token/step | 连续：265 步，吞吐 6.823 token/步，TTFT 62.90，延迟 100.56，峰值 78 块；静态：388 步，吞吐 4.660，TTFT 128.35，延迟 186.69，峰值 82 块；吞吐比 1.46，TTFT 比 0.49 |
| 4. 视觉 token 与资源 | 7B 级 LLM（32 层、32 个查询头、8 个 KV 头、`head_dim=128`），`text_tokens=128`，KV 预算 8 GiB | 224：64 个视觉 token，KV 24.0 MiB，最多 341 张图，prefill 2707.3 GFLOPs；448：256，48.0 MiB，170，5453.3；896：1024，144.0 MiB，56，16823.8；336（不合并）：576，88.0 MiB，93，10115.8 |

这些结果是**机制验证**，不是 GPU benchmark。第一组验证块表映射和数学等价性；第二组展示分页减少浪费；第三组展示连续批处理在特定 trace 下的吞吐和 TTFT 优势；第四组展示视觉 token 预算对 KV 和 prefill 的放大效应。它们都依赖合成 trace 和解析公式，不能与论文在真实 GPU 上的 2–4 倍吞吐或生产环境中的绝对延迟直接比较。

## 7. 与原论文/完整实现的差异

| 项目 | 原论文 / vLLM | 本实现 |
|---|---|---|
| KV 存储 | GPU 显存中的真实 K/V 张量 | 用 `torch.zeros` 的 float32 张量模拟；`dtype_bytes` 只用于字节记账 |
| 分页 | block table + block engine + PagedAttention CUDA kernel | block table + 物理槽位；dense attention 先 gather 再计算 |
| 显存共享 | 引用计数、copy-on-write、sequence group、共享前缀 | 未实现；每个序列独占自己的块 |
| 调度 | 迭代级调度、FCFS、抢占、CPU swapping、recomputation | 简化的 step 模拟；无抢占、无 swap、无重算 |
| 视觉编码器 | 原论文不涉及 | 只估算视觉 token、KV 和 prefill FLOPs，不含 ViT/projector |
| 量化 | 原论文不涉及（后续 vLLM 等系统支持） | 未实现，只在正文与真实实践中讨论 |
| 运行时 | 真实 GPU kernel、分布式 worker | 单进程 CPU、固定 seed，可复现 |

本实现的好处是能在几秒内验证核心索引与调度逻辑；不足是它无法反映 CUDA kernel 的真实吞吐、内存带宽、抢占代价和视觉编码成本。真实实现应参考 vLLM 的 block manager、scheduler 和 attention backend，并按 [课程 README](../README.md) 中的真实任务进行 GPU 实验。

## 8. 自测问题

1. 对 `CacheConfig(block_size=16, num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2)`，`bytes_per_token` 是多少？为什么不是用查询头数 32？
2. 在实验 1 中，A 的 block table 为什么是 `[0, 1, 4, 5]` 而不是 `[0, 1, 2, 3]`？`_slots` 如何得到非连续槽位？
3. 分页方案的 `paged_internal_frag=0.034` 来自哪里？如果 block size 从 16 改为 64，它通常会变大还是变小？为什么？
4. 实验 3 的连续批处理为什么用 265 步、静态批处理用 388 步？哪些请求在静态批处理里被拖住了？如果把 `max_batch` 调大，结果会如何变化？
5. 视觉 token 从 224 的 64 个增加到 896 的 1024 个时，为什么 prefill GFLOPs 只增加约 6.2 倍，而不是 16 倍？什么时候二次项会变得更主导？
6. 如果实验 4 的 KV 预算从 8 GiB 减到 4 GiB，`max_images` 会怎样变化？这个数忽略了哪些成本？
7. 为什么本课用 dense attention 而不是直接写 CUDA kernel？这种简化验证了什么、又丢失了什么？
8. 请列出把本课机制用到真实 VLM 服务前必须补齐的三项系统能力，并说明原因。

## 9. 运行命令

```bash
.venv\Scripts\python courses\electives\07-systems\50-vlm-deployment\impl\run.py
```

也可以直接查看已记录的 [results.md](results.md)。本目录的 `core.py` 和 `run.py` 每个非空代码行都有中文行尾注释（独立 docstring 除外），从仓库根目录运行即可复现。

## 10. 代码阅读提示

- `@dataclass(frozen=True)` 用来组织不可变配置；`dataclass` 的普通形式用于可变的序列状态。
- `_slots` 中的 `//` 和 `%` 是分页寻址的核心：逻辑位置先除块大小得到逻辑块号，再取模得到块内偏移。
- `storage[layer, 0, slots] = keys[layer]` 是 PyTorch 的高级索引赋值，左侧用物理槽位张量选择位置，右侧是该层全部 token 的 K。
- `torch.Generator().manual_seed(...)` 固定随机张量；`torch.manual_seed(2023)` 固定全局随机性。
- `run.py` 在 `main` 开头用 `sys.stdout.reconfigure` 把标准输出设为 UTF-8，避免 Windows 默认 GBK 控制台把中文标题显示成乱码；该调用只在支持 `reconfigure` 时执行。
