# RTX 5090 本地环境

本仓库默认你有 **RTX 5090 32GB**。5090 是 Blackwell 架构（compute capability 12.0 / sm_120），最重要的坑是：**旧版 PyTorch/CUDA 轮子不认识它，表面装上了，实际会报 no kernel image 或直接不可用**。

## 项目 venv

本仓库的 `.venv` 用下面的方式创建：

```powershell
python -m venv --system-site-packages .venv
```

这样做的原因是：本机全局环境已经验证过 `torch 2.10.0+cu130`、`torchvision 0.25.0+cu130` 和 RTX 5090；`--system-site-packages` 直接复用这套 CUDA 轮子，避免在项目里再下载一份约 3GB 的 PyTorch。项目自己的额外依赖安装到 `.venv`，不会污染全局环境。

如果以后需要完全隔离的环境，可以新建一个独立 venv，并参照仓库的 `requirements.txt` 自行安装；本仓库实验都用 `.venv\Scripts\python.exe` 运行。

## 推荐布局

- **Windows 主机 + WSL2（Ubuntu 22.04/24.04）**：训练、微调和 vLLM/SGLang 都以 WSL2 为主。
- **Windows 原生**：只做轻量调试、看模型、跑小脚本可以；完整推理服务和训练环境优先放 WSL2。
- Windows 上安装 NVIDIA 驱动，**不要在 WSL 内再装一遍 Linux 驱动**。WSL 只需要能识别到 GPU。
- 驱动版本要能支持 Blackwell；本机已装 621.01，先确认 `nvidia-smi` 正常。

为什么偏向 WSL2：vLLM、SGLang、FlashAttention 以及很多训练脚本默认按 Linux 写，Windows 原生环境经常在编译/依赖上浪费时间。

## 环境安装原则

1. 新建独立环境，不要往系统 Python 里装包。
2. 按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 选择支持 Blackwell 的稳定版，选 **CUDA 12.8 或更新**的 wheel。
3. **不要用默认的 CPU wheel**。安装后必须能通过 `scripts/check_gpu.py`。
4. 能用预编译 wheel 就不要自己从源码编译 CUDA 扩展；5090 上编译失败通常是工具链版本问题，不是模型问题。
5. 安装 `transformers`、`accelerate`、`peft`、`datasets`、`Pillow` 等常规库即可开始。
6. QLoRA 需要 `bitsandbytes`；安装后在 WSL2 下验证 4-bit 加载。
7. vLLM 等推理框架放 WSL2；以官方安装说明为准，确认所用版本支持 Blackwell。若报 sm_120 相关错误，先检查版本和 CUDA 轮子，不要先改模型代码。

## 最小验证

建议在 WSL2 里激活环境后运行：

```bash
python scripts/check_gpu.py
```

脚本会打印 PyTorch 版本、CUDA 版本、GPU 名称、compute capability，并做一次 bf16 matmul。预期：

- `torch.cuda.is_available()` 为 `True`
- `torch.cuda.get_device_capability(0)` 为 `(12, 0)`
- bf16 matmul 不报错

如果显示 `False` 或没有 CUDA 版本，优先排查：

- 装成了 CPU 版 PyTorch
- CUDA 轮子不支持 sm_120
- WSL 没有拿到 GPU（先确认 `nvidia-smi` 在 WSL 内也正常）

## 32GB 显存怎么用

以下是大致的工程直觉，实际以模型、上下文、图像分辨率和 batch size 为准：

| 任务 | 5090 32GB 上的建议 | 备注 |
|---|---|---|
| 2B-8B 推理（bf16） | 可行 | 7B 权重约 14GB，剩余显存留给视觉编码器、KV cache 和激活 |
| 2B-8B QLoRA | 推荐 | 4-bit 基座 + LoRA，适合课程项目和微调实验 |
| 7B 全量微调 | 不建议直接做 | 优化器状态、激活和长上下文很容易 OOM；需极限优化或换方法 |
| 32B 4-bit 推理 | 有条件可行 | 长上下文、多图/视频和高分辨率会迅速吃满显存 |
| 72B 级模型 | 本地不现实 | 用云端 GPU 或 API 做对照 |

### 本课程的策略

- **主线实验**：2B-8B 级 VLM，QLoRA 微调，小批量评测。
- **推理服务**：优先量化模型，结合 vLLM/SGLang；不要一开始就追求最大模型。
- **对照实验**：固定评测集、量化策略和上下文长度，再比较模型，不要只比较生成结果“看起来怎么样”。
- **记录指标**：质量（准确率/F1/人工抽查）、显存峰值、首 token 延迟、p95 延迟和吞吐。换模型不记录这些，就没有工程结论。

## 模型下载与缓存

- Hugging Face 和 ModelScope 都可以；国内网络可优先用 ModelScope 或可用的镜像源。
- 模型缓存会很大，建议显式设置缓存目录到有空间的盘，例如 WSL 中的 `/mnt/e/hf-cache`。
- 不要把 `.safetensors`、`.bin`、`.gguf` 等权重提交到 Git。仓库的 `.gitignore` 已预留常见模型文件规则。
- 下载后先检查 license、模型卡和输入格式，再用于实验。

## 推理服务的安全和习惯

- 本地开发只监听 `127.0.0.1`，不要直接暴露公网；如果必须开放，至少要加认证和访问控制。
- 先用小模型/低上下文跑通，再扩大；OOM 时按“上下文长度 → 图像分辨率/帧数 → batch → 模型大小”的顺序排查。
- 所有实验都写下：模型名、版本/commit、量化方式、提示词模板、图像处理参数、GPU 型号、批量、耗时。否则结果不可复现。

## 参考工具

- PyTorch 安装：<https://pytorch.org/get-started/locally/>
- Hugging Face Transformers 文档：<https://huggingface.co/docs/transformers/>
- vLLM：<https://github.com/vllm-project/vllm>
- LLaMA-Factory：<https://github.com/hiyouga/LLaMA-Factory>
- ModelScope：<https://modelscope.cn/>
