"""Train the tiny Transformer on a small public-domain text subset.

Run from the repository root with:
    .venv\\Scripts\\python courses\\01-transformer\\impl\\run.py
"""

from pathlib import Path  # pathlib 提供跨平台路径操作
import torch  # 导入 PyTorch
import torch.nn.functional as F  # F 里是函数式算子，例如 cross_entropy

from core import MiniTransformerLM  # 从同目录的 core.py 导入我们的最小模型


def main() -> None:  # 把实验逻辑放进 main，避免 import 时自动执行
    torch.manual_seed(1337)  # 固定随机种子，让每次运行的初始化/采样尽量一致
    if torch.cuda.is_available():  # 是否有可用的 CUDA 设备
        torch.cuda.manual_seed_all(1337)  # 给所有 GPU 设置随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 GPU/CPU

    root = Path(__file__).resolve().parents[3]  # impl/run.py -> impl -> 01-transformer -> courses -> 仓库根目录
    text_path = root / "data" / "tinyshakespeare.txt"  # 开源文本数据的本地路径
    if not text_path.exists():  # 如果数据还没下载，给出明确命令
        raise FileNotFoundError("请先在仓库根目录下载 data/tinyshakespeare.txt")  # 数据缺失时尽早报错，避免后面读文件失败
    text = text_path.read_text(encoding="utf-8")[:80000]  # 只取前 8 万字符做可行性验证，避免训练太久

    chars = sorted(set(text))  # 字符级词表：把所有出现过的字符排序去重
    vocab_size = len(chars)  # 词表大小，也就是字符种类数
    stoi = {ch: i for i, ch in enumerate(chars)}  # 字典推导式：字符 -> 整数 id
    itos = {i: ch for i, ch in enumerate(chars)}  # 反向字典：整数 id -> 字符

    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)  # 把整段文本编码成 1D 整数张量
    split = int(0.9 * len(data))  # 前 90% 训练，后 10% 验证
    train_data = data[:split]  # 训练 split
    val_data = data[split:]  # 验证 split
    context_len = 64  # 训练/生成时看多长的上下文
    batch_size = 32  # 每个 batch 的序列条数
    train_steps = 500  # 训练步数：小数据上验证结构是否可学习即可

    def get_batch(source: torch.Tensor):  # 从一段 token 数据随机采样连续窗口
        starts = torch.randint(0, len(source) - context_len, (batch_size,))  # 随机起点；randint 返回整数张量
        x = torch.stack([source[s : s + context_len] for s in starts])  # 列表推导式取窗口，stack 拼成 (B,T)
        y = torch.stack([source[s + 1 : s + 1 + context_len] for s in starts])  # 目标窗口右移一位，做 next-token prediction
        return x.to(device), y.to(device)  # 放到和模型相同的设备

    model = MiniTransformerLM(  # 构建最小语言模型
        vocab_size=vocab_size,  # 字符词表大小
        d_model=128,  # 隐藏维度
        n_heads=4,  # 4 个头，每头 32 维
        n_layers=2,  # 堆 2 个 Transformer block
        max_seq_len=context_len,  # 最大上下文
        dropout=0.0,  # 小模型先不 dropout，便于观察拟合
    ).to(device)  # 把模型参数移动到 GPU/CPU
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)  # AdamW 优化器；paper 用 Adam，这里是教学简化
    param_count = sum(p.numel() for p in model.parameters())  # 高级语法：生成器 + sum 统计参数量，numel 是元素个数

    print(f"device={device}")  # 打印实际设备
    print(f"chars={len(text)} vocab_size={vocab_size} params={param_count:,}")  # 数据、词表、参数量
    x, y = get_batch(train_data)  # 先取一个 batch 验证 shape
    print(f"batch x={tuple(x.shape)} y={tuple(y.shape)}")  # 应看到 (32,64)
    with torch.no_grad():  # 只做前向 shape 检查，不需要梯度
        logits = model(x)  # 前向传播
    print(f"logits={tuple(logits.shape)}")  # 应为 (B,T,vocab_size)

    model.train()  # 切换到训练模式（Dropout 会生效）
    for step in range(train_steps):  # 逐 step 训练
        x, y = get_batch(train_data)  # 随机采样一个 batch
        logits = model(x)  # (B,T,V)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))  # 把所有位置拉平后算交叉熵
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度；set_to_none 更省内存
        loss.backward()  # 反向传播，计算参数梯度
        optimizer.step()  # 用 AdamW 更新参数
        if step % 50 == 0 or step == train_steps - 1:  # 周期性打印，观察 loss 是否下降
            print(f"step={step:04d} loss={loss.item():.4f}")  # loss.item() 把 0 维 tensor 转成 Python float

    model.eval()  # 切换到评估模式
    val_losses = []  # 收集若干 batch 的验证 loss
    with torch.no_grad():  # 验证阶段关闭 autograd
        for _ in range(20):  # 用 20 个随机验证 batch 估计平均 loss
            x, y = get_batch(val_data)  # 从验证集采样
            logits = model(x)  # 前向
            val_losses.append(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item())  # 记录每个 batch 的 loss
    print(f"val_loss={sum(val_losses) / len(val_losses):.4f}")  # 20 个 batch 的平均验证 loss

    prompt = "To be"  # 生成起始文本；这些字符都应在词表里
    prompt_ids = torch.tensor([[stoi[ch] for ch in prompt]], device=device, dtype=torch.long)  # (1,T) 的整数 token
    generated = model.generate(prompt_ids, max_new_tokens=240, temperature=0.8, top_k=20)  # 自回归采样 240 个字符
    print("--- sample ---")  # 分隔线
    print("".join(itos[i] for i in generated[0].tolist()))  # token id -> 字符，再拼接成字符串


if __name__ == "__main__":  # 只有直接执行脚本时才运行 main
    main()  # 开始实验
