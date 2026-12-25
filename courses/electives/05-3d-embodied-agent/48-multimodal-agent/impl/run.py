"""Train and ablate the synthetic multimodal web agent.

Run from the repository root with:
    .venv\\Scripts\\python.exe courses\\electives\\05-3d-embodied-agent\\48-multimodal-agent\\impl\\run.py
"""

from __future__ import annotations  # 延迟类型注解求值
import time  # 计时
import torch  # 导入 PyTorch 主包

from core import AgentPolicy, KEYWORDS, NUM_SLOTS, compute_bc_loss, evaluate, make_tasks  # 从同目录 core.py 导入机制组件

SEED = 2024  # 全局随机种子
N_TRAIN = 4000  # 训练任务数
N_TEST = 600  # 测试任务数
BATCH_SIZE = 128  # 每个训练 batch 的任务数
TRAIN_STEPS = 250  # 每种条件训练步数
LEARNING_RATE = 1e-3  # Adam 学习率
MAX_STEPS = 4  # 评测时单回合最多交互步数
CONDITIONS = [  # 四种条件：有无视觉、有无工具
    ("full", True, True),  # 完整 agent：有视觉、有工具
    ("no_vision", False, True),  # 去掉视觉输入
    ("no_tools", True, False),  # 去掉 search 工具
    ("no_vision_no_tools", False, False),  # 两者都去掉
]  # 结束条件列表


def train_condition(vision: bool, tools: bool, device: torch.device, train_data: dict[str, torch.Tensor], test_data: dict[str, torch.Tensor]) -> dict[str, float | None]:  # 训练一种条件并评测
    torch.manual_seed(SEED)  # 固定模型初始化随机种子
    if torch.cuda.is_available():  # 如果有 GPU
        torch.cuda.manual_seed_all(SEED)  # 同步固定 GPU 随机种子
    model = AgentPolicy().to(device)  # 新建策略网络并搬到设备
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam 优化器
    generator = torch.Generator().manual_seed(SEED)  # 固定 batch 采样顺序
    model.train()  # 训练模式
    last_parts = {"type": 0.0, "search": 0.0, "click": 0.0}  # 记录最后一次分项损失
    first_loss = 0.0  # 记录第一步总损失
    for step in range(TRAIN_STEPS):  # 逐 step 训练
        index = torch.randint(0, N_TRAIN, (BATCH_SIZE,), generator=generator)  # 随机采样任务编号
        batch = {key: value[index].to(device) for key, value in train_data.items()}  # 取出 batch 并搬到设备
        loss, parts = compute_bc_loss(model, batch, vision=vision, tools=tools)  # 计算行为克隆损失
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step == 0:  # 第一步
            first_loss = float(loss.item())  # 记录初始损失
        if step % 50 == 0 or step == TRAIN_STEPS - 1:  # 周期性打印
            print(f"    step={step:03d} loss={loss.item():.4f}")  # 输出当前损失
        last_parts = {key: float(value.item()) for key, value in parts.items()}  # 记录分项损失
    metrics = evaluate(model, test_data, vision=vision, tools=tools, device=device, max_steps=MAX_STEPS)  # 在测试集上评估
    metrics["first_loss"] = first_loss  # 附带初始损失
    metrics["type_loss"] = last_parts["type"]  # 附带最后动作类型损失
    metrics["search_loss"] = last_parts["search"]  # 附带最后搜索损失
    metrics["click_loss"] = last_parts["click"]  # 附带最后点击损失
    return metrics  # 返回该条件的指标


def format_metric(value: float | None) -> str:  # 把可空指标格式化
    if value is None:  # None 表示该条件没有发生这种动作
        return "n/a"  # 用 n/a 表示未发生
    return f"{value:.3f}"  # 普通浮点保留三位小数


def main() -> None:  # 实验入口
    started = time.perf_counter()  # 开始计时
    torch.manual_seed(SEED)  # 固定 CPU 随机种子
    if torch.cuda.is_available():  # 如果有 GPU
        torch.cuda.manual_seed_all(SEED)  # 同步 GPU 随机种子
        torch.backends.cudnn.deterministic = True  # 固定 cuDNN 算法，保证 GPU 上可复现
        torch.backends.cudnn.benchmark = False  # 关闭 cuDNN 自动调优，避免算法选择不稳定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed={SEED} torch={torch.__version__}")  # 打印运行环境
    train_data = make_tasks(N_TRAIN, seed=SEED + 1)  # 合成训练任务
    test_data = make_tasks(N_TEST, seed=SEED + 2)  # 合成测试任务
    print(f"train_tasks={N_TRAIN} keywords={len(KEYWORDS)} slots={NUM_SLOTS} tokens={tuple(train_data['tokens'].shape)} images={tuple(train_data['images'].shape)}")  # 打印训练数据形状
    print(f"test_tasks={N_TEST} tokens={tuple(test_data['tokens'].shape)} images={tuple(test_data['images'].shape)}")  # 打印测试数据形状
    probe = AgentPolicy().to(device)  # 建一个探针网络查看形状与参数量
    param_count = sum(p.numel() for p in probe.parameters())  # 统计参数量
    print(f"params={param_count:,}")  # 打印参数量
    probe_batch = {key: value[:4].to(device) for key, value in train_data.items()}  # 取 4 条任务做形状检查
    with torch.no_grad():  # 形状检查不需要梯度
        type_logits, tool_logits, click_logits = probe(probe_batch["tokens"], probe_batch["images"], torch.zeros(4, device=device), vision=True)  # 前向一次
    print(f"type_logits={tuple(type_logits.shape)} tool_logits={tuple(tool_logits.shape)} click_logits={tuple(click_logits.shape)}")  # 打印三类动作形状
    results = {}  # 保存四种条件的指标
    for name, vision, tools in CONDITIONS:  # 逐个条件训练和评测
        print(f"[{name}] vision={vision} tools={tools}")  # 打印当前条件
        results[name] = train_condition(vision, tools, device, train_data, test_data)  # 训练并评测
    print("condition            vision  tools   success  reached  tool_acc  click_acc  avg_steps")  # 表头
    for name, vision, tools in CONDITIONS:  # 逐行打印结果
        m = results[name]  # 该条件的指标
        print(f"{name:<20} {str(vision):<7} {str(tools):<7} {m['success']:.3f}    {m['reached']:.3f}    {format_metric(m['tool_acc']):<9} {format_metric(m['click_acc']):<10} {m['avg_steps']:.2f}")  # 对齐打印一行
    print(f"elapsed={time.perf_counter() - started:.1f}s")  # 打印总耗时


if __name__ == "__main__":  # 只有直接运行脚本时执行
    main()  # 启动实验
