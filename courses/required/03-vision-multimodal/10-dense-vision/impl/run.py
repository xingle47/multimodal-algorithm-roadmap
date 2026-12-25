"""Train a tiny DETR-style detector on synthetic 32x32 colored rectangles.

Run from the repository root with:
    .venv\\Scripts\\python.exe courses\\required\\03-vision-multimodal\\10-dense-vision\\impl\\run.py
"""

from __future__ import annotations  # 允许类型注解延迟求值，写法更自由

import time  # 记录运行时间，验证 CPU 上的可复现性

import torch  # 导入 PyTorch

from core import TinyDETR, detr_set_loss, evaluate_batch  # 从同目录 core.py 导入实现

IMAGE_SIZE = 32  # 合成图边长（像素）
MAX_OBJECTS = 3  # 每张图最多 3 个物体
NUM_CLASSES = 3  # 红、绿、蓝三类
COLORS = torch.tensor([[1.0, 0.15, 0.15], [0.15, 1.0, 0.15], [0.15, 0.15, 1.0]])  # 三类物体的 RGB 原型色


def make_batch(batch_size: int, generator: torch.Generator) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:  # 生成合成图与集合标签
    """Generate synthetic images and targets (cx, cy, w, h normalized boxes)."""
    images = torch.zeros(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)  # (B,3,H,W) 的图像批次
    target_classes = []  # 每张图的类别
    target_boxes = []  # 每张图的框
    cell = 1.0 / 3.0  # 3x3 网格的单元边长（归一化坐标）
    for batch_index in range(batch_size):  # 逐张图生成
        num_objects = int(torch.randint(1, MAX_OBJECTS + 1, (1,), generator=generator).item())  # 随机 1~3 个物体
        cell_ids = torch.randperm(9, generator=generator)[:num_objects]  # 不重复地选网格单元
        background = 0.02 + 0.08 * float(torch.rand(1, generator=generator).item())  # 随机灰度背景
        images[batch_index].fill_(background)  # 填充背景
        classes = []  # 本图类别
        boxes = []  # 本图框
        for cell_id in cell_ids.tolist():  # 遍历选中的格子
            row = cell_id // 3  # 格子行号
            column = cell_id % 3  # 格子列号
            width = 0.16 + 0.12 * float(torch.rand(1, generator=generator).item())  # 宽 0.16~0.28
            height = 0.16 + 0.12 * float(torch.rand(1, generator=generator).item())  # 高 0.16~0.28
            max_dx = 0.5 * cell - 0.5 * width - 0.005  # 中心允许的水平偏移上限
            max_dy = 0.5 * cell - 0.5 * height - 0.005  # 中心允许的垂直偏移上限
            center_x = (column + 0.5) * cell + max_dx * (2.0 * float(torch.rand(1, generator=generator).item()) - 1.0)  # 格子内随机中心
            center_y = (row + 0.5) * cell + max_dy * (2.0 * float(torch.rand(1, generator=generator).item()) - 1.0)  # 格子内随机中心
            label = int(torch.randint(0, NUM_CLASSES, (1,), generator=generator).item())  # 随机类别
            x1 = (center_x - 0.5 * width) * IMAGE_SIZE  # 像素左坐标
            y1 = (center_y - 0.5 * height) * IMAGE_SIZE  # 像素上坐标
            x2 = (center_x + 0.5 * width) * IMAGE_SIZE  # 像素右坐标
            y2 = (center_y + 0.5 * height) * IMAGE_SIZE  # 像素下坐标
            px1 = max(0, int(round(x1)))  # 像素边界取整
            py1 = max(0, int(round(y1)))  # 像素边界取整
            px2 = min(IMAGE_SIZE, int(round(x2)))  # 像素边界取整
            py2 = min(IMAGE_SIZE, int(round(y2)))  # 像素边界取整
            images[batch_index, :, py1:py2, px1:px2] = COLORS[label][:, None, None]  # 画实心矩形
            classes.append(label)  # 记录类别
            boxes.append([center_x, center_y, width, height])  # 记录中心-宽高格式的框
        noise = 0.04 * torch.randn(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)  # 高斯噪声
        images[batch_index] = (images[batch_index] + noise).clamp(0.0, 1.0)  # 加噪并截断到 [0,1]
        target_classes.append(torch.tensor(classes, dtype=torch.long))  # (G,) 类别
        target_boxes.append(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))  # (G,4) 框
    return images, list(zip(target_classes, target_boxes))  # 返回图像和标签列表


def main() -> None:  # 主流程：训练、评估、打印指标
    seed = 1234  # 固定随机种子
    torch.manual_seed(seed)  # 固定 CPU 随机数
    if torch.cuda.is_available():  # 有 GPU 时
        torch.cuda.manual_seed_all(seed)  # 固定 GPU 随机数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    model = TinyDETR(num_classes=NUM_CLASSES, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, num_queries=6, image_size=IMAGE_SIZE).to(device)  # 创建模型
    num_parameters = sum(parameter.numel() for parameter in model.parameters())  # 统计参数量
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)  # AdamW 优化器
    train_generator = torch.Generator().manual_seed(seed + 1)  # 训练数据生成器
    batch_size = 24  # 每步合成 24 张图
    train_steps = 600  # 训练 600 步，CPU 与 GPU 上都能稳定低于 60 秒
    print(f"device={device}")  # 打印设备
    print(f"params={num_parameters:,} train_steps={train_steps} batch_size={batch_size} seed={seed}")  # 打印配置
    print("data: synthetic 32x32 RGB images, 1-3 colored rectangles, 3 classes")  # 说明数据是合成的
    start_time = time.perf_counter()  # 记录开始时间
    model.train()  # 训练模式
    for step in range(train_steps):  # 训练循环
        images, targets = make_batch(batch_size, train_generator)  # 生成一批合成数据
        images = images.to(device)  # 图像搬到设备
        targets = [(classes.to(device), boxes.to(device)) for classes, boxes in targets]  # 标签搬到设备
        outputs = model(images)  # 前向：(B,Q,C+1) 与 (B,Q,4) 的列表
        loss, stats = detr_set_loss(outputs, targets, NUM_CLASSES)  # 匈牙利匹配与集合损失
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step == 0:  # 首次迭代打印形状
            print(f"images={tuple(images.shape)} encoder_tokens={model.num_tokens} queries={model.num_queries}")  # 输入与 token 形状
            print(f"logits={tuple(outputs[-1][0].shape)} boxes={tuple(outputs[-1][1].shape)} aux_layers={len(outputs) - 1}")  # 输出形状
        if step == 0 or (step + 1) % 50 == 0:  # 每 50 步打印一次
            print(f"step={step:03d} loss={loss.item():.4f} ce={stats['ce'].item():.4f} l1={stats['l1'].item():.4f} giou={stats['giou'].item():.4f}")  # 训练损失
    train_time = time.perf_counter() - start_time  # 训练耗时
    print(f"train_elapsed={train_time:.1f}s")  # 打印训练耗时
    model.eval()  # 评估模式
    eval_generator = torch.Generator().manual_seed(seed + 2)  # 固定评估数据
    with torch.no_grad():  # 评估不需要梯度
        eval_images, eval_targets = make_batch(128, eval_generator)  # 128 张测试图
        eval_images = eval_images.to(device)  # 图像搬到设备
        eval_targets = [(classes.to(device), boxes.to(device)) for classes, boxes in eval_targets]  # 标签搬到设备
        eval_outputs = model(eval_images)  # 前向
        eval_logits, eval_boxes = eval_outputs[-1]  # 取最终解码器层
        hungarian = evaluate_batch(eval_logits, eval_boxes, eval_targets, NUM_CLASSES, use_hungarian=True)  # 匈牙利匹配指标
        fixed_order = evaluate_batch(eval_logits, eval_boxes, eval_targets, NUM_CLASSES, use_hungarian=False)  # 固定索引配对对照
    print("--- eval: Hungarian matching ---")  # 分隔线
    print(f"mean_iou={hungarian['mean_iou']:.4f} mean_l1={hungarian['mean_l1']:.4f} class_acc={hungarian['class_acc']:.4f}")  # IoU 与匹配误差
    print(f"precision@0.5={hungarian['precision']:.4f} recall@0.5={hungarian['recall']:.4f} tp={hungarian['true_positive']} gt={hungarian['gt']} pred_positive={hungarian['predicted_positive']}")  # 检测指标
    print("--- eval: index matching (baseline) ---")  # 分隔线
    print(f"mean_iou={fixed_order['mean_iou']:.4f} mean_l1={fixed_order['mean_l1']:.4f} class_acc={fixed_order['class_acc']:.4f}")  # 对照指标
    print(f"total_elapsed={time.perf_counter() - start_time:.1f}s")  # 总耗时


if __name__ == "__main__":  # 只有直接执行时才运行
    main()  # 开始实验
