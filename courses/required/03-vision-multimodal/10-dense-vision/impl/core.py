"""Tiny DETR-style set prediction for the dense-vision course.

Only the detection mechanics of DETR are kept: a small CNN backbone, a
Transformer encoder-decoder with learnable object queries, bipartite matching,
and the Hungarian set loss. The math is written out so every tensor shape and
the matching step stay visible.
"""

from __future__ import annotations  # 允许类型注解延迟求值，写法更自由

import numpy as np  # 手写匈牙利算法时使用 NumPy 数组
import torch  # 导入 PyTorch 主包
import torch.nn.functional as F  # 函数式接口：交叉熵、L1 等
from torch import nn  # nn 模块：卷积、线性层、Transformer 层


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:  # 把中心-宽高格式转成左上-右下格式
    """Convert (cx, cy, w, h) boxes to (x1, y1, x2, y2)."""
    cx = boxes[..., 0]  # (...,) 中心的 x 坐标
    cy = boxes[..., 1]  # (...,) 中心的 y 坐标
    w = boxes[..., 2]  # (...,) 框宽
    h = boxes[..., 3]  # (...,) 框高
    x1 = cx - 0.5 * w  # 左边界
    y1 = cy - 0.5 * h  # 上边界
    x2 = cx + 0.5 * w  # 右边界
    y2 = cy + 0.5 * h  # 下边界
    return torch.stack([x1, y1, x2, y2], dim=-1)  # (...,4) 拼回坐标轴


def box_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:  # 两两计算 IoU
    """Pairwise IoU for two sets of (x1, y1, x2, y2) boxes."""
    a = boxes_a[:, None, :]  # (N,1,4)，为广播增加一个维度
    b = boxes_b[None, :, :]  # (1,M,4)，为广播增加一个维度
    left_top = torch.maximum(a[..., :2], b[..., :2])  # (N,M,2)，交集的左上角
    right_bottom = torch.minimum(a[..., 2:], b[..., 2:])  # (N,M,2)，交集的右下角
    wh = (right_bottom - left_top).clamp(min=0.0)  # (N,M,2)，交集宽高不能为负
    intersection = wh[..., 0] * wh[..., 1]  # (N,M)，交集面积
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0.0) * (a[..., 3] - a[..., 1]).clamp(min=0.0)  # (N,1)，A 的面积
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0.0) * (b[..., 3] - b[..., 1]).clamp(min=0.0)  # (1,M)，B 的面积
    union = area_a + area_b - intersection  # (N,M)，并集面积
    return intersection / union.clamp(min=1e-6)  # (N,M)，加 epsilon 防止除零


def generalized_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:  # 逐对计算 GIoU
    """Elementwise GIoU for two (N,4) xyxy box tensors."""
    left_top = torch.maximum(boxes_a[:, :2], boxes_b[:, :2])  # (N,2)，交集左上角
    right_bottom = torch.minimum(boxes_a[:, 2:], boxes_b[:, 2:])  # (N,2)，交集右下角
    wh = (right_bottom - left_top).clamp(min=0.0)  # (N,2)，交集宽高
    intersection = wh[:, 0] * wh[:, 1]  # (N,)，交集面积
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0.0)  # (N,)，A 面积
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0.0)  # (N,)，B 面积
    union = area_a + area_b - intersection  # (N,)，并集面积
    iou = intersection / union.clamp(min=1e-6)  # (N,)，普通 IoU
    c_left_top = torch.minimum(boxes_a[:, :2], boxes_b[:, :2])  # (N,2)，最小外接框左上角
    c_right_bottom = torch.maximum(boxes_a[:, 2:], boxes_b[:, 2:])  # (N,2)，最小外接框右下角
    c_wh = (c_right_bottom - c_left_top).clamp(min=0.0)  # (N,2)，最小外接框宽高
    c_area = c_wh[:, 0] * c_wh[:, 1]  # (N,)，最小外接框面积
    return iou - (c_area - union) / c_area.clamp(min=1e-6)  # (N,)，GIoU = IoU - 额外区域/外接框


def hungarian_match(cost: torch.Tensor) -> list[tuple[int, int]]:  # 手写匈牙利算法求最小代价二分匹配
    """Return (query, target) pairs minimizing a (Q, G) cost matrix, with Q >= G."""
    cost_np = cost.detach().cpu().numpy().astype(np.float64)  # 转到 NumPy，手写算法更直观
    num_queries, num_targets = cost_np.shape  # 读取矩阵大小
    if num_targets == 0:  # 没有 GT 时
        return []  # 直接返回空匹配
    if num_queries < num_targets:  # 查询数少于 GT 时无法让每个 GT 都得到匹配
        raise ValueError("need num_queries >= num_targets")  # 本实验不会触发，显式报错
    padded = np.zeros((num_queries, num_queries), dtype=np.float64)  # 补成方阵，多出的列是虚拟目标
    padded[:, :num_targets] = cost_np  # 真实 GT 代价放在左侧，虚拟列代价为 0
    u = np.zeros(num_queries + 1, dtype=np.float64)  # 行势函数
    v = np.zeros(num_queries + 1, dtype=np.float64)  # 列势函数
    p = np.zeros(num_queries + 1, dtype=np.int64)  # p[j] 是列 j 当前匹配的行
    way = np.zeros(num_queries + 1, dtype=np.int64)  # 记录增广路的前驱列
    for i in range(1, num_queries + 1):  # 依次把第 i 行加入匹配
        p[0] = i  # 第 0 列作为虚拟起点
        j0 = 0  # 当前处理的列
        minv = np.full(num_queries + 1, np.inf, dtype=np.float64)  # 每列到当前搜索树的最小代价
        used = np.zeros(num_queries + 1, dtype=bool)  # 标记哪些列已经在树中
        while True:  # 反复寻找增广路
            used[j0] = True  # 把当前列标记为已访问
            i0 = p[j0]  # 当前列匹配的行
            delta = np.inf  # 本轮最小松弛量
            j1 = 0  # 本轮将访问的下一列
            for j in range(1, num_queries + 1):  # 扫描所有列
                if not used[j]:  # 只看未使用的列
                    cur = padded[i0 - 1, j - 1] - u[i0] - v[j]  # 约化代价
                    if cur < minv[j]:  # 找到更小的代价
                        minv[j] = cur  # 更新最小代价
                        way[j] = j0  # 记录前驱列
                    if minv[j] < delta:  # 找到本轮最小的松弛量
                        delta = minv[j]  # 保存松弛量
                        j1 = j  # 保存对应的列
            for j in range(0, num_queries + 1):  # 更新势函数
                if used[j]:  # 树中的列
                    u[p[j]] += delta  # 行势增加
                    v[j] -= delta  # 列势减少
                else:  # 不在树中的列
                    minv[j] -= delta  # 松弛量减少
            j0 = j1  # 移到下一列
            if p[j0] == 0:  # 该列尚未匹配，增广路结束
                break  # 跳出内层循环
        while True:  # 沿增广路回溯
            j1 = way[j0]  # 取出前驱列
            p[j0] = p[j1]  # 把匹配关系前移
            j0 = j1  # 继续回溯
            if j0 == 0:  # 回到虚拟起点
                break  # 结束回溯
    pairs = []  # 保存最终匹配
    for j in range(1, num_targets + 1):  # 只返回真实 GT 列
        pairs.append((int(p[j] - 1), j - 1))  # 行下标从 0 开始，列就是 GT 下标
    return pairs  # 返回 (query_index, target_index) 列表


def pad_batch_targets(targets: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 把不等长的 GT 补成定长张量
    """Pad per-image (classes, boxes) targets to (B, Gmax) tensors plus a mask."""
    batch_size = len(targets)  # B 为 batch 大小
    max_targets = max(int(classes.numel()) for classes, _ in targets)  # 本 batch 的最大目标数
    target_classes = torch.zeros(batch_size, max_targets, dtype=torch.long, device=device)  # 形状 (B,Gmax)
    target_boxes = torch.zeros(batch_size, max_targets, 4, dtype=torch.float32, device=device)  # 形状 (B,Gmax,4)
    target_mask = torch.zeros(batch_size, max_targets, dtype=torch.bool, device=device)  # 形状 (B,Gmax)，True 表示真实目标
    for batch_index, (classes, boxes) in enumerate(targets):  # 逐图填充
        num_targets = int(classes.numel())  # G 为该图的目标数
        if num_targets == 0:  # 空图
            continue  # 跳过，mask 保持 False
        target_classes[batch_index, :num_targets] = classes.to(device)  # 写入类别
        target_boxes[batch_index, :num_targets] = boxes.to(device)  # 写入框
        target_mask[batch_index, :num_targets] = True  # 标记有效位置
    return target_classes, target_boxes, target_mask  # 返回补零后的标签与 mask


def batch_matching_cost(logits: torch.Tensor, boxes: torch.Tensor, target_classes: torch.Tensor, target_boxes: torch.Tensor, target_mask: torch.Tensor, cost_class: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0) -> torch.Tensor:  # 批量匹配代价
    """Vectorized DETR matching cost for a whole batch."""
    batch_size, num_queries = logits.shape[:2]  # batch 大小 B，query 数 Q
    num_targets = target_classes.shape[1]  # Gmax 为本 batch 的最大目标数
    probabilities = logits.softmax(dim=-1)  # 形状 (B,Q,C+1)
    expanded_classes = target_classes[:, None, :].expand(batch_size, num_queries, num_targets)  # 形状 (B,Q,Gmax)
    class_cost = -probabilities.gather(2, expanded_classes)  # 形状 (B,Q,Gmax)，GT 类别的负概率
    pred_xyxy = box_cxcywh_to_xyxy(boxes)  # 形状 (B,Q,4)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)  # 形状 (B,Gmax,4)
    expanded_pred = pred_xyxy[:, :, None, :].expand(batch_size, num_queries, num_targets, 4).reshape(-1, 4)  # 展平后的形状 (B*Q*Gmax,4)
    expanded_target = target_xyxy[:, None, :, :].expand(batch_size, num_queries, num_targets, 4).reshape(-1, 4)  # 展平后的形状 (B*Q*Gmax,4)
    giou = generalized_iou(expanded_pred, expanded_target).reshape(batch_size, num_queries, num_targets)  # 形状 (B,Q,Gmax)
    l1 = (boxes[:, :, None, :] - target_boxes[:, None, :, :]).abs().sum(dim=-1)  # 形状 (B,Q,Gmax)
    cost = cost_class * class_cost + cost_bbox * l1 + cost_giou * (1.0 - giou)  # 形状 (B,Q,Gmax)
    cost = cost.masked_fill(~target_mask[:, None, :], 1e6)  # 填充列给很大代价，防止被选中
    return cost  # 形状 (B,Q,Gmax)


def match_batch(logits: torch.Tensor, boxes: torch.Tensor, target_classes: torch.Tensor, target_boxes: torch.Tensor, target_mask: torch.Tensor, use_hungarian: bool = True, cost_class: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:  # 批量求匹配
    """Return the matched query index per target slot (Hungarian or fixed-order baseline)."""
    batch_size, num_queries = logits.shape[:2]  # batch 大小 B，query 数 Q
    num_targets = target_classes.shape[1]  # Gmax 为本 batch 的最大目标数
    device = logits.device  # 输出张量所在设备
    if not use_hungarian:  # 对照：按顺序硬配
        matched_queries = torch.arange(num_targets, device=device).unsqueeze(0).expand(batch_size, -1).clone()  # 形状 (B,Gmax) 目标 g 配 query g
        matched_mask = target_mask & (matched_queries < num_queries)  # 只保留 query 数够用的位置
        return matched_queries.clamp(max=num_queries - 1), matched_mask  # 返回配对结果
    cost = batch_matching_cost(logits, boxes, target_classes, target_boxes, target_mask, cost_class, cost_bbox, cost_giou)  # 形状 (B,Q,Gmax)
    cost_np = cost.detach().cpu().numpy()  # 一次拷回 CPU，减少同步
    matched_queries = torch.zeros(batch_size, num_targets, dtype=torch.long)  # 先在 CPU 上填，避免逐元素写 GPU
    matched_mask = torch.zeros(batch_size, num_targets, dtype=torch.bool)  # 先在 CPU 上填
    counts = target_mask.sum(dim=1).tolist()  # 每张图真实的 GT 数
    for batch_index, num_valid in enumerate(counts):  # 逐图做匈牙利匹配
        if num_valid == 0:  # 空图
            continue  # 不做匹配
        pairs = hungarian_match(torch.from_numpy(cost_np[batch_index, :, :num_valid]))  # 只对真实列求解
        for query_index, target_index in pairs:  # 填入结果
            matched_queries[batch_index, target_index] = query_index  # 第 target_index 个 GT 对应的 query
            matched_mask[batch_index, target_index] = True  # 标记有效
    return matched_queries.to(device), matched_mask.to(device)  # 一次性搬到预测所在设备


def batch_set_loss(logits: torch.Tensor, boxes: torch.Tensor, target_classes: torch.Tensor, target_boxes: torch.Tensor, target_mask: torch.Tensor, num_classes: int, no_object_weight: float = 0.1, cost_class: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0, weight_ce: float = 1.0, weight_l1: float = 5.0, weight_giou: float = 2.0) -> dict:  # 一个 decoder 层的批集合损失
    """Hungarian set loss for a whole batch and one decoder layer."""
    batch_size, num_queries = logits.shape[:2]  # batch 大小 B，query 数 Q
    device = logits.device  # 输出张量所在设备
    matched_queries, matched_mask = match_batch(logits, boxes, target_classes, target_boxes, target_mask, True, cost_class, cost_bbox, cost_giou)  # 形状 (B,Gmax)
    full_targets = torch.full((batch_size, num_queries), num_classes, dtype=torch.long, device=device)  # 默认目标全是 no-object
    if matched_mask.any():  # 有匹配时
        rows = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, target_classes.shape[1])[matched_mask]  # 配对所在的图
        full_targets[rows, matched_queries[matched_mask]] = target_classes[matched_mask]  # 给匹配 query 写入真实类别
    class_weight = torch.ones(num_classes + 1, device=device)  # 每个类的权重
    class_weight[num_classes] = no_object_weight  # no-object 类降权
    ce_loss = F.cross_entropy(logits.reshape(batch_size * num_queries, num_classes + 1), full_targets.reshape(batch_size * num_queries), weight=class_weight)  # (标量) 所有 query 一起算分类损失
    if matched_mask.any():  # 有匹配时才计算框损失
        gather_index = matched_queries.clamp(min=0).unsqueeze(-1).expand(-1, -1, 4)  # 形状 (B,Gmax,4)
        matched_boxes = boxes.gather(1, gather_index)  # 形状 (B,Gmax,4) 按匹配 query 取预测框
        l1_loss = F.l1_loss(matched_boxes[matched_mask], target_boxes[matched_mask])  # (标量) 匹配框在 cxcywh 上的 L1
        giou = generalized_iou(box_cxcywh_to_xyxy(matched_boxes[matched_mask]), box_cxcywh_to_xyxy(target_boxes[matched_mask]))  # (M,) 匹配框的 GIoU
        giou_loss = (1.0 - giou).mean()  # (标量) 匹配框的 GIoU 损失
    else:  # 没有匹配时
        l1_loss = logits.new_zeros(())  # 零 L1
        giou_loss = logits.new_zeros(())  # 零 GIoU 损失
    loss = weight_ce * ce_loss + weight_l1 * l1_loss + weight_giou * giou_loss  # 加权求和
    return {"loss": loss, "ce": ce_loss, "l1": l1_loss, "giou": giou_loss}  # 返回损失字典


def detr_set_loss(outputs: list[tuple[torch.Tensor, torch.Tensor]], targets: list[tuple[torch.Tensor, torch.Tensor]], num_classes: int, aux_weight: float = 0.5) -> tuple[torch.Tensor, dict]:  # 汇总最终层与辅助层的集合损失
    """Sum Hungarian losses over decoder layers, giving auxiliary layers weight aux_weight."""
    device = outputs[0][0].device  # 标签与预测放在同一设备
    target_classes, target_boxes, target_mask = pad_batch_targets(targets, device)  # 形状 (B,Gmax)
    num_layers = len(outputs)  # 解码器层数
    total_loss = None  # 总损失初始为空
    final_stats = {}  # 最终层统计
    for layer_index, (logits, boxes) in enumerate(outputs):  # 逐层计算损失
        result = batch_set_loss(logits, boxes, target_classes, target_boxes, target_mask, num_classes)  # 该层损失
        weight = 1.0 if layer_index == num_layers - 1 else aux_weight  # 最终层权重 1，辅助层权重 aux_weight
        total_loss = weight * result["loss"] if total_loss is None else total_loss + weight * result["loss"]  # 累加加权层损失
        if layer_index == num_layers - 1:  # 记录最终层统计
            final_stats = {"ce": result["ce"].detach(), "l1": result["l1"].detach(), "giou": result["giou"].detach(), "loss": result["loss"].detach()}  # 保留张量，打印时再取数值，减少同步
    return total_loss, final_stats  # 返回可反传的总损失和展示用统计


def evaluate_batch(logits: torch.Tensor, boxes: torch.Tensor, targets: list[tuple[torch.Tensor, torch.Tensor]], num_classes: int, iou_threshold: float = 0.5, use_hungarian: bool = True) -> dict:  # 在 batch 上计算集合检测指标
    """Compute set-detection metrics for one decoder layer over a batch."""
    target_classes, target_boxes, target_mask = pad_batch_targets(targets, logits.device)  # 形状 (B,Gmax)
    matched_queries, matched_mask = match_batch(logits.detach(), boxes.detach(), target_classes, target_boxes, target_mask, use_hungarian)  # 形状 (B,Gmax)
    num_pairs = int(matched_mask.sum().item())  # M，匹配对总数
    predicted_positive = int((logits.argmax(dim=-1) != num_classes).sum().item())  # 非 no-object 的 query 数
    total_gt = int(target_mask.sum().item())  # GT 总数
    if num_pairs == 0:  # 没有匹配对时返回全零指标
        return {"mean_iou": 0.0, "mean_l1": 0.0, "class_acc": 0.0, "precision": 0.0, "recall": 0.0, "true_positive": 0, "gt": total_gt, "predicted_positive": predicted_positive, "matched": 0}  # 空 batch 的占位结果
    rows = torch.arange(logits.shape[0], device=logits.device).unsqueeze(1).expand_as(matched_mask)[matched_mask]  # 配对所在的图
    queries = matched_queries[matched_mask]  # (M,) 配对 query 下标
    pred_boxes = boxes.detach()[rows, queries]  # (M,4) 匹配预测框
    tgt_boxes = target_boxes[matched_mask]  # (M,4) 匹配 GT 框
    pred_classes = logits.detach()[rows, queries].argmax(dim=-1)  # (M,) 匹配 query 的预测类别
    correct = pred_classes == target_classes[matched_mask]  # (M,) 类别是否正确
    iou = torch.diagonal(box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes)))  # (M,) 两两 IoU 的对角线
    l1 = (pred_boxes - tgt_boxes).abs().sum(dim=-1)  # (M,) cxcywh 上的 L1 误差
    true_positive = int(((iou >= iou_threshold) & correct).sum().item())  # 类别正确且 IoU 达标的匹配数
    return {"mean_iou": float(iou.mean().item()), "mean_l1": float(l1.mean().item()), "class_acc": float(correct.float().mean().item()), "precision": true_positive / max(predicted_positive, 1), "recall": true_positive / max(total_gt, 1), "true_positive": true_positive, "gt": total_gt, "predicted_positive": predicted_positive, "matched": num_pairs}  # 返回指标字典


class TinyBackbone(nn.Module):  # 把 32x32 图像下采样成 4x4 特征图
    """A tiny three-convolution backbone."""

    def __init__(self, out_channels: int) -> None:  # out_channels 就是 Transformer 宽度
        super().__init__()  # 初始化父类
        self.layers = nn.Sequential(  # 三层卷积，每层 stride 2，共下采样 8 倍
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 特征图从 32x32 缩小到 16x16
            nn.ReLU(inplace=True),  # 逐元素非线性
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 特征图从 16x16 缩小到 8x8
            nn.ReLU(inplace=True),  # 逐元素非线性
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1),  # 特征图从 8x8 缩小到 4x4
            nn.ReLU(inplace=True),  # 逐元素非线性
        )  # 结束 Sequential

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # 输入图像形状为 (B,3,H,W)
        return self.layers(images)  # 输出特征图形状为 (B,C,H/8,W/8)


class TinyDETR(nn.Module):  # 小型 DETR：CNN 特征 + Transformer 编解码器 + 6 个 object queries
    """DETR-style set predictor with a small CNN backbone."""

    def __init__(self, num_classes: int = 3, d_model: int = 64, nhead: int = 4, num_encoder_layers: int = 2, num_decoder_layers: int = 2, num_queries: int = 6, image_size: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.num_classes = num_classes  # 真实类别数（另加 no-object 类）
        self.num_queries = num_queries  # object query 数量
        self.backbone = TinyBackbone(d_model)  # CNN 特征提取器
        feature_size = image_size // 8  # 32 除以 8 等于 4，得到特征图边长
        self.num_tokens = feature_size * feature_size  # 4*4 = 16 个图像 token
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))  # 可学习位置编码 (1,S,C)
        nn.init.normal_(self.pos_embed, std=0.02)  # 小方差初始化
        self.encoder_layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=0.0, activation="relu", batch_first=True, norm_first=True) for _ in range(num_encoder_layers)])  # 多层编码器，每层独立参数
        self.decoder_layers = nn.ModuleList([nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=0.0, activation="relu", batch_first=True, norm_first=True) for _ in range(num_decoder_layers)])  # 多层解码器，每层独立参数
        self.query_embed = nn.Embedding(num_queries, d_model)  # 可学习的 object queries (Q,C)
        self.class_head = nn.Linear(d_model, num_classes + 1)  # 每个 query 预测 C+1 类，最后一类是 no-object
        self.box_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, 4))  # 每个 query 预测 4 个框参数

    def forward(self, images: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:  # 输入图像形状为 (B,3,H,W)
        batch_size = images.shape[0]  # B 为 batch 大小
        features = self.backbone(images)  # 特征图形状为 (B,C,F,F)
        tokens = features.flatten(2).transpose(1, 2)  # 形状为 (B,S,C)，S=F*F
        tokens = tokens + self.pos_embed  # 广播加位置编码 (1,S,C)
        for layer in self.encoder_layers:  # 逐层编码
            tokens = layer(tokens)  # 形状为 (B,S,C)
        memory = tokens  # 编码器输出作为解码器的 memory
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)  # (B,Q,C)，所有样本共享 query 参数
        outputs = []  # 收集每一层 decoder 的输出
        for layer in self.decoder_layers:  # 逐层解码
            queries = layer(queries, memory)  # (B,Q,C)，query 自注意力 + 对 memory 的交叉注意力
            logits = self.class_head(queries)  # 形状 (B,Q,C+1)
            boxes = self.box_head(queries).sigmoid()  # 形状 (B,Q,4)，归一化到 [0,1]
            outputs.append((logits, boxes))  # 保存该层输出，供辅助损失使用
        return outputs  # 列表长度等于 decoder 层数
