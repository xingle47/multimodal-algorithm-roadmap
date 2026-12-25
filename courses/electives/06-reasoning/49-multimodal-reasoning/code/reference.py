# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""合成高分辨率计数/定位任务上的简化视觉搜索：注意力选裁剪 + 检测投票。"""
from __future__ import annotations  # 延迟类型注解求值
import math  # 计算欧氏距离
import random  # 场景物体位置采样
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 图像池化

SCENE_SIZE = 64  # 合成图像边长
CROP_SIZE = 32  # 每次观察的裁剪边长
OBS_GRID = 16  # 观察器看到的低分辨率网格边长
THRESHOLD = 0.45  # 池化后判定物体存在的阈值


def make_scene(seed: int, num_objects: int, scene_size: int = SCENE_SIZE, object_size: int = 2) -> dict:  # 生成单个合成场景
    """在网格上放置若干 2x2 小方块，第一个方块为目标物体。"""
    rng = random.Random(seed)  # 位置采样随机源
    positions = []  # 已放置物体的中心
    for _ in range(num_objects):  # 逐个物体放置
        placed = False  # 是否放置成功
        for _attempt in range(1000):  # 拒绝采样
            y = rng.randrange(0, scene_size - object_size + 1, 2)  # 偶数行起点
            x = rng.randrange(0, scene_size - object_size + 1, 2)  # 偶数列起点
            center_y = y + object_size // 2  # 物体中心行
            center_x = x + object_size // 2  # 物体中心列
            ok = True  # 与已放置物体是否冲突
            for placed_y, placed_x in positions:  # 检查最小间距
                if abs(center_y - placed_y) < 8 and abs(center_x - placed_x) < 8:  # 太近则冲突
                    ok = False  # 标记冲突
                    break  # 放弃该候选
            if ok:  # 位置可用
                positions.append((center_y, center_x))  # 记录中心
                placed = True  # 标记成功
                break  # 结束尝试
        if not placed:  # 放置失败保护
            raise RuntimeError("scene placement failed")  # 抛出异常
    image = torch.zeros(scene_size, scene_size)  # 单通道图像
    target_mask = torch.zeros(scene_size, scene_size)  # 目标物体掩码
    for index, (center_y, center_x) in enumerate(positions):  # 把物体画进图像
        top_y = center_y - object_size // 2  # 物体上边界
        top_x = center_x - object_size // 2  # 物体左边界
        image[top_y:top_y + object_size, top_x:top_x + object_size] = 1.0  # 画普通物体
        if index == 0:  # 第一个物体是目标
            target_mask[top_y:top_y + object_size, top_x:top_x + object_size] = 1.0  # 标记目标
    return {"image": image, "target": target_mask, "count": num_objects, "target_center": positions[0]}  # 返回场景


def make_scenes(n: int, seed: int, scene_size: int = SCENE_SIZE) -> list[dict]:  # 生成一批场景
    """随机物体数 2-5，逐场景固定种子。"""
    rng = random.Random(seed)  # 物体数采样随机源
    scenes = []  # 场景列表
    for index in range(n):  # 逐场景生成
        num_objects = rng.randint(2, 5)  # 每张图 2-5 个物体
        scenes.append(make_scene(seed + index + 1, num_objects, scene_size))  # 固定种子生成场景
    return scenes  # 返回场景列表


def connected_components(mask: torch.Tensor) -> list[tuple[float, float]]:  # 4-连通分量质心
    """在布尔网格上做 BFS，返回每个连通分量的池化坐标质心。"""
    grid = mask.tolist()  # 转成 Python 布尔列表
    height, width = mask.shape  # 网格尺寸
    visited = [[False] * width for _ in range(height)]  # 访问标记
    centers = []  # 质心列表
    for row in range(height):  # 遍历行
        for col in range(width):  # 遍历列
            if not grid[row][col] or visited[row][col]:  # 忽略背景和已访问
                continue  # 继续
            queue = [(row, col)]  # BFS 队列
            visited[row][col] = True  # 标记起点
            head = 0  # 队首游标
            total_row = 0  # 行坐标和
            total_col = 0  # 列坐标和
            count = 0  # 像素数
            while head < len(queue):  # BFS 主循环
                current_row, current_col = queue[head]  # 取出队首
                head += 1  # 推进游标
                total_row += current_row  # 累计行坐标
                total_col += current_col  # 累计列坐标
                count += 1  # 累计像素数
                for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):  # 四邻域
                    next_row = current_row + delta_row  # 邻居行
                    next_col = current_col + delta_col  # 邻居列
                    if 0 <= next_row < height and 0 <= next_col < width and grid[next_row][next_col] and not visited[next_row][next_col]:  # 邻居有效
                        visited[next_row][next_col] = True  # 标记访问
                        queue.append((next_row, next_col))  # 入队
            centers.append((total_row / count, total_col / count))  # 记录质心
    return centers  # 返回质心列表


def observe(image: torch.Tensor, target_mask: torch.Tensor, crop: tuple[int, int, int, int], obs_grid: int = OBS_GRID, threshold: float = THRESHOLD) -> dict:  # 观察一个裁剪
    """池化裁剪到 obs_grid，返回可见物体中心与目标中心。"""
    top_y, left_x, bottom_y, right_x = crop  # 裁剪边界
    crop_image = image[top_y:bottom_y, left_x:right_x]  # 图像裁剪
    crop_target = target_mask[top_y:bottom_y, left_x:right_x]  # 目标裁剪
    pooled = F.adaptive_avg_pool2d(crop_image[None, None], (obs_grid, obs_grid))[0, 0]  # 图像低分辨率观察
    pooled_target = F.adaptive_avg_pool2d(crop_target[None, None], (obs_grid, obs_grid))[0, 0]  # 目标低分辨率观察
    scale_y = (bottom_y - top_y) / obs_grid  # 每个观察网格对应的原图像素行
    scale_x = (right_x - left_x) / obs_grid  # 每个观察网格对应的原图像素列
    mask = pooled > threshold  # 可见物体像素
    components = connected_components(mask)  # 连通分量质心
    centers = [(top_y + (row + 0.5) * scale_y, left_x + (col + 0.5) * scale_x) for row, col in components]  # 映射回原图坐标
    target_center = None  # 默认看不到目标
    if bool((pooled_target > threshold).any()):  # 目标在低分辨率观察中可见
        flat_index = int(pooled_target.argmax().item())  # 最亮观察网格下标
        target_row = flat_index // obs_grid  # 观察网格行
        target_col = flat_index % obs_grid  # 观察网格列
        target_center = (top_y + (target_row + 0.5) * scale_y, left_x + (target_col + 0.5) * scale_x)  # 目标原图中心
    return {"centers": centers, "target": target_center}  # 返回本次观察


def coarse_attention(image: torch.Tensor, cell: int = 4) -> torch.Tensor:  # 网格注意力图
    """用 max-pool 构造保留小物体的粗粒度响应图。"""
    return F.max_pool2d(image[None, None], kernel_size=cell, stride=cell)[0, 0]  # 返回 16x16 响应


def candidate_crops(scene_size: int = SCENE_SIZE, crop_size: int = CROP_SIZE, stride: int = 16) -> list[tuple[int, int, int, int]]:  # 枚举候选裁剪
    """在网格上枚举固定大小、可重叠的方形裁剪。"""
    crops = []  # 候选列表
    for top_y in range(0, scene_size - crop_size + 1, stride):  # 行方向起点
        for left_x in range(0, scene_size - crop_size + 1, stride):  # 列方向起点
            crops.append((top_y, left_x, top_y + crop_size, left_x + crop_size))  # 添加裁剪框
    return crops  # 返回候选框


def crop_score(crop: tuple[int, int, int, int], attention: torch.Tensor, cell: int = 4) -> float:  # 裁剪注意力打分
    """对裁剪覆盖的注意力网格求和，声明显著区域。"""
    top_y, left_x, bottom_y, right_x = crop  # 裁剪边界
    region = attention[top_y // cell:bottom_y // cell, left_x // cell:right_x // cell]  # 裁剪对应的注意力块
    return float(region.sum().item())  # 返回总响应


def cluster_votes(points: list[tuple[float, float]], radius: float = 5.0) -> list[dict]:  # 检测聚类与计票
    """贪心聚类：距离在 radius 内的检测视为同一物体并累计票数。"""
    clusters = []  # 簇列表
    for y, x in points:  # 逐个检测点
        best_index = -1  # 最近簇下标
        best_distance = radius  # 当前最近距离
        for index, cluster in enumerate(clusters):  # 找最近簇
            distance = math.hypot(y - cluster["y"], x - cluster["x"])  # 欧氏距离
            if distance <= best_distance:  # 在半径内且更近
                best_distance = distance  # 更新最近距离
                best_index = index  # 更新最近簇
        if best_index >= 0:  # 归入已有簇
            cluster = clusters[best_index]  # 取出簇
            votes = cluster["votes"]  # 原票数
            cluster["y"] = (cluster["y"] * votes + y) / (votes + 1)  # 更新加权行坐标
            cluster["x"] = (cluster["x"] * votes + x) / (votes + 1)  # 更新加权列坐标
            cluster["votes"] = votes + 1  # 票数加一
        else:  # 开新簇
            clusters.append({"y": y, "x": x, "votes": 1})  # 初始票数为 1
    return clusters  # 返回簇列表


def aggregate_observations(observations: list[dict], min_votes: int = 1) -> tuple[int, tuple[float, float] | None, int]:  # 多次观察的投票聚合
    """对计数检测做聚类，对目标位置做最大票簇选择并验证票数。"""
    centers = [center for observation in observations for center in observation["centers"]]  # 收集所有物体中心
    center_clusters = cluster_votes(centers)  # 物体中心聚类
    kept = [cluster for cluster in center_clusters if cluster["votes"] >= min_votes]  # 验证票数
    count = len(kept)  # 预测物体数
    target_points = [observation["target"] for observation in observations if observation["target"] is not None]  # 收集目标中心
    target_clusters = cluster_votes(target_points)  # 目标中心聚类
    target_center = None  # 默认没有目标
    target_votes = 0  # 目标票数
    if target_clusters:  # 至少看到一个目标
        best = max(target_clusters, key=lambda cluster: cluster["votes"])  # 选票数最高的簇
        target_votes = best["votes"]  # 记录票数
        if target_votes >= min_votes:  # 通过验证器
            target_center = (best["y"], best["x"])  # 预测目标中心
    return count, target_center, target_votes  # 返回计数、目标和票数


def visual_search(image: torch.Tensor, target_mask: torch.Tensor, k: int, strategy: str, generator: torch.Generator, min_votes: int = 1) -> tuple[int, tuple[float, float] | None, int]:  # 视觉搜索循环
    """按注意力或随机顺序逐步选 k 个裁剪观察，然后投票聚合。"""
    crops = candidate_crops(image.size(0), CROP_SIZE, 16)  # 候选裁剪网格
    attention = coarse_attention(image)  # 粗粒度注意力图
    scores = [crop_score(crop, attention) for crop in crops]  # 每个候选的响应分数
    if strategy == "attention":  # 注意力策略
        order = sorted(range(len(crops)), key=lambda index: scores[index], reverse=True)  # 按分数降序
    else:  # 随机策略
        order = torch.randperm(len(crops), generator=generator).tolist()  # 随机顺序
    observations = []  # 已观察结果
    for step in range(min(k, len(crops))):  # 搜索循环
        crop = crops[order[step]]  # 当前裁剪
        observation = observe(image, target_mask, crop)  # 调用观察器
        observations.append(observation)  # 记录观察
    count, target_center, target_votes = aggregate_observations(observations, min_votes)  # 投票聚合
    return count, target_center, target_votes  # 返回预测


def single_answer(image: torch.Tensor, target_mask: torch.Tensor) -> tuple[int, tuple[float, float] | None, int]:  # 单次全图回答
    """只对整张低分辨率图像调用一次观察器作为基线。"""
    size = image.size(0)  # 图像边长
    observation = observe(image, target_mask, (0, 0, size, size))  # 全图直接观察
    count, target_center, target_votes = aggregate_observations([observation])  # 单次观察聚合
    return count, target_center, target_votes  # 返回预测


def localization_correct(prediction: tuple[float, float] | None, target_center: tuple[float, float], tolerance: float = 4.0) -> bool:  # 定位是否命中
    """预测中心与真值中心的欧氏距离在容差内视为正确。"""
    if prediction is None:  # 没有预测
        return False  # 判错
    distance = math.hypot(prediction[0] - target_center[0], prediction[1] - target_center[1])  # 欧氏距离
    return distance <= tolerance  # 是否在容差内
