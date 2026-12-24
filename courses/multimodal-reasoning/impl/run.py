"""合成高分辨率计数/定位任务：单次回答、随机裁剪与注意力视觉搜索的准确率-调用次数曲线。"""
from __future__ import annotations  # 延迟类型注解求值
import sys  # 调整模块搜索路径
import time  # 计时
from pathlib import Path  # 解析本文件所在目录

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 把 impl 目录加入导入路径

import torch  # 导入 PyTorch

from core import CROP_SIZE  # 裁剪边长
from core import OBS_GRID  # 观察网格边长
from core import THRESHOLD  # 物体存在阈值
from core import candidate_crops  # 候选裁剪网格
from core import localization_correct  # 定位命中判断
from core import make_scenes  # 合成场景
from core import single_answer  # 单次全图回答
from core import visual_search  # 视觉搜索循环


def evaluate_single(scenes: list[dict]) -> tuple[float, float]:  # 评估单次回答基线
    """整图只调用一次观察器，返回计数准确率与定位准确率。"""
    count_correct = 0  # 计数正确数
    loc_correct = 0  # 定位正确数
    for scene in scenes:  # 逐场景
        pred_count, pred_target, _ = single_answer(scene["image"], scene["target"])  # 单次观察
        count_correct += int(pred_count == scene["count"])  # 计数是否精确匹配
        loc_correct += int(localization_correct(pred_target, scene["target_center"]))  # 定位是否命中
    total = len(scenes)  # 场景数
    return count_correct / total, loc_correct / total  # 返回两项准确率


def evaluate_strategy(scenes: list[dict], k: int, strategy: str, seed: int, min_votes: int = 1) -> tuple[float, float]:  # 评估一种裁剪策略
    """选 k 个裁剪并投票，返回计数准确率与定位准确率。"""
    count_correct = 0  # 计数正确数
    loc_correct = 0  # 定位正确数
    for index, scene in enumerate(scenes):  # 逐场景
        generator = torch.Generator().manual_seed(seed + index)  # 每个场景独立的随机顺序
        pred_count, pred_target, _ = visual_search(scene["image"], scene["target"], k, strategy, generator, min_votes)  # 视觉搜索
        count_correct += int(pred_count == scene["count"])  # 计数是否精确匹配
        loc_correct += int(localization_correct(pred_target, scene["target_center"]))  # 定位是否命中
    total = len(scenes)  # 场景数
    return count_correct / total, loc_correct / total  # 返回两项准确率


def main() -> None:  # 主实验
    """固定 seed，打印场景形状并比较三种策略的准确率-调用次数曲线。"""
    start = time.perf_counter()  # 开始计时
    seed = 0  # 固定随机种子
    torch.manual_seed(seed)  # 固定全局种子
    device = torch.device("cpu")  # 固定 CPU，保证结果不依赖 GPU
    scenes = make_scenes(n=100, seed=seed)  # 100 个合成场景
    images = torch.stack([scene["image"] for scene in scenes])  # 图像张量
    targets = torch.stack([scene["target"] for scene in scenes])  # 目标掩码张量
    print(f"device={device} seed={seed} scenes={len(scenes)} image={tuple(images.shape)} target={tuple(targets.shape)}")  # 打印场景形状
    print(f"crop={CROP_SIZE} obs_grid={OBS_GRID} threshold={THRESHOLD} candidates={len(candidate_crops())}")  # 打印搜索配置
    single_count, single_loc = evaluate_single(scenes)  # 单次回答基线
    print(f"calls=1 single   count_acc={single_count:.4f} loc_acc={single_loc:.4f}")  # 打印单次结果
    for k in (1, 2, 3, 4, 6, 9):  # 调用次数曲线
        random_count, random_loc = evaluate_strategy(scenes, k, "random", seed)  # 随机裁剪
        attention_count, attention_loc = evaluate_strategy(scenes, k, "attention", seed)  # 注意力视觉搜索
        print(f"calls={k} random count_acc={random_count:.4f} loc_acc={random_loc:.4f} attention count_acc={attention_count:.4f} loc_acc={attention_loc:.4f}")  # 打印两种策略
    strict_count, strict_loc = evaluate_strategy(scenes, 4, "attention", seed, min_votes=2)  # 验证器更严格的消融
    print(f"verifier k=4 attention min_votes=2 count_acc={strict_count:.4f} loc_acc={strict_loc:.4f}")  # 打印投票阈值消融
    elapsed = time.perf_counter() - start  # 总耗时
    print(f"time={elapsed:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
