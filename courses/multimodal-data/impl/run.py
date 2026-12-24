"""在合成图文对上运行清洗流水线，并比较无过滤/过滤的 InfoNCE 检索。"""
from __future__ import annotations  # 延迟类型注解求值
import sys  # 调整模块搜索路径
import time  # 计时
from pathlib import Path  # 解析本文件所在目录

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 把 impl 目录加入导入路径

import torch  # 导入 PyTorch

from core import filter_pipeline  # 五步清洗流水线
from core import make_class_centers  # 合成类别中心
from core import make_eval_pairs  # 干净评测集
from core import make_synthetic_pairs  # 合成带噪训练集
from core import retrieval_r1  # 检索指标
from core import train_dual_encoder  # 训练小双塔


def main() -> None:  # 主实验
    """固定 seed，打印每步保留率，并做无过滤/过滤的小消融。"""
    seed = 0  # 全局随机种子
    torch.manual_seed(seed)  # 固定全局种子
    device = torch.device("cpu")  # 固定 CPU，保证结果不依赖 GPU
    num_classes = 8  # 合成语义类别数
    dim = 24  # 合成图文特征维度
    centers = make_class_centers(num_classes=num_classes, dim=dim, seed=seed).to(device)  # 类别中心
    pairs = make_synthetic_pairs(centers=centers, n_unique=2000, n_duplicates=200, seed=seed)  # 2200 条合成对
    image = pairs["image"].to(device)  # 图像特征
    text = pairs["text"].to(device)  # 文本特征
    width = pairs["width"].to(device)  # 图像宽度
    height = pairs["height"].to(device)  # 图像高度
    caption_len = pairs["caption_len"].to(device)  # caption 长度
    print(f"device={device} seed={seed} synthetic image={tuple(image.shape)} text={tuple(text.shape)}")  # 打印数据形状
    keep, steps, scores = filter_pipeline(image, text, width, height, caption_len)  # 执行五步清洗
    for name, kept, rate in steps:  # 逐过滤步骤打印
        print(f"filter[{name:7s}] kept={kept:4d} rate={rate:.4f}")  # 保留数与累计保留率
    print(f"pseudo_clip_mean={float(scores.mean().item()):.4f} threshold=0.35")  # 打印伪 CLIP 分数均值
    filtered_image = image[keep]  # 过滤后图像特征
    filtered_text = text[keep]  # 过滤后文本特征
    print(f"train_pool no_filter={image.size(0)} filtered={filtered_image.size(0)}")  # 两种训练池大小
    test_image, test_text = make_eval_pairs(centers, 512, seed + 100, noise_scale=0.12)  # 同分布干净测试集
    test_image = test_image.to(device)  # 测试图像移到设备
    test_text = test_text.to(device)  # 测试文本移到设备
    ood_image, ood_text = make_eval_pairs(centers, 512, seed + 200, noise_scale=0.20)  # 加噪域外测试集
    ood_image = ood_image.to(device)  # 域外图像移到设备
    ood_text = ood_text.to(device)  # 域外文本移到设备
    start = time.perf_counter()  # 开始计时
    model_all, losses_all = train_dual_encoder(image, text, dim=dim, steps=200, seed=1)  # 无过滤训练
    r1_all, mr_all = retrieval_r1(model_all, test_image, test_text)  # 同分布检索
    ood_all, _ = retrieval_r1(model_all, ood_image, ood_text)  # 域外检索
    model_filtered, losses_filtered = train_dual_encoder(filtered_image, filtered_text, dim=dim, steps=200, seed=1)  # 过滤后训练
    r1_filtered, mr_filtered = retrieval_r1(model_filtered, test_image, test_text)  # 同分布检索
    ood_filtered, _ = retrieval_r1(model_filtered, ood_image, ood_text)  # 域外检索
    elapsed = time.perf_counter() - start  # 训练与评估耗时
    print(f"no_filter loss={losses_all[-1]:.4f} R@1={r1_all:.4f} mean_rank={mr_all:.2f} ood_R@1={ood_all:.4f}")  # 无过滤结果
    print(f"filtered  loss={losses_filtered[-1]:.4f} R@1={r1_filtered:.4f} mean_rank={mr_filtered:.2f} ood_R@1={ood_filtered:.4f}")  # 过滤结果
    print(f"delta R@1={r1_filtered - r1_all:+.4f} ood_R@1={ood_filtered - ood_all:+.4f} time={elapsed:.2f}s")  # 对照差值
    print(f"params_dual_encoder={sum(p.numel() for p in model_all.parameters())}")  # 小双塔参数量


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
