"""训练 OCR-free seq2seq、比较分块分类基线，并验证 2D layout 相对位置。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 定位本文件目录
import torch  # 导入 PyTorch
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    ALPHABET,  # 字符表
    ChunkClassifier,  # 分块分类基线
    LayoutRanker,  # 布局排序器
    Seq2SeqOCR,  # seq2seq OCR
    evaluate_ocr,  # OCR 评估
    ids_to_text,  # id 转字符串
    layout_metrics,  # 布局指标
    make_layout_pages,  # 合成版面
    make_string_images,  # 合成字符图
    total_params,  # 参数量
    train_chunk_baseline,  # 训练分块基线
    train_layout_ranker,  # 训练布局排序器
    train_seq2seq,  # 训练 seq2seq
)  # 结束导入


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选设备
    start = time.perf_counter()  # 开始计时
    cell, height, margin, length = 32, 32, 6, 4  # 图像参数
    vocab_size = len(ALPHABET) + 1  # SOS + 字符
    train_images, train_labels, _ = make_string_images(900, length, cell, height, margin, seed=1)  # 训练图像
    test_images, test_labels, test_texts = make_string_images(200, length, cell, height, margin, seed=2)  # 测试图像
    train_images, train_labels = train_images.to(device), train_labels.to(device)  # 迁到设备
    test_images, test_labels = test_images.to(device), test_labels.to(device)  # 迁到设备
    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)} vocab={vocab_size}")  # 打印形状
    print(f"gold_sample={test_texts[0]} margin={margin} cell={cell}")  # 打印样例

    seq = Seq2SeqOCR(vocab_size, length).to(device)  # seq2seq 模型
    chunk = ChunkClassifier(vocab_size, length, cell).to(device)  # 分块分类基线
    print(f"params seq2seq={total_params(seq)} chunk={total_params(chunk)}")  # 参数量
    seq_losses = train_seq2seq(seq, train_images, train_labels, steps=600, batch=64, lr=2e-3, seed=3)  # 训练 seq2seq
    chunk_losses = train_chunk_baseline(chunk, train_images, train_labels, steps=600, batch=64, lr=2e-3, seed=4)  # 训练分块基线
    print(f"loss seq2seq {seq_losses[0]:.3f}->{seq_losses[-1]:.3f} chunk {chunk_losses[0]:.3f}->{chunk_losses[-1]:.3f}")  # loss 趋势

    seq_em, seq_cer, seq_pred = evaluate_ocr(seq, test_images, test_labels)  # seq2seq 测试
    chunk_em, chunk_cer, chunk_pred = evaluate_ocr(chunk, test_images, test_labels)  # 分块基线测试
    print(f"seq2seq exact_match={seq_em:.3f} cer={seq_cer:.3f}")  # seq2seq 指标
    print(f"chunk   exact_match={chunk_em:.3f} cer={chunk_cer:.3f}")  # 分块基线指标
    print(f"sample gold={test_texts[0]} seq2seq={ids_to_text(seq_pred[0])} chunk={ids_to_text(chunk_pred[0])}")  # 样例预测

    words_train, boxes_train = make_layout_pages(256, 6, 3, 3, vocab=20, seed=5)  # 布局训练页
    words_test, boxes_test = make_layout_pages(128, 6, 3, 3, vocab=20, seed=6)  # 布局测试页
    words_train, boxes_train = words_train.to(device), boxes_train.to(device)  # 迁到设备
    words_test, boxes_test = words_test.to(device), boxes_test.to(device)  # 迁到设备
    for mode in ("none", "1d", "2d"):  # 消融三种位置编码
        model = LayoutRanker(vocab=20, n_boxes=6, mode=mode).to(device)  # 布局排序器
        losses = train_layout_ranker(model, words_train, boxes_train, steps=300, batch=64, lr=1e-3, seed=7)  # 训练
        metrics = layout_metrics(model, words_test, boxes_test)  # 评估
        print(f"layout mode={mode:4s} pairwise={metrics['pairwise']:.3f} exact_order={metrics['exact_order']:.3f} top1={metrics['top1']:.3f} loss={losses[0]:.3f}->{losses[-1]:.3f}")  # 打印
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
