# 本课 PyTorch 源码与参考实现

本课不克隆上游仓库。`code/reference.py` 是本课程自写的、可读的离线参考实现，与 `impl/core.py` 同源（精简版）：保留框变换、IoU/GIoU、匈牙利匹配、集合损失和一个极小的 DETR 模型，便于逐行对照；它不由 `impl/run.py` 调用。完整实验实现、批量匹配和指标代码在 `impl/core.py`。

## 论文与官方代码

- [论文：End-to-End Object Detection with Transformers（arXiv:2005.12872）](https://arxiv.org/abs/2005.12872)
- [官方代码：facebookresearch/detr](https://github.com/facebookresearch/detr) — 官方 PyTorch 实现，重点看 `models/matcher.py`、`models/criterion.py` 和 `models/detr.py`
- [官方文档：Hugging Face DETR](https://huggingface.co/docs/transformers/model_doc/detr)

## 学习资料与后续工作

- [lucidrains/detr-pytorch](https://github.com/lucidrains/detr-pytorch) — 从零实现的 PyTorch DETR，适合配合本课阅读
- [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR)（论文 arXiv:2010.04159）— 用可变形注意力改进收敛与多尺度表现
- [Mask2Former（arXiv:2112.01527）](https://arxiv.org/abs/2112.01527) — 把 query 式预测扩展到统一的实例/语义/全景分割

## 离线说明

- 本课实验只使用 `torch`、`numpy` 和 Python 标准库，不下载数据或权重，不访问网络。
- 数据在 `impl/run.py` 中现场合成：$32\times32$ 的 RGB 图，每张含 1–3 个不同颜色的矩形，颜色对应 3 个类别。
- 官方仓库与后续工作的链接仅用于延伸阅读；其许可证以各自仓库的 LICENSE 文件为准。
