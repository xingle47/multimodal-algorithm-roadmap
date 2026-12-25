# 本课来源、官方实现与离线说明

## 原始论文

- [VILA: On Pre-training for Visual Language Models（arXiv:2312.07533）](https://arxiv.org/abs/2312.07533)
- [CVPR 2024 开放获取论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Lin_VILA_On_Pre-training_for_Visual_Language_Models_CVPR_2024_paper.pdf)
- 作者：Ji Lin, Hongxu Yin, Wei Ping, Yao Lu, Pavlo Molchanov, Andrew Tao, Huizi Mao, Jan Kautz, Mohammad Shoeybi, Song Han（本课元数据按任务要求简写为“Ji Lin 等”）。

## 官方代码、模型与项目页

- [NVlabs/VILA（当前官方仓库）](https://github.com/NVlabs/VILA)
- [Efficient-Large-Model/VILA（论文中给出的项目地址）](https://github.com/Efficient-Large-Model/VILA)
- [VILA 模型集合（Hugging Face）](https://huggingface.co/collections/Efficient-Large-Model/vila-on-pre-training-for-visual-language-models-65d8022a3a52cd9bcd62698e)
- [NVIDIA 技术博客：Visual Language Models on NVIDIA Hardware with VILA](https://developer.nvidia.com/blog/visual-language-models-on-nvidia-hardware-with-vila)

官方代码的许可证、模型权重许可证和数据使用条款请以各仓库、模型卡和数据发布页当前版本为准。本课没有克隆官方仓库，也没有分发模型权重或训练数据。

## 学习与延伸阅读

- [LLaVA 官方仓库](https://github.com/haotian-liu/LLaVA)：视觉指令微调和视觉 token 拼接的参考实现。
- [LLaVA-1.5: Improved Baselines with Visual Instruction Tuning（arXiv:2310.03744）](https://arxiv.org/abs/2310.03744)：与 VILA 对照的强视觉指令微调基线。
- [LLaVA-OneVision（arXiv:2408.03326）](https://arxiv.org/abs/2408.03326)：单图、多图、视频与交错输入的统一种类配方，也是本课的先修主题。
- [MMC4: Multimodal C4（arXiv:2304.06939）](https://arxiv.org/abs/2304.06939)：VILA 论文使用的交错图文语料类型。
- [COYO-700M（arXiv:2208.02816）](https://arxiv.org/abs/2208.02816)：VILA 论文使用的图像—文本对语料类型。

## 本课程实现

- [impl/core.py](../impl/core.py)：本课手写的微型视觉—文本模型，包含视觉 token 编码器、文本查询编码器、交叉注意力适配器和两个单模态基线。
- [impl/run.py](../impl/run.py)：合成数据生成、训练、验证、测试、数据规模消融、输入置换检查、延迟测量与产物保存。
- [code/reference.py](reference.py)：本课程的可读 PyTorch 参考实现，展示 VILA 式“视觉塔 + 投影器 + 自回归语言模型”的结构、next-token 损失以及投影器/预训练阶段的冻结方式。它不是官方代码的拷贝，也不用于本课 `impl/run.py` 的运行；它是帮助把论文结构和工程实现对应起来的简化参考。
- [impl/README.md](../impl/README.md)：本课机制实验的原理、数据流、函数、真实结果和与 VILA 的差异。
- [impl/results.md](../impl/results.md)：真实运行输出和结果解释。

## 离线与规模说明

`impl/run.py` 只使用 `torch`、`numpy` 和 Python 标准库，不访问网络、不下载数据或权重。实验数据全部由 `run.py` 在本地合成；训练和测试都在 CPU 上完成，单次运行约数秒。`code/reference.py` 也使用随机初始化的小模型作为结构参考，不包含预训练权重。论文 PDF 未随仓库提交，阅读请使用上面的 arXiv 或 CVPR 链接。
