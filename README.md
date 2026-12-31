# WARRIOR · 视频文本检索

本项目整理自硬盘上的六套训练工程和对应的服务器复测脚本。MSR-VTT 覆盖 ViT-B/32、ViT-B/16 两种骨干，DiDeMo 覆盖 ViT-B/32。每种组合都包含文本检索视频（T2V）和视频检索文本（V2T）。

[实验与代码对应关系](docs/CODE_MAP.md) · [复测配置与历史指标](docs/runs.json) · [原始文件校验值](docs/sources.json)

## 从哪里开始

| 目标 | 入口 |
| --- | --- |
| 查看训练参数 | `python -B train.py msrvtt_b32_v2t --show-config` |
| 核对全部六组配置及项目内导入 | `python -B tools/check_project.py` |
| 查看训练流程 | [MSR-VTT](src/msrvtt/train.py) · [DiDeMo](src/didemo/train.py) |
| 查看多视角交互 | [B/32](src/msrvtt_b32/model/clip_transformer.py) · [B/16](src/msrvtt_b16/model/clip_transformer.py) · [DiDeMo](src/didemo/model/clip_transformer.py) |
| 查看损失和评价 | [CLIPLoss](src/shared/modules/loss.py) · [双向检索指标](src/shared/modules/metrics.py) |

前两条命令只用 Python 标准库，不加载模型。实际训练和复测需要另备数据与权重。原项目包含 [LSMDC 数据读取器](src/shared/datasets/lsmdc_dataset.py)，本次没有 LSMDC 的完整复测记录，未提供该数据集的运行预设。

## 环境

历史复测使用 Python 3.9、PyTorch 2.3.1 和 CUDA 12.1。建议在独立的 Linux 环境安装。只复测时安装 `requirements.txt`，训练时安装 `requirements-train.txt`，后者包含前者及 TensorBoard 和 W&B。训练附加依赖为整理时补列，尚未在新环境完成安装验证。

```bash
python -m pip install -r requirements-train.txt
```

## 输入文件

从项目根目录执行命令。只准备目标实验对应的文件。权重、视频、分词词表、原始标注和日志均未随代码分发。

```text
data/
  CLIP/bpe_simple_vocab_16e6.txt.gz
  MSRVTT/
    MSRVTT_data.json
    MSRVTT_JSFUSION_test.csv
    MSRVTT_train.9k.csv          # 训练时额外需要
    videos/<video_id>.mp4
  didemo/
    test_list.txt
    test_data.json
    train_list.txt              # 训练时额外需要
    train_data.json             # 训练时额外需要
    videos/<video_id>.mp4
weights/
  clip/ViT-B-32.pt
  clip/ViT-B-16.pt
  msrvtt_b32_t2v/model_best.pth
  msrvtt_b32_v2t/model_best.pth
  msrvtt_b16_t2v/model_best.pth
  msrvtt_b16_v2t/model_best.pth
  didemo/t2v/model_best.pth
  didemo/v2t/model_best.pth
```

训练从 CLIP 骨干初始化。各方向的 `model_best.pth` 用于复测。DiDeMo 复测会严格检查视频目录只包含测试清单中的 1003 个 MP4。训练和测试视频放在一起时，训练通过 `--videos_dir` 指向另一份完整目录。原训练读取器还支持从该目录读取已有的同名 .pt 帧缓存，解码出的新缓存写入 `data/didemo/cache/`，需要预留磁盘空间。

## 训练

```bash
python train.py msrvtt_b32_v2t --show-config
python train.py msrvtt_b32_v2t --exp_name msrvtt_b32_v2t_run01
python train.py didemo_t2v --exp_name didemo_t2v_run01 --videos_dir data/didemo/all_videos
```

第一行只展示参数。后两行是两个独立的训练示例。可把实验名换成下表中任意一项。训练默认 batch size 为 10，可传入 `--batch_size`、`--num_workers` 或 `--num_epochs`。模型和训练指标写入 `outputs/<exp_name>/`，默认关闭 W&B 外发。新训练请使用空目录。原 DiDeMo 入口支持在同一实验目录传入 `--load_epoch 7` 或 `--load_epoch -1`，分别加载指定轮次或最佳权重。此入口恢复模型、优化器和起始轮次，不保证恢复调度器和全部随机状态。

**实验口径**　原训练流程使用 test 划分进行周期评估并据此选取最佳 R@1。若沿用该流程，请说明模型选择使用了测试集，避免将其表述为独立留出测试。

## 使用历史权重复测

各入口按原记录校验权重 SHA-256 和 epoch。新训练的权重通常不匹配历史校验值。脚本将拒绝不匹配的文件。保留原记录以便核对历史复测。

```bash
python -B tools/check_project.py msrvtt_b32_v2t --inputs
python experiments/msrvtt_b32_v2t/evaluate_v2t_full1000.py
python experiments/msrvtt_b32_t2v/evaluate.py
python experiments/msrvtt_b16_v2t/evaluate_fixed_config.py
python experiments/msrvtt_b16_t2v/evaluate.py
python experiments/didemo/evaluate_didemo.py t2v
python experiments/didemo/evaluate_didemo.py v2t
```

第一行校验示例实验的输入文件、视频 ID 和模型哈希。随后六条命令各自独立，按需选择。请用普通 Python 运行，保留脚本中的断言。结果写入 `results/` 下的对应目录。

## 历史复测结果

| 配置 | 样本数 | 帧数 | R@1 | R@5 | R@10 | MedR | MeanR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| didemo_t2v | 1003 | 64 | 47.9 | 74.5 | 83.4 | 2.0 | 10.313 |
| didemo_v2t | 1003 | 64 | 46.5 | 73.4 | 82.9 | 2.0 | 9.897 |
| msrvtt_b16_t2v | 1000 | 12 | 56.7 | 84.3 | 92.7 | 1.0 | 4.624 |
| msrvtt_b16_v2t | 1000 | 12 | 59.6 | 85.4 | 92.8 | 1.0 | 4.468 |
| msrvtt_b32_t2v | 1000 | 12 | 54.4 | 82.4 | 91.0 | 1.0 | 4.956 |
| msrvtt_b32_v2t | 1000 | 12 | 56.1 | 84.8 | 91.9 | 1.0 | 4.195 |

以上结果来自原服务器复测。整理时使用逐条排名重新核对了上述指标，未重新训练或运行 GPU 推理。
