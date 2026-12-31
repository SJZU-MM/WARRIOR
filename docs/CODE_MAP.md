# 源码与实验对应关系

## 训练代码

六套工程来自原硬盘的 `best_model/` 子目录。下表每个源目录末尾均为 `code/`。原始关键文件的 SHA-256 见 [sources.json](sources.json)。相同实现只保留一份，训练方向由各组的参数控制。

| 训练预设 | 硬盘相对目录 | 复测入口 | 复测 batch |
| --- | --- | --- | ---: |
| msrvtt_b32_t2v | msrvtt/vit_b_32/t2v/code | [evaluate.py](../experiments/msrvtt_b32_t2v/evaluate.py) | 82 |
| msrvtt_b32_v2t | msrvtt/vit_b_32/v2t/code | [evaluate_v2t_full1000.py](../experiments/msrvtt_b32_v2t/evaluate_v2t_full1000.py) | 82 |
| msrvtt_b16_t2v | msrvtt/vit_b_16/t2v/code | [evaluate.py](../experiments/msrvtt_b16_t2v/evaluate.py) | 20 |
| msrvtt_b16_v2t | msrvtt/vit_b_16/v2t/code | [evaluate_fixed_config.py](../experiments/msrvtt_b16_v2t/evaluate_fixed_config.py) | 20 |
| didemo_t2v | didemo/t2v/code | [evaluate_didemo.py](../experiments/didemo/evaluate_didemo.py) t2v | 7 |
| didemo_v2t | didemo/v2t/code | [evaluate_didemo.py](../experiments/didemo/evaluate_didemo.py) v2t | 7 |

## 如何读代码

1. [train.py](../train.py) 根据预设选择方向、骨干和对应训练入口。训练读 `config/all_config.py`，复测使用当时保存的 JSON。DiDeMo 两个方向共用复测脚本，V2T 训练保留独立的 [参数文件](../experiments/didemo/v2t/config/all_config.py)。
2. [DataFactory](../src/shared/datasets/data_factory.py) 根据数据集返回加载器。MSR-VTT 用 12 帧，DiDeMo 用 64 帧，两者默认均匀采样。两套视频视角划分实现分别在 [MSR-VTT](../src/msrvtt/model/video_muti_view.py) 和 [DiDeMo](../src/didemo/model/video_muti_view.py)。
3. [ModelFactory](../src/shared/model/model_factory.py) 选择 CLIPTransformer。各骨干的 `clip_model.py` 提取特征，`clip_transformer.py` 组织视角和跨模态交互。公共组件位于 `src/shared/model/`。
4. [metrics.py](../src/shared/modules/metrics.py) 先对各视角特征归一化，再计算文本与视频视角之间的相似度。沿两个方向分别取最大值、求均值，最后平均两侧得分。训练由 [loss.py](../src/shared/modules/loss.py) 计算双向交叉熵。T2V 按得分矩阵的行检索，V2T 在转置后检索。
5. [MSR-VTT Trainer](../src/msrvtt/trainer/trainer.py) 在 R@1 严格提高时保存最佳模型。[DiDeMo Trainer](../src/didemo/trainer/trainer.py) 在 R@1 持平时也保存。R@5 和 R@10 的历史最大值可能来自不同检查点。

## 整理范围

- 保留原训练循环、损失、优化器及两种最佳模型选择规则。合并通用导入和相同的参数实现，将数据目录、CLIP 缓存、日志及恢复训练的旧绝对路径换成可移植路径。
- 训练入口不再删除历史日志，默认禁用 W&B 上报。DiDeMo 指定轮次时根据参数拼接文件名，替换原来写死的第 7 轮路径。
- 复测入口沿用服务器备份中的全量脚本，排除 500 条预跑。B/16 V2T 使用原修正版入口和实际复测 JSON。DiDeMo 复测直接解码 MP4，不写训练帧缓存。未核验 MP4 与历史帧缓存逐帧相同。
- 保留原 LSMDC 读取器，其中会跳过一个指定片段。缺少完整视频和已验证配置，未列入六组实验。
- 原始脚本、配置和权重的校验值记录在 [runs.json](runs.json)，这些值用于追溯原文件。整理后的路径和导入有变化，文件哈希也会变化。
