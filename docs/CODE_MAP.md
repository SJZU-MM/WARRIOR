# WARRIOR code guide

## Model

| Dataset | Backbone | Video views | Cross-modal interaction |
| --- | --- | --- | --- |
| MSR-VTT | ViT-B/32 | [Video encoder](../src/msrvtt/model/video_muti_view.py) | [CLIPTransformer](../src/msrvtt_b32/model/clip_transformer.py) |
| MSR-VTT | ViT-B/16 | [Video encoder](../src/msrvtt/model/video_muti_view.py) | [CLIPTransformer](../src/msrvtt_b16/model/clip_transformer.py) |
| DiDeMo | ViT-B/32 | [Video encoder](../src/didemo/model/video_muti_view.py) | [CLIPTransformer](../src/didemo/model/clip_transformer.py) |

## Training and evaluation

- [train.py](../train.py) selects the dataset, backbone and retrieval direction from the [presets](runs.json).
- [DataFactory](../src/shared/datasets/data_factory.py) builds the data loaders. The presets sample 12 frames per video for MSR-VTT and 64 for DiDeMo.
- [ModelFactory](../src/shared/model/model_factory.py) constructs the model. [CLIPLoss](../src/shared/modules/loss.py) computes the bidirectional contrastive loss.
- [Retrieval metrics](../src/shared/modules/metrics.py) rank videos for each text query in T2V and texts for each video query in V2T.

The [source index](sources.json) lists the training script, configuration and model files for each preset. To inspect a preset without loading the model, run the following command from the repository root.

```bash
python train.py msrvtt_b32_v2t --show-config
```
