# WARRIOR: Multi-view cross-modal interaction for video-text retrieval

A PyTorch implementation of [WARRIOR: Multi-view cross-modal interaction for video-text retrieval](https://doi.org/10.1016/j.displa.2026.103603) (*Displays*, 2026).

## Setup

Use Python 3.9, PyTorch 2.3.1 and CUDA 12.1. Run all commands from the repository root.

```bash
python -m pip install -r requirements-train.txt
```

For evaluation only, install `requirements.txt` instead.

## Datasets

Prepare the videos and annotations for MSR-VTT or DiDeMo. Download the [CLIP tokenizer vocabulary](https://github.com/openai/CLIP/blob/main/clip/bpe_simple_vocab_16e6.txt.gz) and the matching [CLIP backbone](https://github.com/openai/CLIP). The repository does not include datasets or model weights.

```text
data/
├── CLIP/bpe_simple_vocab_16e6.txt.gz
├── MSRVTT/
│   ├── MSRVTT_data.json
│   ├── MSRVTT_train.9k.csv
│   ├── MSRVTT_JSFUSION_test.csv
│   └── videos/<video_id>.mp4
└── didemo/
    ├── train_list.txt
    ├── train_data.json
    ├── test_list.txt
    ├── test_data.json
    ├── all_videos/             # Training and test videos
    └── videos/                 # Only the 1,003 test videos
weights/
└── clip/
    ├── ViT-B-32.pt
    └── ViT-B-16.pt
```

## Training

Choose a preset for text-to-video (T2V) or video-to-text (V2T) retrieval.

| Dataset | CLIP backbone | T2V | V2T |
| --- | --- | --- | --- |
| MSR-VTT | ViT-B/32 | `msrvtt_b32_t2v` | `msrvtt_b32_v2t` |
| MSR-VTT | ViT-B/16 | `msrvtt_b16_t2v` | `msrvtt_b16_v2t` |
| DiDeMo | ViT-B/32 | `didemo_t2v` | `didemo_v2t` |

For example, train a V2T model on MSR-VTT or a T2V model on DiDeMo.

```bash
python train.py msrvtt_b32_v2t --exp_name msrvtt_b32_v2t
python train.py didemo_t2v --exp_name didemo_t2v --videos_dir data/didemo/all_videos
```

Checkpoints are saved under `outputs/<exp_name>/`. The default training loop selects the best checkpoint by R@1 on the test split.

## Testing

Each evaluation script checks the checkpoint's SHA-256 digest and epoch against the [expected values](docs/runs.json). A newly trained checkpoint will generally fail these checks.

### MSR-VTT

Place the matching checkpoint at `weights/<preset>/model_best.pth` and run the corresponding command.

```bash
python experiments/msrvtt_b32_t2v/evaluate.py
python experiments/msrvtt_b32_v2t/evaluate_v2t_full1000.py
python experiments/msrvtt_b16_t2v/evaluate.py
python experiments/msrvtt_b16_v2t/evaluate_fixed_config.py
```

### DiDeMo

Place the checkpoint at `weights/didemo/t2v/model_best.pth` or `weights/didemo/v2t/model_best.pth`.

```bash
python experiments/didemo/evaluate_didemo.py t2v
python experiments/didemo/evaluate_didemo.py v2t
```

Evaluation outputs are saved under `results/`. See the [code guide](docs/CODE_MAP.md) for the model and evaluation modules.

## Citation

If you use this implementation in your research, please cite the [paper](https://doi.org/10.1016/j.displa.2026.103603).

```bibtex
@article{li2026warrior,
  author  = {Li, Shenghua and Zhou, Di and Zou, Yishan and Li, Da and Li, Jiahui and Liu, Meng},
  title   = {{WARRIOR}: Multi-view cross-modal interaction for video-text retrieval},
  journal = {Displays},
  volume  = {95},
  pages   = {103603},
  year    = {2026},
  doi     = {10.1016/j.displa.2026.103603}
}
```
