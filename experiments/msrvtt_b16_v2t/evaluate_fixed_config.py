"""MSR-VTT JSFusion 1K, video-to-text evaluation, ViT-B/16, epoch 4."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CODE = PROJECT
VIDEOS = PROJECT / "data/MSRVTT/videos"
RESULTS = PROJECT / "results/msrvtt_b16_v2t"
sys.path[:0] = [str(PROJECT / "src/shared"), str(ROOT), str(PROJECT / "src/msrvtt_b16")]
sys.path.insert(3, str(PROJECT / "src/msrvtt"))
CLIP = PROJECT / "weights/clip/ViT-B-16.pt"
WEIGHT = PROJECT / "weights/msrvtt_b16_v2t/model_best.pth"
CSV = CODE / "data/MSRVTT/MSRVTT_JSFUSION_test.csv"
CHECKSUMS = {
    CSV: "e61144b312c8a2fc2126f96504c981f8c23c05b3ba9655a56e2af50ac8a4b16a",
    WEIGHT: (ROOT / "model_best.sha256").read_text().strip(),
    CLIP: "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
}


def check_inputs():
    for path, expected in CHECKSUMS.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256: {path}")
    with CSV.open(encoding="utf-8-sig", newline="") as stream:
        ids = [row["video_id"] for row in csv.DictReader(stream)]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("Expected exactly 1,000 distinct JSFusion test IDs")
    missing = [v for v in ids if not (VIDEOS / (v + ".mp4")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing videos, first ID: {missing[0]}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers non-negative")


    # The original tokenizer and dataset use paths relative to the project.
    os.chdir(CODE)
    import numpy as np
    import torch
    from datasets.data_factory import DataFactory
    from model.model_factory import ModelFactory
    from modules.tokenization_clip import SimpleTokenizer
    from modules.metrics import sim_matrix_training, v2t_metrics

    if not torch.cuda.is_available():
        raise RuntimeError("A GPU instance is required for evaluation.")
    ids = check_inputs()
    print("Verified test set and model files", flush=True)
    cfg = SimpleNamespace(**json.loads((ROOT / "config.json").read_text(encoding="utf-8")))
    if (cfg.dataset_name, cfg.metric, cfg.clip_arch, cfg.huggingface) != (
            "MSRVTT", "v2t", "ViT-B/16", False):
        raise ValueError("Unexpected configuration")
    cfg.videos_dir = str(VIDEOS)
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.workers
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tokenizer = SimpleTokenizer()
    loader = DataFactory.get_data_loader(cfg, split_type="test")
    if loader.dataset.test_df.video_id.tolist() != ids:
        raise ValueError("Unexpected dataset order")
    # The CLIP visual encoder constructs AllConfig internally. Supply the
    # recorded settings and avoid the training parser's log-directory cleanup.
    from config.all_config import AllConfig
    from unittest.mock import patch
    with patch.object(AllConfig, "parse_args", return_value=cfg):
        model = ModelFactory.get_model(cfg).cuda()
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 4:
        raise ValueError("Expected epoch 4")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    model.eval()
    print("Loaded epoch 4, starting full JSFusion evaluation", flush=True)

    texts, videos, seen = [], [], []
    with torch.no_grad():
        for data in loader:
            data["text"] = tokenizer(data["text"], return_tensors="pt",
                                     padding=True, truncation=True).cuda()
            data["video"] = data["video"].cuda()
            text, video = model(data, return_all_frames=True)
            texts.append(text.cpu())
            videos.append(video.cpu())
            seen.extend(data["video_id"])
            print(f"{len(seen)}/1000", flush=True)
        if seen != ids:
            raise ValueError("Inconsistent video and caption ordering")
        scores = sim_matrix_training(torch.cat(texts), torch.cat(videos), cfg.pooling_type)
        if scores.shape != (1000, 1000) or not torch.isfinite(scores).all():
            raise ValueError("Invalid similarity matrix")
        metrics = {k: float(v) for k, v in v2t_metrics(scores).items()}
        order = torch.argsort(scores.t(), dim=-1, descending=True)
        ranks = torch.diagonal(torch.argsort(order, dim=-1)) + 1
        assert int((ranks <= 10).sum()) == round(metrics["R10"] * len(ids) / 100)

    report = dict(dataset="MSR-VTT JSFusion", video_ids=ids, direction="v2t", backbone="ViT-B/16",
                  epoch=4, count=len(ids), seed=cfg.seed, batch_size=cfg.batch_size,
                  workers=cfg.num_workers, num_frames=cfg.num_frames,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  checkpoint_sha256=CHECKSUMS[WEIGHT], metrics=metrics, ranks=ranks.tolist())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"result_full1000_{stamp}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("video_ids", "ranks")}, indent=2))
    print(target)


if __name__ == "__main__":
    main()
