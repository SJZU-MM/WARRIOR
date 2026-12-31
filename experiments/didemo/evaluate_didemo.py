"""Evaluate the saved DiDeMo checkpoints on all 1,003 original videos."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CODE = PROJECT
VIDEOS = PROJECT / "data/didemo/videos"
RESULTS = PROJECT / "results/didemo"
sys.path[:0] = [str(PROJECT / "src/shared"), str(ROOT), str(PROJECT / "src/didemo")]
CLIP = PROJECT / "weights/clip/ViT-B-32.pt"
EPOCHS = {"t2v": 22, "v2t": 16}
WEIGHTS = {
    "t2v": "77fbe767d4ddbcea60e4c354e366992280000eacaba49f4eeaec92505a7ab9c0",
    "v2t": "dba512d2ac51d13b2c944f478293464f9bdf6b5d1edeef5c600a0312cb3b956f",
}

os.chdir(CODE)

import torch
import numpy as np
import cv2
from config.all_config import AllConfig
from datasets.didemo_dataset import DIDEMODataset
from datasets.model_transforms import init_transform_dict
from datasets.video_capture import VideoCapture
from modules.metrics import sim_matrix_training, t2v_metrics, v2t_metrics
from modules.tokenization_clip import SimpleTokenizer
from model.model_factory import ModelFactory


class OriginalVideos(DIDEMODataset):
    """Use the original decoder and test transform, skipping the legacy cache write."""
    def __getitem__(self, index):
        path, caption, vid, start, end = self._get_vidpath_and_caption_by_index(index)
        frames, _ = VideoCapture.load_frames_from_segment(
            path, self.config.num_frames, start, end, self.config.video_sample_type)
        return {"video_id": vid, "video": self.img_transforms(frames), "text": caption}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(direction):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    cfg = SimpleNamespace(**json.loads((ROOT / (direction + "_config.json")).read_text()))
    cfg.videos_dir = str(VIDEOS)
    assert (cfg.dataset_name, cfg.metric, cfg.clip_arch, cfg.huggingface) == (
        "DiDeMo", direction, "ViT-B/32", False)
    assert (cfg.num_frames, cfg.video_sample_type, cfg.input_res, cfg.batch_size) == (
        64, "uniform", 224, 7)
    assert cfg.seed == 42 and cfg.n_visual_mu == 12 and cfg.n_txt_mu == 9
    weight = PROJECT / "weights/didemo" / direction / "model_best.pth"
    assert checksum(weight) == WEIGHTS[direction]
    assert checksum(CLIP) == "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    ids = (CODE / "data/didemo/test_list.txt").read_text().splitlines()
    assert len(ids) == len(set(ids)) == 1003
    assert set(ids) == {x.stem for x in VIDEOS.glob("*.mp4")}
    assert not list(VIDEOS.glob("*.part"))
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    tokenizer = SimpleTokenizer()
    data = OriginalVideos(cfg, split_type="test",
                          img_transforms=init_transform_dict(cfg.input_res)["clip_test"])
    expected = [data.iter2video_pairs_dict[i][0] for i in range(len(data))]
    assert len(expected) == 1003 and set(expected) == set(ids)
    loader = torch.utils.data.DataLoader(data, batch_size=cfg.batch_size, shuffle=False,
                                         num_workers=cfg.num_workers)
    with patch.object(AllConfig, "parse_args", return_value=cfg):
        model = ModelFactory.get_model(cfg).cuda()
    state = torch.load(weight, map_location="cpu", weights_only=True)
    assert int(state["epoch"]) == EPOCHS[direction]
    model.load_state_dict(state["state_dict"], strict=True)
    del state
    model.eval()
    print("Loaded", direction, "epoch", EPOCHS[direction], "parameters",
          sum(p.numel() for p in model.parameters()), flush=True)
    text_features, video_features, seen = [], [], []
    start = time.monotonic()
    with torch.no_grad():
        for step, batch in enumerate(loader, 1):
            batch["text"] = tokenizer(batch["text"], return_tensors="pt",
                                      padding=True, truncation=True).cuda()
            batch["video"] = batch["video"].cuda()
            text, video = model(batch, return_all_frames=True)
            text_features.append(text.cpu())
            video_features.append(video.cpu())
            seen.extend(batch["video_id"])
            if step == 1 or step % 5 == 0 or len(seen) == len(expected):
                print(f"{direction} {len(seen)}/{len(expected)} {time.monotonic()-start:.1f}s",
                      flush=True)
        assert seen == expected
        scores = sim_matrix_training(torch.cat(text_features), torch.cat(video_features),
                                     cfg.pooling_type)
        assert scores.shape == (1003, 1003) and torch.isfinite(scores).all()
        fn = t2v_metrics if direction == "t2v" else v2t_metrics
        metrics = {k: float(v) for k, v in fn(scores).items()}
        order = torch.argsort(scores if direction == "t2v" else scores.t(),
                              dim=-1, descending=True)
        ranks = torch.diagonal(torch.argsort(order, dim=-1)) + 1
        for k in [1, 5, 10]:
            assert int((ranks <= k).sum()) == round(metrics[f"R{k}"] * len(seen) / 100)
    report = dict(dataset="DiDeMo", direction=direction, epoch=EPOCHS[direction],
                  checkpoint_sha256=WEIGHTS[direction], backbone=cfg.clip_arch,
                  count=len(seen), source="original mp4", seed=cfg.seed,
                  batch_size=cfg.batch_size, workers=cfg.num_workers, frames=cfg.num_frames,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  elapsed_s=round(time.monotonic() - start, 2), metrics=metrics,
                  video_ids=seen, ranks=ranks.tolist())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"result_{direction}_{stamp}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(metrics), path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("direction", choices=EPOCHS)
    evaluate(parser.parse_args().direction)
