"""Select one of the six training configurations from the original projects."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
RUNS = json.loads((ROOT / "docs/runs.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=sorted(RUNS))
    parser.add_argument("--show-config", action="store_true",
                        help="Print the original training settings without importing torch.")
    args, extra = parser.parse_known_args()
    os.chdir(ROOT)
    name = args.run
    run = RUNS[name]
    dataset = name.split("_")[0]
    variant = name.rsplit("_", 1)[0]
    experiment = (ROOT / run["entry"]).parent
    if name == "didemo_v2t":
        experiment = experiment / "v2t"
    paths = [ROOT / "src/shared", experiment, ROOT / "src" / variant]
    if dataset != variant:
        paths.append(ROOT / "src" / dataset)
    sys.path[:0] = [str(p) for p in paths]
    sys.argv = [sys.argv[0], "--exp_name", name] + extra
    from config.all_config import AllConfig
    cfg = AllConfig()
    if (cfg.metric, cfg.clip_arch, cfg.dataset_name) != (
        run["direction"], run["arch"], "DiDeMo" if dataset == "didemo" else "MSRVTT"
    ):
        parser.error("Choose the matching run instead of overriding the dataset, metric or backbone.")
    if args.show_config:
        print(json.dumps(vars(cfg), ensure_ascii=False, indent=2))
        return
    if not cfg.exp_name or Path(cfg.exp_name).name != cfg.exp_name or cfg.exp_name in {".", ".."}:
        parser.error("--exp_name must be a single directory name.")
    if cfg.load_epoch is not None and dataset != "didemo":
        parser.error("The original MSR-VTT training entry does not support --load_epoch.")
    destination = Path(cfg.model_path)
    if cfg.load_epoch is None and destination.exists() and any(destination.iterdir()):
        parser.error(f"{destination} is not empty. Use a different --exp_name.")
    destination.mkdir(parents=True, exist_ok=True)
    if not cfg.no_tensorboard:
        Path(cfg.tb_log_dir).mkdir(parents=True, exist_ok=True)
    runpy.run_path(str(ROOT / "src" / dataset / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
