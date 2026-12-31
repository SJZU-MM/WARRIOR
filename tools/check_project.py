"""Verify saved settings and import paths without importing torch or loading a model."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = json.loads((ROOT / "docs/runs.json").read_text(encoding="utf-8"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_run(name, inputs=False):
    run = RUNS[name]
    script = ROOT / run["entry"]
    config = json.loads((ROOT / run["config"]).read_text(encoding="utf-8"))
    code = script.read_text(encoding="utf-8")
    ms = name.startswith("msrvtt")
    require(config["dataset_name"] == ("MSRVTT" if ms else "DiDeMo"), name)
    for key, field in [("metric", "direction"), ("clip_arch", "arch"),
                       ("batch_size", "batch_size"), ("num_frames", "frames")]:
        require(config[key] == run[field], f"{name} inconsistent {key}")
    require(config["seed"] == 42 and config["video_sample_type"] == "uniform", name)
    require(config["huggingface"] is False and config["input_res"] == 224, name)
    digest_file = script.parent / "model_best.sha256"
    hashes = digest_file.read_text().strip() if digest_file.exists() else code
    require(run["checkpoint_sha256"] in hashes, f"{name} checkpoint ID")
    tree = ast.parse(code)
    # Use only the path declarations. Never run the evaluation or import its dependencies.
    scope = {"Path": Path, "__file__": str(script), "sys": sys}
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in {
            "ROOT", "PROJECT", "CODE", "VIDEOS", "CLIP", "WEIGHT", "RESULTS", "sys.path[:0]"
        }:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(script), "exec"), scope)
        if isinstance(node, ast.Expr) and ast.unparse(node).startswith("sys.path.insert("):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(script), "exec"), scope)
    require(scope["VIDEOS"] == ROOT / config["videos_dir"], name)
    require(scope["RESULTS"] == ROOT / config["output_dir"], name)
    if ms:
        require(scope["WEIGHT"].parent == ROOT / config["model_path"], name)
    variant = "msrvtt_" + name.split("_")[1] if ms else "didemo"
    targets = {
        "config.all_config": script.parent,
        "model.clip_transformer": ROOT / "src" / variant,
        "model.clip_model": ROOT / "src" / variant,
        "modules.metrics": ROOT / "src/shared",
        "datasets.video_capture": ROOT / "src" / ("msrvtt" if ms else "didemo"),
    }
    for module, parent in targets.items():
        spec = importlib.util.find_spec(module)
        expected = parent / (module.replace(".", "/") + ".py")
        require(spec is not None and Path(spec.origin).resolve() == expected, module)
    # The training process shares the model implementation, with a separate trainer per dataset.
    train_group = "msrvtt" if ms else "didemo"
    trainer = importlib.util.find_spec("trainer.trainer")
    require(trainer and Path(trainer.origin) == ROOT / "src" / train_group / "trainer/trainer.py",
            "Trainer resolution")
    cfg = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(ROOT / "train.py"), name, "--show-config"], cwd=ROOT
    ))
    for key in ("dataset_name", "clip_arch", "metric", "num_frames", "input_res",
                "video_sample_type", "n_visual_mu", "n_txt_mu", "seed"):
        require(cfg[key] == config[key], f"{name} training setting {key}")
    require(cfg["batch_size"] == 10 and cfg["load_epoch"] is None, "Training defaults")
    pending, seen = [script, ROOT / "src" / train_group / "train.py"], set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            for module in names:
                if module.split(".")[0] in {"model", "config", "modules", "datasets", "trainer"}:
                    spec = importlib.util.find_spec(module)
                    require(spec is not None and ROOT in Path(spec.origin).resolve().parents, module)
                    pending.append(Path(spec.origin))
    if inputs:
        required = [ROOT / "data/CLIP/bpe_simple_vocab_16e6.txt.gz", scope["CLIP"],
                    ROOT / config["model_path"] / "model_best.pth"]
        required += ([ROOT / "data/MSRVTT/MSRVTT_data.json", ROOT / "data/MSRVTT/MSRVTT_JSFUSION_test.csv"]
                     if ms else [ROOT / "data/didemo/test_list.txt", ROOT / "data/didemo/test_data.json"])
        missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(", ".join(missing))
        import csv
        with required[4 if ms else 3].open(encoding="utf-8-sig") as stream:
            ids = [row["video_id"] for row in csv.DictReader(stream)] if ms else stream.read().splitlines()
        require(len(ids) == len(set(ids)) == run["samples"], "Check the split")
        actual = {p.stem for p in scope["VIDEOS"].glob("*.mp4") if p.stat().st_size}
        require(set(ids) <= actual and (ms or set(ids) == actual), "Check the MP4 files")
        h = hashlib.sha256()
        with required[2].open("rb") as stream:
            for chunk in iter(lambda: stream.read(4194304), b""):
                h.update(chunk)
        require(h.hexdigest() == run["checkpoint_sha256"], "Unexpected checkpoint")
    print(f"OK  {name}  {len(seen)} modules  {run['samples']} samples  epoch {run['epoch']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=list(RUNS) + ["all"], default="all", nargs="?")
    parser.add_argument("--inputs", action="store_true", help="Also require external data and checkpoints")
    args = parser.parse_args()
    if args.run == "all":
        for path in ROOT.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        for name in RUNS:
            subprocess.run([sys.executable, "-B", __file__, name] +
                           (["--inputs"] if args.inputs else []), check=True)
    else:
        check_run(args.run, args.inputs)
