"""Evaluate both validation choices and epoch 100 without changing the training fingerprint."""
import argparse
import os
from pathlib import Path
import shutil

from settings import ARMS, OUT, config, digest, plan, read

# Report suffix, checkpoint stem, key in selection.json.
CHOICES = (("_cd", "best_cd", "cd"), ("_joint", "best_joint", "joint"), ("_100", "final", "final"))


def checkpoints(dest, name):
    selection = read(dest / "selection.json")
    for suffix, stem, rule in CHOICES:
        item = selection[rule]
        path = dest / (stem + ".pth")
        if digest(path) != item["sha256"]:
            raise ValueError(f"Selected checkpoint changed: {path}")
        yield name + suffix, path, item["epoch"]


def evaluate(data, name):
    import torch
    from fit import Trial, predict, worker

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    worker.seed(42)
    cfg = config(name)
    engine = Trial(cfg, data, OUT)
    done = {}
    for label, path, epoch in checkpoints(OUT / name, name):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["epoch"] != epoch:
            raise ValueError(f"Unexpected checkpoint {path}")
        engine.net.load_state_dict(state["model"], strict=True)
        for split in plan.SPLITS:
            target = OUT / "predictions" / split / (label + ".npy")
            key = split, digest(path)
            if key in done:
                # Ensure identical selected epochs use identical predictions, even on CUDA.
                for ext in (".npy", ".json"):
                    tmp = target.with_suffix(".tmp")
                    shutil.copyfile(done[key].with_suffix(ext), tmp)
                    os.replace(tmp, target.with_suffix(ext))
            else:
                predict(engine, data, split, target, path)
                done[key] = target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=ARMS)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.name)
