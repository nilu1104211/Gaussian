"""One backbone per process to keep the two upstream 'network' packages isolated."""
import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from plan import GROUPS, PANELS, PINNED, ROOT, SPLITS, checkpoint, config, output, read
import objectives
import worker
from engines import Engine
from weldset import Balanced, WeldTrain, digest, geometry


class Stages(torch.nn.Module):
    """Expose the same three training stages for L3 without changing checkpoint keys."""

    def __init__(self, net, baseline):
        super().__init__()
        self.net = net
        self.baseline = baseline

    @property
    def refinement_stage(self):
        return self.net.refinement_stage

    def forward(self, x):
        result = self.net(x)
        stages = result[0] if self.baseline else result
        if len(stages) != 3 or stages[-1].shape[1:] != (1024, 3):
            raise ValueError("Expected three local training stages")
        return stages


class Trial(Engine):
    def __init__(self, cfg, data, dest):
        super().__init__(cfg, data, dest)
        # For PU-CRN, let its own network.* imports win over PUCRN-Fluid's.
        sys.path.append(str(ROOT / "our/PUCRN-Fluid"))
        self.stages = Stages(self.net, self.name == "PU-CRN")
        self.l3 = cfg["l3"]
        self.merge = cfg["val_merge"]
        self.weight = 0.0

    def prepare(self, loader, state):
        if self.l3:
            self.geom = geometry(loader.dataset, 42)
            self.weight = (
                state["extra"]["lambda_curve"]
                if state
                else objectives.calibrate(self.stages, loader, self.geom)
            )
            if not math.isfinite(self.weight) or self.weight <= 0:
                raise ValueError("Invalid L3 weight")
        if state:
            self.net.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["extra"]["scheduler"])
        print("lambda_curve", self.weight, "validation merge", self.merge, flush=True)

    def update(self, batch, step):
        self.optimizer.zero_grad(set_to_none=True)
        if self.l3:
            cd, curve, fits = objectives.b_terms(self.stages, batch, self.geom)
            self.fits += int(fits)
            loss = cd + self.weight * curve
        else:
            x, y, w = (batch[k].cuda() for k in ("input", "gt", "weight"))
            loss = objectives.three_stage(self.stages(x.transpose(1, 2)), y, w)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        if step and step % self.interval == 0:
            self.scheduler.step()
        return loss.detach().item()

    @torch.no_grad()
    def predict(self, x):
        if self.merge == "fps":
            return super().predict(x)
        from frame import merge_frame, patch_candidates

        self.net.eval()
        y = merge_frame(x, patch_candidates(self.net, x), "anchored")
        if y.shape != (8192, 3) or not np.isfinite(y).all() or not np.array_equal(y[:2048], x):
            raise ValueError("Invalid anchored prediction")
        return y.astype("f4", copy=False)


def weights(state):
    return {k: state[k] for k in ("config", "model", "epoch", "val_cd")}


def train(args, cfg, dest):
    smoke = args.action == "smoke"
    last, best, final = [dest / (p + ".pth") for p in ("last", "best", "final")]
    state = None
    if not smoke:
        dest.mkdir(parents=True, exist_ok=True)
        if last.exists():
            state = worker.load(last, cfg)
            if state["epoch"] != len(state["history"]):
                raise IOError("Truncated history")
            if state["epoch"] == state["best_epoch"]:
                worker.save(weights(state), best)
            if state["best_epoch"] and worker.load(best, cfg)["epoch"] != state["best_epoch"]:
                raise IOError("Inconsistent best checkpoint")
        elif best.exists() or final.exists() or (dest / "epochs.csv").exists():
            raise IOError(f"Missing resume state in {dest}")
        worker.record(cfg, dest / "config.json")
    history = state["history"] if state else []
    best_epoch = state["best_epoch"] if state else 0
    best_cd = state["best_cd"] if state else math.inf
    stop = 1 if smoke else cfg["epochs"]
    if len(history) < stop:
        batch = cfg["batch_size"]
        data = WeldTrain(args.data, cfg["model"], 2 * batch if smoke else None)
        sampler = Balanced(data, cfg["seed"])
        loader = DataLoader(
            data,
            batch_size=batch,
            sampler=sampler,
            drop_last=True,
            generator=torch.Generator(),
            num_workers=0,
        )
        if len(loader) != (2 if smoke else 80) or (
            state and state["step"] != len(history) * len(loader)
        ):
            raise ValueError("Unexpected training step count")
        engine = Trial(cfg, args.data, dest)
        engine.prepare(loader, state)
        del state
        print(
            args.model,
            args.action,
            "batch",
            batch,
            "resume",
            len(history),
            "device",
            torch.cuda.get_device_name(),
            flush=True,
        )
        for epoch in range(len(history) + 1, stop + 1):
            start = time.monotonic()
            worker.seed(cfg["seed"] + epoch * 1009)
            loader.generator.manual_seed(cfg["seed"] + epoch)
            sampler.epoch = epoch
            engine.net.train()
            engine.fits = 0
            torch.cuda.reset_peak_memory_stats()
            if smoke:
                before = [p.detach().clone() for p in engine.net.parameters()]
            losses = [
                engine.update(item, (epoch - 1) * len(loader) + i) for i, item in enumerate(loader)
            ]
            if engine.l3 and not engine.fits:
                raise ValueError("No valid L3 fits")
            if smoke:
                if all(torch.equal(p, q) for p, q in zip(before, engine.net.parameters())):
                    raise ValueError("Optimizer did not update parameters")
                if not all(torch.isfinite(p).all() for p in engine.net.parameters()):
                    raise FloatingPointError("Nonfinite parameters")
            cd = None
            if smoke or epoch % cfg["val_every"] == 0 or epoch == stop:
                scores = [v for _, v in worker.frames(engine, args.data, "val", 1 if smoke else None)]
                if len(scores) != (1 if smoke else 81) or not np.isfinite(scores).all():
                    raise ValueError("Invalid validation scores")
                cd = float(np.mean(scores))
                if cd < best_cd:
                    best_epoch, best_cd = epoch, cd
            row = dict(
                epoch=epoch,
                step=epoch * len(loader),
                lr=engine.optimizer.param_groups[0]["lr"],
                train_loss=float(np.mean(losses)),
                val_CD_x1000=cd,
                valid_L3_fits=engine.fits,
                lambda_curve=engine.weight,
                seconds=round(time.monotonic() - start, 2),
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
            )
            print(args.model, row, flush=True)
            if smoke:
                # Also exercise the actual test merger without touching the test set.
                if engine.merge != "anchored":
                    engine.merge = "anchored"
                    list(worker.frames(engine, args.data, "val", 1))
                return
            history.append(row)
            small = dict(model=engine.net.state_dict(), config=cfg, epoch=epoch, val_cd=cd)
            extra = dict(scheduler=engine.scheduler.state_dict(), lambda_curve=engine.weight)
            worker.save(
                dict(
                    small,
                    history=history,
                    best_epoch=best_epoch,
                    best_cd=best_cd,
                    optimizer=engine.optimizer.state_dict(),
                    extra=extra,
                    step=row["step"],
                ),
                last,
            )
            if epoch == best_epoch:
                worker.save(small, best)
            worker.write_progress(dest, history, best_epoch, best_cd, "running")
    state = worker.load(last, cfg)
    if state["epoch"] != cfg["epochs"] or not best_epoch:
        raise ValueError("Unfinished training")
    worker.save(weights(state), final)
    worker.write_progress(dest, history, best_epoch, best_cd, "completed")


def test(args, cfg, dest):
    engine = Trial(cfg, args.data, dest)
    engine.merge = "anchored"
    for panel in PANELS:
        path = checkpoint(args.output, args.model, panel, args.fresh)
        if args.model in PINNED and not args.fresh:
            if digest(path) != PINNED[args.model][panel]:
                raise ValueError(f"Wrong archive file {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
        else:
            status = read(dest / "status.json")
            state = worker.load(path, cfg)
            if status["state"] != "completed" or (
                panel == "best" and state["epoch"] != status["best_epoch"]
            ):
                raise ValueError("Incomplete trial")
        if panel == "final" and state["epoch"] != 100:
            raise ValueError("Expected a fixed epoch-100 checkpoint")
        engine.net.load_state_dict(state["model"], strict=True)
        for split, subdir in SPLITS.items():
            folder = args.output / panel / subdir / args.model
            folder.mkdir(parents=True, exist_ok=True)
            print("Export", panel, args.model, split, flush=True)
            worker.export_test(args, engine, state, split, folder, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "test", "smoke"])
    p.add_argument("model", choices=GROUPS)
    p.add_argument("data", type=Path)
    p.add_argument("--small", action="store_true")
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    if args.small and args.action != "smoke":
        p.error("--small is only allowed for smoke")
    if args.action == "train" and args.model in PINNED and not args.fresh:
        p.error("Archived model. Use --fresh for all four.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    args.output = output(args.fresh)
    cfg = config(args.model, args.fresh, args.small)
    worker.seed(cfg["seed"])
    dest = args.output / "training" / args.model
    (test if args.action == "test" else train)(args, cfg, dest)


if __name__ == "__main__":
    main()
