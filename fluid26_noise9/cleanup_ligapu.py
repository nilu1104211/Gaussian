"""Remove only the interrupted Fluid25 clean LiGAPU fluid run, on the server."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch

OLD = Path("/home/zk/Gaussian/compare/phys-liquid-runs/fluid25-ligapu-4x-v1")
FILES = {"config.json", "epochs.csv", "best.pth", "best_val_frames.csv", "last.pth"}
ALLOWED = FILES | {name + ".part" for name in FILES}


def candidates(root):
    folder = root / "fluid/LiGAPU"
    if folder.resolve() != folder:
        raise RuntimeError("拒绝通过链接清理")
    if not folder.exists():
        return []
    if (root/"fluid/protocol.json").exists() or (root/"fluid/summary.csv").exists():
        raise RuntimeError("流体已有评测报告，保留原结果")
    files = list(folder.iterdir())
    for p in files:
        if (p.name not in ALLOWED or not p.is_file() or p.is_symlink()
                or p.stat().st_nlink != 1 or p.stat().st_dev != root.stat().st_dev):
            raise RuntimeError(f"发现完成标志、链接或未识别文件，保留原结果 {p}")
    cfg = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    if (cfg.get("dataset"), cfg.get("model"), cfg.get("protocol"), cfg.get("epochs")) != (
            "fluid", "LiGAPU", "fluid25-ligapu-clean4x-v1", 100):
        raise RuntimeError("旧实验配置不匹配")
    state = torch.load(folder/"last.pth", map_location="cpu", weights_only=True)
    hist = state["history"]
    if (state["config"] != cfg or len(hist) >= cfg["epochs"]
            or [r["epoch"] for r in hist] != list(range(1, len(hist) + 1))):
        raise RuntimeError("流体训练已完成或断点不匹配，保留原结果")
    print("旧版流体 LiGAPU 已完成轮数", len(hist), "本轮已用样本数", (state.get("progress") or {}).get("seen", 0))
    return sorted(files, key=lambda p: p.name in ("config.json", "last.pth"))


def main():
    import fcntl

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="删除核验通过的旧流体半成品")
    args = parser.parse_args()
    if OLD.resolve() != OLD or Path.cwd() != OLD.parents[2]:
        raise SystemExit("请在服务器 /home/zk/Gaussian 运行，不使用路径链接")
    if not (OLD/"fluid/LiGAPU").exists():
        print("没有待清理的旧流体 LiGAPU 任务")
        return
    with ExitStack() as stack:
        for name in (".queue.lock", "train.lock"):
            lock = OLD/name
            if not lock.is_file() or lock.is_symlink():
                raise SystemExit(f"缺少原队列锁或锁路径异常 {lock}")
            f = stack.enter_context(lock.open("rb"))
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("旧 LiGAPU 队列仍在运行，未清理") from None
        files = candidates(OLD)
        for p in files:
            print(p)
        if not args.apply:
            print("仅预览，未删除文件")
            return
        status = OLD/"status.json"
        if status.is_symlink() or not status.is_file():
            raise SystemExit("旧队列状态文件异常，未清理")
        report = json.loads(status.read_text(encoding="utf-8-sig"))
        if report["jobs"].get("fluid/LiGAPU") == "completed":
            raise SystemExit("旧流体任务标记为完成，未清理")
        report["jobs"]["fluid/LiGAPU"] = "removed_unfinished"
        tmp = OLD/f".cleanup-{os.getpid()}.json"
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        try:
            for p in files:
                p.unlink()
            (OLD/"fluid/LiGAPU").rmdir()
            tmp.replace(status)
        finally:
            tmp.unlink(missing_ok=True)
        print("已清理旧流体 LiGAPU，熔池结果和新队列均保留")


if __name__ == "__main__":
    main()
