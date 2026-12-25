"""Locate the exact frozen checkpoints without importing torch or touching the GPU."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"compare/phys-liquid-runs"
BUNDLE = ROOT/"fluid_ablation/weights"
PROCESSED = Path("/home/zk/fluid_resampling/processed")
REFERENCES = {
    "PU95": ("6335280a70c482e23598811fe4e42377ff25482731b2475cbd3def89c086adc7",
             ROOT/"compare/phys-liquid-training-runs/fluid-three-v2/PU-CRN/best.pth"),
    "B": ("b7f7db1ac7cdc1832ff5befaba618b4f359574cc60b415073de9d316f9545d22",
          RUNS/"fluid10-bcd/B/train/epoch_50.pth", RUNS/"fluid10-bcd/B/test/best.pth",
          ROOT/"fluid19/assets/epoch_50.pth"),
    "Refine23": ("5ebef781a560a27c2a2b9e79db6bea6c819ebfde38bc4f2ceef77bd16671e5d1",
                 RUNS/"refine23-v1/fluid/refine/best.pth"),
}


def verified(name):
    expected, *paths = REFERENCES[name]
    paths.append(BUNDLE/f"{name}.pth")
    for path in paths:
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            return path
    raise FileNotFoundError(f"Missing or changed {name}. Restore {paths[0]} or copy it to {paths[-1]}")
