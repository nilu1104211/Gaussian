"""Shared Phys-Liquid data and reproducibility helpers from this checkout."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPARE = ROOT / "compare"
METRICS = COMPARE / "phys_liquid"
sys.path.extend([str(METRICS), str(COMPARE)])
