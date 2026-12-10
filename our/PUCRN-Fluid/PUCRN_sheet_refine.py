"""Combined ablation: exactly the observed Stage 2 and chart-constrained Stage 3."""
from PUCRN_same_sheet import ObservedGaussian
from PUCRN_surface_refine import CRNet as SurfaceRefineNet


class CRNet(SurfaceRefineNet):
    gaussian_stage = ObservedGaussian
