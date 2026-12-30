"""LiGAPU on the fixed 4x weld and Phys-Liquid splits."""

# The largest preflight uses two batches out of the 64 training patches.
# All supported sizes leave either zero or at least two patches for SE BatchNorm.
BATCH_SIZES = (2, 4, 8, 16, 20, 24)
DEFAULT_BATCH = 20
