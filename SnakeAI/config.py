death_loss = -30

# Where to run training and inference:
#   "auto" -> use the GPU if one is available, otherwise the CPU
#   "gpu"  -> force the GPU (falls back to the CPU with a warning
#             if no GPU is available)
#   "cpu"  -> force the CPU
#
# This can also be overridden per run:
#   python train.py --device gpu
#   python train.py --device cpu
device = "auto"
