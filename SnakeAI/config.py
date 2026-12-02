death_loss = -30
move_loss = -0.01
apple_reward = 10

epochs = 5000
model_name = "Epsilon_Copper"
GRID_EXPANSION_ENABLED = False
GRID_EXPANSION_FACTOR = 1.2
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
