death_loss = -10
move_loss = -0.01
apple_reward = 10

epochs = 10000
model_name = "Epsilon_Iron"

# Board size in cells (the board is always square):
#   grid_size = 5  -> a small 5x5 board
#   grid_size = 20 -> the current default board
#   grid_size = 30 -> the original board size
# The cell size adapts automatically so the game window stays
# roughly 600x600 pixels no matter the board size. Must be at
# least 4, because the snake starts 3 cells long.
#
# Can also be picked per run:
#   python train.py --grid 5
grid_size = 20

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

# Discount factor: how far ahead the agent plans (per step).
# 0.9 is fairly short-sighted (~15 steps); 0.95-0.99 gives a
# longer planning horizon, which especially helps the 'grid'
# mode avoid trapping itself. Keep this the same across runs
# you want to compare!
gamma = 0.99

# What the agent is allowed to see (observation space):
#   "classic" -> 11 booleans: danger one cell straight/right/left,
#                moving direction, food quadrant flags (original)
#   "compact" -> 24 values: classic plus danger 2 and 3 cells ahead,
#                real food distances, snake length, tail direction
#   "grid"    -> the entire board as 3 channels (head/body/food),
#                processed by a CNN. Much higher training cost, and
#                it needs roughly 0.5-1 GB RAM for the replay buffer.
#
# Can also be picked per run:
#   python train.py --state compact
#   python train.py --state grid
state_mode = "compact"
