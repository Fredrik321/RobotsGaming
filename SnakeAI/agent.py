
from sys import prefix

import torch
import os 
import torch.nn as nn
import torch.optim as optim

import random
from collections import deque

import numpy as np

import config
from model import DQN, DQNCnn

save_prefix = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa"]
save_suffix = ["Gold", "Diamond", "Silver", "Iron", "Copper", "Bronze", "Tin", "Platinum", "Cobalt", "Nickel"]
base_folder = "models"

# Observation spaces the agent understands:
#   "classic" -> 11-value feature vector (MLP)
#   "compact" -> 24-value feature vector (MLP)
#   "grid"    -> full board as 3 channels (CNN)
VALID_STATE_MODES = ("classic", "compact", "grid")

# Input sizes of the flat (MLP) observation modes
STATE_SIZES = {"classic": 11, "compact": 24}


def resolve_device(preference=None):
    """Turn a device preference into a torch.device.

    Accepted values:
        "auto" -> GPU if one is available, otherwise CPU
        "gpu"  -> force the GPU (falls back to CPU if unavailable)
        "cpu"  -> force the CPU

    "cuda" and "rocm" are accepted as aliases for "gpu".
    If no preference is given, the "device" setting in config.py is used.
    """

    if preference is None:
        preference = config.device

    preference = str(preference).lower().strip()

    if preference == "cpu":
        print("Device: CPU (forced)")
        return torch.device("cpu")

    gpu_requested = preference in ("gpu", "cuda", "rocm")

    if preference == "auto" or gpu_requested:

        if torch.cuda.is_available():
            print("GPU detected:", torch.cuda.get_device_name(0))

            if torch.version.hip is not None:
                print("ROCm version:", torch.version.hip)

            return torch.device("cuda")

        if gpu_requested:
            print("WARNING: GPU requested but PyTorch cannot find one.")
            print("You may have a CPU-only PyTorch build installed.")
            print("Check with: python test.py")
            print("Falling back to CPU.")
        else:
            print("No GPU available - using CPU")

        return torch.device("cpu")

    raise ValueError(
        f"Unknown device '{preference}'. Use 'auto', 'gpu' or 'cpu'."
    )


class Agent:

    def __init__(self, device=None, state_mode=None, grid_shape=None):

        self.gamma = config.gamma
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay_steps = 100000

        self.learning_rate = 0.001

        self.batch_size = 256
        self.memory_size = 100000

        self.memory = deque(maxlen=self.memory_size)

        self.device = resolve_device(device)
        print("Using device:", self.device)

        # Model folder is created lazily in save(), so running the
        # agent without training (e.g. play.py) leaves no empty folders
        self.model_folder = None

        # Observation space this agent is built for.
        # Falls back to the state_mode setting in config.py
        if state_mode is not None:
            self.state_mode = state_mode
        else:
            self.state_mode = config.state_mode

        if self.state_mode not in VALID_STATE_MODES:
            raise ValueError(
                f"Unknown state mode '{self.state_mode}'. "
                f"Use one of: {', '.join(VALID_STATE_MODES)}."
            )

        # Board size in cells (rows, cols).
        # Only used by the 'grid' state mode
        self.grid_shape = (
            tuple(grid_shape) if grid_shape is not None else None
        )

        # Build the network that matches the observation space
        self._build_models()

        self.loss_function = nn.SmoothL1Loss()

        self.steps_done = 0
        self.learn_steps = 0

    def _new_model(self):
        """Create a fresh network for the current state mode."""

        if self.state_mode == "grid":

            # Default to the standard 30x30 board
            grid_shape = (
                self.grid_shape if self.grid_shape is not None
                else (30, 30)
            )

            return DQNCnn(grid_shape=grid_shape).to(self.device)

        return DQN(
            input_size=STATE_SIZES[self.state_mode]
        ).to(self.device)

    def _build_models(self):
        """(Re)create the main and target networks plus optimizer."""

        # Main network
        self.model = self._new_model()

        # Target network
        self.target_model = self._new_model()
        self.target_model.load_state_dict(
            self.model.state_dict()
        )

        self.target_model.eval()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

    def create_model_name(self):

        prefix = random.choice(save_prefix)
        suffix = random.choice(save_suffix)

        return f"{prefix}_{suffix}"
    def get_action(self, state, explore=True):

        if explore:
            self.steps_done += 1

            self.epsilon = max(
                self.epsilon_min,
                1.0 - self.steps_done / self.epsilon_decay_steps
            )

            if random.random() < self.epsilon:
                return random.randrange(3)

        # Works for flat numpy states (classic/compact) and
        # full-board states (grid) alike
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state_tensor)

        return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )
        
  

    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        # Sample random experiences
        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        # States are stored as numpy arrays, so stacking them
        # first is much faster than torch.tensor(list-of-lists).
        # Grid states are uint8 and become 0.0/1.0 after .float()
        states = torch.from_numpy(
            np.stack(states)
        ).to(self.device).float()

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.from_numpy(
            np.stack(next_states)
        ).to(self.device).float()

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        # Current Q-values
        current_q = self.model(states).gather(
            1, actions
        ).squeeze(1)

        # Target Q-values
        with torch.no_grad():

            next_q = self.target_model(next_states).max(
                dim=1
            )[0]

            target_q = rewards + self.gamma * next_q * (1 - dones)

        # Calculate loss
        loss = self.loss_function(
            current_q,
            target_q
        )

        # Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=10
        )

        self.optimizer.step()

        # Update target network periodically
        self.learn_steps += 1

        if self.learn_steps % 1000 == 0:

            self.target_model.load_state_dict(
                self.model.state_dict()
            )

    def create_model_folder(self):

        os.makedirs(base_folder, exist_ok=True)

        folder_name = self.create_model_name()
        folder_path = os.path.join(base_folder, folder_name)

        while os.path.exists(folder_path):
            folder_name = self.create_model_name()
            folder_path = os.path.join(base_folder, folder_name)

        os.makedirs(folder_path)

        return folder_path

    def save(self):

        # Only create the model folder when actually saving
        # a model, i.e. when training is finished
        if self.model_folder is None:
            self.model_folder = self.create_model_folder()

        pathname = os.path.join(self.model_folder, "model.pth")

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "target_state_dict": self.target_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "steps_done": self.steps_done,
                "learn_steps": self.learn_steps,
                "epsilon": self.epsilon,
                "state_mode": self.state_mode,
                "grid_shape": self.grid_shape
            },
            pathname
        )

        print("Model saved:", pathname)

    
    def load(self, filename="model.pth"):

        checkpoint = torch.load(
            filename,
            map_location=self.device,
            weights_only=True
        )

        # Adapt to the observation space this model was trained
        # with. Older checkpoints without this info are 'classic'
        checkpoint_mode = checkpoint.get("state_mode", "classic")

        if checkpoint_mode not in VALID_STATE_MODES:
            raise ValueError(
                f"Checkpoint has unknown state mode '{checkpoint_mode}'."
            )

        checkpoint_grid = checkpoint.get("grid_shape")
        checkpoint_grid = (
            tuple(checkpoint_grid) if checkpoint_grid else None
        )

        # Rebuild the networks when the checkpoint does not match
        # the agent's current state mode
        if (
            checkpoint_mode != self.state_mode
            or checkpoint_grid != self.grid_shape
        ):

            self.state_mode = checkpoint_mode
            self.grid_shape = checkpoint_grid
            self._build_models()

            print("Agent switched to state mode:", self.state_mode)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.target_model.load_state_dict(
            checkpoint["target_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.steps_done = checkpoint["steps_done"]
        self.learn_steps = checkpoint["learn_steps"]
        self.epsilon = checkpoint["epsilon"]

        print("Model loaded:", filename)


