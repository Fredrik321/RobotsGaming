
import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self, input_size=11, hidden_size=256, output_size=3):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, 128),
            nn.ReLU(),

            nn.Linear(128, output_size)
        )

    def forward(self, x):

        return self.network(x)


class DQNCnn(nn.Module):
    """CNN used for the full-board observation (state_mode = "grid").

    Input is a (batch, 3, rows, cols) float tensor with three
    0/1 channels: head, body and food.
    """

    def __init__(
        self,
        in_channels=3,
        grid_shape=(30, 30),
        output_size=3
    ):

        super().__init__()

        self.grid_shape = tuple(grid_shape)

        self.features = nn.Sequential(

            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            # Downsample the board so the dense head stays small
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        # Work out the flattened size for this board size
        with torch.no_grad():
            dummy = torch.zeros(
                1, in_channels, *self.grid_shape
            )
            flatten_size = self.features(dummy).flatten(1).shape[1]

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_size, 512),
            nn.ReLU(),
            nn.Linear(512, output_size)
        )

    def forward(self, x):

        return self.head(self.features(x))
