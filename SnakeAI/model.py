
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
