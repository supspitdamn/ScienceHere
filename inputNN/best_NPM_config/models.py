"""Four pretrained stages of the neurophysical cascade."""

import torch
from torch import nn


def _linear_layers(widths):
    layers = nn.ModuleList()
    for index, (input_dim, output_dim) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(input_dim, output_dim))
        if index < len(widths) - 2:
            layers.append(nn.ReLU())
    return layers


class MLP(nn.Module):
    def __init__(self, *widths):
        super().__init__()
        self.__layers = _linear_layers(widths)

    def forward(self, inputs):
        for layer in self.__layers:
            inputs = layer(inputs)
        return inputs


class MLP_NORM(nn.Module):
    def __init__(self, *widths):
        super().__init__()
        self.__layers = _linear_layers(widths)
        self.input_norm = nn.LayerNorm(widths[0])

    def forward(self, inputs):
        inputs = self.input_norm(inputs.float())
        for layer in self.__layers:
            inputs = layer(inputs)
        return inputs


class NPM(nn.Module):
    def __init__(self, velocity, current, slippage, delta):
        super().__init__()
        self.velocity = velocity
        self.current = current
        self.slippage = slippage
        self.delta = delta

    def forward(self, inputs):
        surfaces = inputs[:, 3:]
        velocities = torch.cat([
            self.velocity(torch.cat((setpoint, surfaces), dim=1))
            for setpoint in inputs[:, :3].split(1, dim=1)
        ], dim=1)
        currents = self.current(torch.cat((velocities, surfaces), dim=1))
        slips = self.slippage(torch.cat((currents, velocities, surfaces), dim=1))
        return self.delta(torch.cat((velocities, slips, surfaces), dim=1))
