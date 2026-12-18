"""Architectures shared by inference and the training scripts."""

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
        self.struct = widths
        self.__layers = _linear_layers(widths)

    def forward(self, inputs):
        for layer in self.__layers:
            inputs = layer(inputs)
        return inputs


class MLP_NORM(nn.Module):
    def __init__(self, *widths):
        super().__init__()
        self.struct = widths
        self.__layers = _linear_layers(widths)
        self.input_norm = nn.LayerNorm(widths[0])

    def forward(self, inputs):
        inputs = self.input_norm(inputs.float())
        for layer in self.__layers:
            inputs = layer(inputs)
        return inputs


class ROBLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs):
        sequence, _ = self.lstm(self.input_norm(inputs))
        return self.fc(sequence[:, -1, :])


def run_mlp_stages(model, inputs):
    surfaces = inputs[:, 3:7]
    velocities = torch.cat([
        stage(torch.cat((inputs[:, index:index + 1], surfaces), dim=1))
        for index, stage in enumerate(model.stage_1)
    ], dim=1)
    currents = model.stage_2(torch.cat((velocities, surfaces), dim=1))
    slips = model.stage_3(torch.cat((currents, velocities, surfaces), dim=1))
    deltas = model.stage_4(torch.cat((velocities, slips, surfaces), dim=1))
    return deltas, slips, currents, velocities


class NPM(nn.Module):
    def __init__(self, stages):
        super().__init__()
        velocities, self.stage_2, self.stage_3, self.stage_4 = stages
        self.stage_1 = nn.ModuleList(velocities)

    def forward(self, inputs):
        return run_mlp_stages(self, inputs)


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.relu = nn.LeakyReLU(0.01)
        self.ln2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, inputs):
        hidden = self.relu(self.linear1(self.ln1(inputs)))
        return self.relu(self.linear2(self.ln2(hidden)) + inputs)


class MLP_RES(nn.Module):
    def __init__(self, in_features, hidden_dim, num_blocks, out_features):
        super().__init__()
        self.input_norm = nn.LayerNorm(in_features)
        self.in_proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LeakyReLU(0.01))
        self.struct = [in_features, hidden_dim, num_blocks, out_features]
        self.res_blocks = nn.ModuleList(ResBlock(hidden_dim) for _ in range(num_blocks))
        self.out_proj = nn.Linear(hidden_dim, out_features)

    def forward(self, inputs):
        inputs = self.in_proj(self.input_norm(inputs.float()))
        for block in self.res_blocks:
            inputs = block(inputs)
        return self.out_proj(inputs)
