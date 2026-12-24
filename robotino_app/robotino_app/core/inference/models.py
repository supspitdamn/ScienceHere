"""Four pretrained stages of the neurophysical cascade."""

import torch
from torch import nn
from pathlib import Path
from robotino_app.core.inference.config import (MODEL_DIR,
                                                MLP_CONFIGS,
                                                INPUT_COLUMNS,
                                                DELTAS,
                                                SURFACES)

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

    def forward(self, inputs: torch.Tensor):
        surfaces = inputs[3:]

        velocities = torch.cat([self.velocity(torch.cat((inputs[i:i+1], surfaces), dim=0)) for i in range(3)], dim=0)

        currents = self.current(torch.cat((velocities, surfaces), dim=0))
        slips = self.slippage(torch.cat((currents, velocities, surfaces), dim=0))
        delta = self.delta(torch.cat((velocities, slips, surfaces), dim=0))

        return velocities, currents, slips, delta




def load_weights(config: dict = MLP_CONFIGS, path: Path = MODEL_DIR, device : str = "cpu") -> list[MLP | MLP_NORM]:

    if device.startswith("cuda") and not torch.cuda.is_available():

        print("CUDA не поддерживается. Продолжаем выполнение на CPU")
        device = "cpu"

    if not path.exists():

        raise FileNotFoundError(f"Папка не существует. Доступа к весам модели нет по пути:\n{path}")

    mlps: list[MLP | MLP_NORM] = []

    for key, (stage_name, params) in config.items():

        stage_name = stage_name + ".pth"
        tmp_path = path / stage_name

        if not tmp_path.exists():

            raise FileNotFoundError(f"Файл весов не найден: {tmp_path}")

        checkpoint = torch.load(tmp_path, map_location=device)
        weights = checkpoint["model"] if "model" in checkpoint else checkpoint

        model = None

        if key == "delta":
            model = MLP_NORM(*params).to(device).eval()
            model.load_state_dict(weights)
        else:
            model = MLP(*params).to(device).eval()
            model.load_state_dict(weights)

        mlps.append(model)

    return mlps
