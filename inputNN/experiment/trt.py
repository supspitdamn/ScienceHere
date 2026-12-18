import argparse
from pathlib import Path
from RNN.trt import chunk_split
from best_NPM_config.config import CURRENTS, DELTAS, MODEL_DIR, SLIPS, VELOCITIES, model_io
from best_NPM_config.inference import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

@torch.inference_mode()
def autoregressive_forecast(model, frame, features, targets, start, steps, window):
    device = next(model.parameters()).device
    values = frame[features].to_numpy(dtype=np.float32, copy=True)
    target_indices = [features.index(name) for name in targets]
    predictions = []
    first_step = start + window
    for step in range(first_step, min(first_step + steps, len(values))):
        batch = torch.from_numpy(values[step - window:step]).unsqueeze(0).to(device)
        prediction = model(batch).cpu().numpy()[0]
        if len(targets) == 2:
            norm = np.linalg.norm(prediction)
            if norm > 1e-6:
                prediction /= norm
        values[step, target_indices] = prediction
        predictions.append(prediction)
    return np.stack(predictions)


def main(default_model=None):
    parser = argparse.ArgumentParser(description="Сравнение авторегрессии LSTM с измерениями.")
    parser.add_argument("model", nargs="?" if default_model else None, default=default_model,
                        choices=("x", "y", "phi"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--chunk", help="значение unique_chunk_key")
    parser.add_argument("--start", type=int, default=0, help="индекс начала окна внутри чанка")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/autoregression"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    features, targets, window = model_io(args.model, args.model_dir)
    dynamic = list(DELTAS + VELOCITIES + SLIPS + CURRENTS)
    df = pd.read_csv(args.data)
    for name, function in (("sin(ang)", np.sin), ("cos(ang)", np.cos)):
        if name not in df:
            df[name] = function(df["ang"])
    train, _ = chunk_split(
        df, strat="surf_copy", group_cols=["movedir", "speedamp", "surf_copy", "unique_chunk_key"],
        target_cols=targets, train_size=0.7,
    )
    if args.chunk is None:
        print("Доступные чанки:", ", ".join(map(str, train["unique_chunk_key"].unique()[:10])))
        args.chunk = input("Введите ключ чанка: ").strip()
    chunk = train[train["unique_chunk_key"].astype(str) == args.chunk]
    if chunk.empty:
        parser.error(f"Чанк {args.chunk} отсутствует в обучающей части.")
    if args.start < 0 or args.start + window >= len(chunk) or args.steps < 1:
        parser.error("После окна истории должна оставаться хотя бы одна строка для прогноза.")

    scaled = chunk.copy()
    scaled[dynamic] = StandardScaler().fit(train[dynamic]).transform(chunk[dynamic])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, args.model_dir, device)
    prediction = autoregressive_forecast(
        model, scaled, features, targets, args.start, args.steps, window,
    )
    history = chunk[targets].iloc[args.start:args.start + window].to_numpy()
    truth = chunk[targets].iloc[args.start + window:args.start + window + len(prediction)].to_numpy()

    fig, axes = plt.subplots(len(targets), 1, figsize=(10, 4 * len(targets)), squeeze=False)
    for index, name in enumerate(targets):
        ax = axes[index, 0]
        ax.plot(range(window), history[:, index], label="История")
        steps = range(window, window + len(prediction))
        ax.plot(steps, truth[:, index], "--", label="Измерения")
        ax.plot(steps, prediction[:, index], label="Прогноз")
        ax.set_title(name)
        ax.set_xlabel("Шаг")
        ax.legend()
        ax.grid(True)
        print(f"{name} | MAE: {mean_absolute_error(truth[:, index], prediction[:, index]):.4f} | "
              f"RMSE: {np.sqrt(mean_squared_error(truth[:, index], prediction[:, index])):.4f}")
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"pure_forecast_{args.model}.png"
    fig.savefig(output)
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"График сохранён в {output}")


if __name__ == "__main__":
    main()
