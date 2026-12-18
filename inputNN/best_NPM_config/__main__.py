import argparse
from pathlib import Path

from .config import MODEL_DIR, MODEL_NAMES, SURFACES, model_io


def predict_csv(args):
    import numpy as np
    import pandas as pd
    import torch

    from .inference import load_model

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Выберите --device cpu.")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Укажите другой путь для выходного CSV.")
    if args.batch_size < 1:
        raise ValueError("--batch-size должен быть больше нуля.")

    inputs, outputs, window = model_io(args.model, args.model_dir)
    frame = pd.read_csv(args.input, sep=args.sep, encoding=args.encoding)
    columns = [
        name.replace("type_", "type__", 1)
        if name in SURFACES and name not in frame else name
        for name in inputs
    ]
    missing = [expected for expected, column in zip(inputs, columns) if column not in frame]
    if missing:
        raise ValueError("В CSV отсутствуют столбцы: " + ", ".join(missing))
    # RobotDataset trains recurrent models against the row after the window.
    first_prediction = window if window > 1 else 0
    if len(frame) <= first_prediction:
        raise ValueError(f"В CSV должно быть не менее {first_prediction + 1} строк.")
    values = frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Входные признаки должны содержать конечные числа.")

    prediction_columns = ["pred_" + name for name in outputs]
    if any(column in frame for column in prediction_columns):
        raise ValueError("Входной CSV уже содержит столбцы прогноза выбранной модели.")
    model = load_model(args.model, args.model_dir, device)
    predictions = []
    starts = np.arange(len(frame) - first_prediction)
    with torch.inference_mode():
        for start in range(0, len(starts), args.batch_size):
            batch_starts = starts[start:start + args.batch_size]
            if window == 1:
                batch = values[batch_starts]
            else:
                batch = values[batch_starts[:, None] + np.arange(window)]
            result = model(torch.from_numpy(batch).to(device))
            if args.model == "cascade":
                result = torch.cat(result[::-1], dim=1)
            predictions.append(result.cpu().numpy())

    result = pd.DataFrame(
        np.concatenate(predictions), columns=prediction_columns, index=frame.index[first_prediction:],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.join(result).to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Прогноз сохранён в {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Запуск моделей из best_NPM_config.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="показать модели и порядок столбцов")
    predict = commands.add_parser("predict", help="добавить прогноз в CSV")
    predict.add_argument("model", choices=MODEL_NAMES)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    predict.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    predict.add_argument("--batch-size", type=int, default=512)
    predict.add_argument("--sep", default=",")
    predict.add_argument("--encoding", default="utf-8-sig")
    args = parser.parse_args()
    try:
        if args.command == "list":
            for name in MODEL_NAMES:
                inputs, outputs, window = model_io(name)
                print(f"{name} [{window}] {', '.join(inputs)} -> {', '.join(outputs)}")
        else:
            predict_csv(args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
