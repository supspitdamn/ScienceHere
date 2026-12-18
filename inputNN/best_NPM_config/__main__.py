import argparse
from pathlib import Path

from .config import DELTAS, INPUT_COLUMNS, MODEL_DIR, SURFACES


def predict_csv(args):
    import numpy as np
    import pandas as pd
    import torch

    from .inference import load_cascade

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Выберите --device cpu.")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Укажите другой путь для выходного CSV.")
    if args.batch_size < 1:
        raise ValueError("--batch-size должен быть больше нуля.")

    frame = pd.read_csv(args.input, sep=args.sep, encoding=args.encoding)
    columns = [
        name.replace("type_", "type__", 1)
        if name in SURFACES and name not in frame else name
        for name in INPUT_COLUMNS
    ]
    missing = [expected for expected, column in zip(INPUT_COLUMNS, columns) if column not in frame]
    if missing:
        raise ValueError("В CSV отсутствуют столбцы: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("CSV должен содержать хотя бы одну строку данных.")
    values = frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Входные признаки должны содержать конечные числа.")

    prediction_columns = ["pred_" + name for name in DELTAS]
    if any(column in frame for column in prediction_columns):
        raise ValueError("Входной CSV уже содержит столбцы прогноза.")
    model = load_cascade(args.model_dir, device)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(values), args.batch_size):
            batch = torch.from_numpy(values[start:start + args.batch_size]).to(device)
            result = model(batch)
            predictions.append(result.cpu().numpy())

    result = pd.DataFrame(
        np.concatenate(predictions), columns=prediction_columns, index=frame.index,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.join(result).to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Прогноз сохранён в {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Прогноз дельта-координат готовым каскадом.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="показать входы и выходы каскада")
    predict = commands.add_parser("predict", help="добавить прогноз в CSV")
    predict.add_argument("model", choices=("cascade",))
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
            print(f"cascade: {', '.join(INPUT_COLUMNS)} -> {', '.join(DELTAS)}")
        else:
            predict_csv(args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
