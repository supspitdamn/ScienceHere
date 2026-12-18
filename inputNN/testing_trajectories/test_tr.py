import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import os
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from best_NPM_config.config import MODEL_DIR, model_io
from best_NPM_config.inference import load_model


SURFACE_COLUMNS = [
    "type__green", "type__brown", "type__gray", "type__table"
]

SURFACE_COLORS = {
    "type__green": "#55A868",
    "type__brown": "#8C564B",
    "type__gray": "#8C8C8C",
    "type__table": "#64B5CD",
}

SURFACE_NAMES = {
    "type__green": "Зелёная поверхность",
    "type__brown": "Коричневая поверхность",
    "type__gray": "Серая поверхность",
    "type__table": "Стол",
}


def get_surface_labels(surface_values):
    """Преобразует one-hot признаки поверхности в название типа."""
    return np.array([
        SURFACE_COLUMNS[row.argmax()] if row.max() > 0 else "unknown"
        for row in surface_values
    ])


def add_surface_background(ax, timestamps, labels, alpha=0.15):
    """Закрашивает временные интервалы цветом текущей поверхности."""
    if len(timestamps) == 0:
        return

    final_step = np.median(np.diff(timestamps)) if len(timestamps) > 1 else 0.0
    start = 0
    for i in range(1, len(labels) + 1):
        interval_finished = i == len(labels) or labels[i] != labels[start]
        if not interval_finished:
            continue

        surface = labels[start]
        if surface in SURFACE_COLORS:
            right = timestamps[i] if i < len(timestamps) else timestamps[-1] + final_step
            ax.axvspan(
                timestamps[start], right,
                color=SURFACE_COLORS[surface], alpha=alpha,
                linewidth=0, zorder=0,
            )
        start = i


def make_surface_legend(labels, alpha=0.25):
    """Создаёт элементы легенды только для встреченных поверхностей."""
    return [
        Patch(
            facecolor=SURFACE_COLORS[column], alpha=alpha,
            label=SURFACE_NAMES[column],
        )
        for column in SURFACE_COLUMNS
        if np.any(labels == column)
    ]

def main():
    parser = argparse.ArgumentParser(description="Проверка каскада на круговой и квадратной траекториях.")
    parser.add_argument("--square", type=Path, required=True)
    parser.add_argument("--circle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/trajectories"))
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--baseline-data", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if bool(args.baseline_metrics) != bool(args.baseline_data):
        parser.error("--baseline-metrics и --baseline-data задаются вместе")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features, targets, _ = model_io("cascade")
    features = [name.replace("type_", "type__", 1) for name in features]
    targets = list(targets)

    effvels = ["w1effvel", "w2effvel", "w3effvel"]
    real_vels = ["w1vel", "w2vel", "w3vel"]

    save_path = args.output_dir
    save_path.mkdir(parents=True, exist_ok=True)
    model = load_model("cascade", args.model_dir, device)

    first_exp_points = None
    if args.baseline_metrics:
        baseline = pd.read_excel(args.baseline_metrics, index_col=0)
        baseline_columns = [
            "Скорость М1", "Скорость М2", "Скорость М3",
            "Ток М1", "Ток М2", "Ток М3",
            "Проскальзывание М1", "Проскальзывание М2", "Проскальзывание М3",
            "Дельта Х", "Дельта У", "Дельта Фи",
        ]
        baseline_mean = pd.read_csv(args.baseline_data)[targets].abs().mean().replace(0, np.nan)
        first_exp_points = baseline.loc["Склеенная", baseline_columns].to_numpy(dtype=float) / baseline_mean.to_numpy()

    df_square = pd.read_csv(args.square)
    df_circle = pd.read_csv(args.circle)

    for df_tmp in [df_square, df_circle]:
        df_tmp["t, ms"] = df_tmp["t"]
        df_tmp.drop(columns=["t"], inplace=True)
        df_tmp["t, s"] = df_tmp["t, ms"].apply(lambda x: x * 1e-3)

    df_square_surfs = pd.get_dummies(df_square, columns=["surf"], prefix="type_")
    df_circle_surfs = pd.get_dummies(df_circle, columns=["surf"], prefix="type_")

    dfs = {
           "Square": df_square_surfs,
           "Circle": df_circle_surfs
    }


    for shape, df in dfs.items():
        print(f"Эксперимент: {shape} начат\n")
        if len(df) < 2:
            raise ValueError(f"{shape}: для расчёта метрик нужно минимум две строки.")

        # Добавляем отсутствующие dummy-столбцы, не затирая реальные значения.
        for surface_column in SURFACE_COLUMNS:
            if surface_column not in df.columns:
                df.loc[:, surface_column] = 0.0

        for i, (effective, real) in enumerate(zip(effvels, real_vels)):
            division = df[effective].div(df[real]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            df[f"w{i+1}slip"] = 1.0 - division

        local_folder = "prepared_data"
        directory = os.path.join(save_path, local_folder + shape)
        os.makedirs(directory, exist_ok=True)
        df.to_csv(os.path.join(directory, f"{shape}_route.csv"))

        X_np = df[features].to_numpy(dtype=np.float32)
        y_np_clean = df[targets].to_numpy(dtype=np.float32)
        test_loader = DataLoader(TensorDataset(torch.from_numpy(X_np)), batch_size=512)
        with torch.inference_mode():
            predictions = [
                torch.cat(model(batch.to(device))[::-1], dim=1).cpu().numpy()
                for (batch,) in test_loader
            ]
        predict_np = np.concatenate(predictions)
        metrics = {
            "MAE": mean_absolute_error(y_np_clean, predict_np, multioutput="raw_values"),
            "MSE": mean_squared_error(y_np_clean, predict_np, multioutput="raw_values"),
            "R2": r2_score(y_np_clean, predict_np, multioutput="raw_values"),
        }

        columns = ["Метрика", "Скорость М1", "Скорость М2", "Скорость М3",
                   "Ток М1", "Ток М2", "Ток М3",
                   "Проскальзывание М1", "Проскальзывание М2", "Проскальзывание М3",
                   "Дельта Х", "Дельта У", "Дельта Фи"]

        data = [["MAE"] + list(metrics["MAE"]),
                ["MSE"] + list(metrics["MSE"]),
                ["R2"] + list(metrics["R2"])]

        resulting_table = pd.DataFrame(columns=columns, data=data)
        resulting_table.to_csv(os.path.join(save_path, f"{shape}_results.csv"), encoding="utf-8-sig", index=False)
        print(resulting_table, "\n\n")

        points = metrics["MAE"] / df[targets].abs().mean().replace(0, np.nan).to_numpy()

        plt.figure(figsize=(10, 5))
        plt.plot(columns[1:], points, marker='o', label="Эксперимент по траектории")
        if first_exp_points is not None:
            plt.plot(columns[1:], first_exp_points, marker='^', label="Исходный результат")
        plt.xticks(rotation=45)
        plt.ylabel("Относительная ошибка (MAE / Среднее модуля)")
        plt.title(f"Эксперимент: {shape}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, f"{shape}_test.png"), dpi=300)
        plt.close()

        output_true_ordered = y_np_clean
        all_windows_indices = df.index.to_numpy()
        timestamps = df.loc[all_windows_indices, "t, s"].values
        sort_indices = np.argsort(timestamps)

        timestamps_sorted = timestamps[sort_indices]
        predict_np_sorted = predict_np[sort_indices]
        output_true_ordered_sorted = output_true_ordered[sort_indices]

        surface_values_sorted = (
            df.loc[all_windows_indices, SURFACE_COLUMNS]
              .to_numpy(dtype=float)[sort_indices]
        )
        surface_labels_sorted = get_surface_labels(surface_values_sorted)
        surface_legend = make_surface_legend(surface_labels_sorted)

        plots_directory = os.path.join(directory, "plots")
        os.makedirs(plots_directory, exist_ok=True)

        for idx in range(12):
            fig, ax = plt.subplots(figsize=(12, 5))
            add_surface_background(ax, timestamps_sorted, surface_labels_sorted)

            prediction_line, = ax.plot(
                timestamps_sorted, predict_np_sorted[:, idx],
                label='Предсказание модели', color='blue', alpha=0.9,
                zorder=3,
            )
            true_line, = ax.plot(
                timestamps_sorted, output_true_ordered_sorted[:, idx],
                label='Истина', color='orange', linestyle='--', alpha=0.8,
                zorder=3,
            )
            ax.set_title(f"Траектория: {shape} | Параметр: {columns[idx+1]}")
            ax.set_xlabel("Время, с")
            ax.set_ylabel("Значение")
            ax.legend(handles=[prediction_line, true_line] + surface_legend)
            ax.grid(True, linestyle=':', zorder=1)
            fig.tight_layout()

            fig.savefig(os.path.join(plots_directory, f"{columns[idx+1].replace(' ', '_')}.png"), dpi=150)
            # plt.show()
            plt.close(fig)

        print(f"Все графики для эксперимента {shape} успешно сохранены в папку {plots_directory}\n")
        print("="*50 + "\n")

        pred_deltas = predict_np_sorted[:, 9:11]
        true_deltas = output_true_ordered_sorted[:, 9:11]

        pred_trajectory = np.cumsum(pred_deltas, axis=0)
        true_trajectory = np.cumsum(true_deltas, axis=0)

        trajectory_mse = np.mean((pred_trajectory - true_trajectory) ** 2)
        trajectory_rmse = np.sqrt(trajectory_mse)

        fig, ax = plt.subplots(figsize=(8, 8))

        # ---------------------------------------------------------
        # Подготовка цветов поверхностей
        # ---------------------------------------------------------

        segment_colors = [
            SURFACE_COLORS.get(surface, "#000000")
            for surface in surface_labels_sorted[:-1]
        ]

        # ---------------------------------------------------------
        # Реальная траектория:
        # толстая сплошная линия, цвет показывает поверхность
        # ---------------------------------------------------------

        true_points = true_trajectory[:, :2].reshape(-1, 1, 2)

        true_segments = np.concatenate(
            [true_points[:-1], true_points[1:]],
            axis=1
        )

        colored_true_trajectory = LineCollection(
            true_segments,
            colors=segment_colors,
            linewidths=5,
            linestyles="solid",
            alpha=0.9,
            zorder=3
        )

        ax.add_collection(colored_true_trajectory)

        # ---------------------------------------------------------
        # Предсказанная траектория:
        # цвет также показывает поверхность
        # ---------------------------------------------------------
        ax.plot(
            true_trajectory[:, 0],
            true_trajectory[:, 1],
            color="black",
            linewidth=1.5,
            linestyle="-",
            alpha=0.9,
            zorder=4
        )
        predicted_points = pred_trajectory[:, :2].reshape(-1, 1, 2)

        predicted_segments = np.concatenate(
            [predicted_points[:-1], predicted_points[1:]],
            axis=1
        )

        colored_predicted_trajectory = LineCollection(
            predicted_segments,
            colors=segment_colors,
            linewidths=4,
            linestyles="solid",
            alpha=0.55,
            zorder=2
        )

        ax.add_collection(colored_predicted_trajectory)

        # ---------------------------------------------------------
        # Чёрный пунктир поверх предсказанной траектории
        # ---------------------------------------------------------

        ax.plot(
            pred_trajectory[:, 0],
            pred_trajectory[:, 1],
            color="black",
            linewidth=1.5,
            linestyle=(0, (6, 5)),
            alpha=0.9,
            zorder=4
        )

        # Белые маркеры помогают дополнительно отличить прогноз
        marker_step = max(1, len(pred_trajectory) // 35)

        ax.scatter(
            pred_trajectory[::marker_step, 0],
            pred_trajectory[::marker_step, 1],
            s=18,
            facecolors="white",
            edgecolors="black",
            linewidths=0.8,
            zorder=5
        )

        # ---------------------------------------------------------
        # Начальная точка
        # ---------------------------------------------------------

        start_marker = ax.scatter(
            0,
            0,
            color="red",
            marker="x",
            s=100,
            linewidths=2,
            label="Старт",
            zorder=6
        )

        # LineCollection требует автоматического расчёта границ
        ax.autoscale()

        # ---------------------------------------------------------
        # Оформление графика
        # ---------------------------------------------------------

        ax.set_title(
            f"Сравнение интегральных траекторий | Форма: {shape}\n"
            f"RMSE ошибки положения: {trajectory_rmse:.4f}"
        )

        ax.set_xlabel("Глобальная координата X")
        ax.set_ylabel("Глобальная координата Y")
        ax.grid(True, linestyle=":")
        ax.axis("equal")

        # ---------------------------------------------------------
        # Легенда
        # ---------------------------------------------------------

        trajectory_legend = [
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=5,
                linestyle="-",
                label="Реальная траектория"
            ),
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=1.5,
                linestyle=(0, (6, 5)),
                marker="o",
                markersize=5,
                markerfacecolor="white",
                markeredgecolor="black",
                label="Прогноз модели"
            ),
            start_marker
        ]

        ax.legend(
            handles=trajectory_legend + surface_legend,
            loc="best"
        )

        fig.tight_layout()

        # ---------------------------------------------------------
        # Сохранение графика
        # ---------------------------------------------------------

        trajectory_plot_path = os.path.join(
            plots_directory,
            f"integral_trajectory_{shape}.png"
        )

        fig.savefig(
            trajectory_plot_path,
            dpi=150,
            bbox_inches="tight"
        )

        if args.show:
            plt.show()
        plt.close(fig)

        print(f"Финальный график интегральной траектории сохранен: {trajectory_plot_path}")
        print(f"Метрика расхождения траекторий (RMSE): {trajectory_rmse:.6f}")

        print(f"Все графики для эксперимента {shape} успешно сохранены в папку {plots_directory}\n")
        print("="*50 + "\n")


if __name__ == "__main__":
    main()
