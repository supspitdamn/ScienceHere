import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from best_NPM_config.config import MODEL_DIR
from best_NPM_config.inference import load_mlp_stages, load_model
from best_NPM_config.models import run_mlp_stages
from RNN.trt import RobotDataset, chunk_split


class NPM(nn.Module):

    def __init__(self, scaler, seq_neur: list, device: str = "cuda", kaiman_weight_init = False) -> None:
        super().__init__()

        self.scaler = scaler
        self.stage_1 = nn.ModuleList(seq_neur[0]) # Список из 3 подсетей для скоростей
        self.stage_2 = seq_neur[1]                # Сеть для токов
        self.stage_3 = seq_neur[2]                # Сеть для проскальзываний
        self.stage_4 = seq_neur[3]                # Сеть для дельта-координат
        self.stage_5 = nn.ModuleList(seq_neur[4]) # Список из 3 ROBLSTM (X, Y, Phi)

        # Переносим параметры скалера в буферы модели
        mean_t = torch.tensor(scaler.mean_, dtype=torch.float32)
        std_t = torch.tensor(scaler.var_, dtype=torch.float32).sqrt()
        self.register_buffer("mean_tensor", mean_t.unsqueeze(0))
        self.register_buffer("std_tensor", std_t.unsqueeze(0))

        if kaiman_weight_init:
            self.apply(self._init_kaiming)

        self.to(device)

    def _init_kaiming(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, vec: torch.Tensor):

        device = self.mean_tensor.device
        vec = vec.to(device).float()

        batch_size, seq_len, num_features = vec.shape
        surfs_3d = vec[:, :, 3:7]
        coords_3d = vec[:, :, 7:11] # Извлекаем исторические координаты xpos, ypos, sin(ang), cos(ang)

        vec_flat = vec.reshape(batch_size * seq_len, num_features)
        surfs_flat = surfs_3d.reshape(batch_size * seq_len, 4)
        coords_flat = coords_3d.reshape(batch_size * seq_len, 4)
        delta_st4, slip_st3, cur_st2, v_st1 = run_mlp_stages(self, vec_flat)

        dynamic_features = torch.cat((delta_st4, v_st1, slip_st3, cur_st2), dim=1)

        # Стандартизация параметров через константы StandardScaler
        dynamic_features_scaled = (dynamic_features - self.mean_tensor) / (self.std_tensor + 1e-8)

        in_st5_flat = torch.cat((dynamic_features_scaled, surfs_flat, coords_flat), dim=1) # [Batch*25, 20]

        in_st5_lstm = in_st5_flat.reshape(batch_size, seq_len, 20) # [Batch, 25, 20]

        in_x   = in_st5_lstm[:, -15:, :]
        in_y   = in_st5_lstm[:, -10:, :]
        in_phi = in_st5_lstm[:, -20:, :]

        x_st5   = self.stage_5[0](in_x)
        y_st5   = self.stage_5[1](in_y)
        phi_st5 = self.stage_5[2](in_phi)

        coords_st5 = torch.cat((x_st5, y_st5, phi_st5), dim=1)

        return coords_st5, delta_st4, slip_st3, cur_st2, v_st1

    def evaluate(self, data_loader: DataLoader, name: str, save_path: str, device: str = "cpu") -> dict:
        all_pred = []
        all_true = []
        self.eval()

        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            batch_size = x.shape[0]

            with torch.no_grad():

                coords_st5, delta_st4, slip_st3, cur_st2, v_st1 = self(x)

                delta_3d = delta_st4.reshape(batch_size, -1, 3)
                slip_3d = slip_st3.reshape(batch_size, -1, 3)
                vel_3d = v_st1.reshape(batch_size, -1, 3)
                cur_3d = cur_st2.reshape(batch_size, -1, 3)

                delta_last = delta_3d[:, -1, :]
                slip_last = slip_3d[:, -1, :]
                vel_last = vel_3d[:, -1, :]
                cur_last = cur_3d[:, -1, :]

                y_last = y[:, -1, :] if y.dim() == 3 else y
                true_value = y_last.cpu().numpy()

                true_ordered = np.hstack([
                    true_value[:, 0:4],
                    true_value[:, 4:7],
                    true_value[:, 10:13],
                    true_value[:, 13:16],
                    true_value[:, 7:10]
                ])

                predict_ordered = np.hstack([
                    coords_st5.cpu().numpy(),
                    delta_last.cpu().numpy(),
                    slip_last.cpu().numpy(),
                    cur_last.cpu().numpy(),
                    vel_last.cpu().numpy()
                ])

                all_true.append(true_ordered)
                all_pred.append(predict_ordered)

        all_pred = np.vstack(all_pred)
        all_true = np.vstack(all_true)

        mse = mean_squared_error(all_true, all_pred, multioutput="raw_values")
        mae = mean_absolute_error(all_true, all_pred, multioutput="raw_values")
        r2 = r2_score(all_true, all_pred, multioutput="raw_values")

        r2_coords = np.mean(r2[0:4])
        r2_delta = np.mean(r2[4:7])
        r2_slip = np.mean(r2[7:10])
        r2_cur = np.mean(r2[10:13])
        r2_vel = np.mean(r2[13:16])

        with open(os.path.join(save_path, "LOG.txt"), "a", encoding="utf-8-sig") as log_txt:
            if name == "test":
                log_txt.write(20*"-"+"\n")
                log_txt.write("Результаты для тестовой выборки:\n")

                log_txt.write(f"MAE Coords (X, Y, Sin, Cos): {'  '.join(map(str, np.round(mae[0:4], 4)))}\n")
                log_txt.write(f"MAE Delta (X, Y, Phi):       {'  '.join(map(str, np.round(mae[4:7], 4)))}\n")
                log_txt.write(f"MAE Slip (S1, S2, S3):       {'  '.join(map(str, np.round(mae[7:10], 4)))}\n")
                log_txt.write(f"MAE Токи (M1, M2, M3):       {'  '.join(map(str, np.round(mae[10:13], 4)))}\n")
                log_txt.write(f"MAE Скор. (V1, V2, V3):      {'  '.join(map(str, np.round(mae[13:16], 4)))}\n")

                log_txt.write("\nМакроусредненный R2 по блокам:\n")
                log_txt.write(f"R2 Coords:  {r2_coords:.4f}\n")
                log_txt.write(f"R2 Delta:   {r2_delta:.4f}\n")
                log_txt.write(f"R2 Slip:    {r2_slip:.4f}\n")
                log_txt.write(f"R2 Currents:{r2_cur:.4f}\n")
                log_txt.write(f"R2 Velocity:{r2_vel:.4f}\n")

        return {
            "MSE": tuple(mse),
            "MAE": tuple(mae),
            "R2": tuple(r2)
        }



    def fit(self, optimizer, loss, scheduler, train_loader, val_loader, epochs, root_path, patience = 10):

        sum_train_losses = []
        sum_val_losses = []

        best_val_loss = float('inf')
        counter = 0
        best_model_path = os.path.join(root_path, "best_model.pth")

        device = next(self.parameters()).device
        with open(os.path.join(root_path, "LOG.txt"), "a", encoding = "utf-8") as log_txt:

            for idx in range(epochs):
                train_losses = []
                val_losses = []

                self.train()

                train_tqdm = tqdm(train_loader, desc=f"Эпоха {idx+1}/{epochs} [Обучение]")

                for x, y in train_tqdm:

                    current_lr = optimizer.param_groups[0]['lr']
                    x, y = x.to(device), y.to(device)
                    batch_size = x.shape[0]

                    coords_st5, delta_st4, slip_st3, cur_st2, v_st1 = self(x)

                    pred_delta_last = delta_st4.reshape(batch_size, -1, 3)[:, -1, :]
                    pred_slip_last  = slip_st3.reshape(batch_size, -1, 3)[:, -1, :]
                    pred_vel_last   = v_st1.reshape(batch_size, -1, 3)[:, -1, :]
                    pred_cur_last   = cur_st2.reshape(batch_size, -1, 3)[:, -1, :]

                    y_last = y[:, -1, :] if y.dim() == 3 else y

                    loss_coords = loss(coords_st5, y_last[:, 0:4])
                    loss_delta  = loss(pred_delta_last, y_last[:, 4:7])
                    loss_vel    = loss(pred_vel_last, y_last[:, 7:10])
                    loss_slip   = loss(pred_slip_last, y_last[:, 10:13])
                    loss_cur    = loss(pred_cur_last, y_last[:, 13:16])

                    summary_loss = loss_coords + loss_delta + loss_vel + loss_slip + loss_cur

                    train_losses.append(summary_loss.item())

                    optimizer.zero_grad()
                    summary_loss.backward()
                    optimizer.step()

                    train_tqdm.set_postfix(batch_loss=f"{summary_loss.item():.4f}", lr = f"{current_lr:.6f}")

                res_loss_train = sum(train_losses)/len(train_loader)
                sum_train_losses.append(res_loss_train)

                self.eval()

                val_tqdm = tqdm(val_loader, desc=f"Эпоха {idx+1}/{epochs} [Валидация]")

                for x, y in val_tqdm:
                    x, y = x.to(device), y.to(device)
                    batch_size = x.shape[0]

                    with torch.no_grad():

                        coords_st5, delta_st4, slip_st3, cur_st2, v_st1 = self(x)

                        pred_delta_last = delta_st4.reshape(batch_size, -1, 3)[:, -1, :]
                        pred_slip_last  = slip_st3.reshape(batch_size, -1, 3)[:, -1, :]
                        pred_vel_last   = v_st1.reshape(batch_size, -1, 3)[:, -1, :]
                        pred_cur_last   = cur_st2.reshape(batch_size, -1, 3)[:, -1, :]

                        y_last = y[:, -1, :] if y.dim() == 3 else y

                        loss_coords = loss(coords_st5, y_last[:, 0:4])
                        loss_delta  = loss(pred_delta_last, y_last[:, 4:7])
                        loss_vel    = loss(pred_vel_last, y_last[:, 7:10])
                        loss_slip   = loss(pred_slip_last, y_last[:, 10:13])
                        loss_cur    = loss(pred_cur_last, y_last[:, 13:16])

                        summary_loss = loss_coords + loss_delta + loss_vel + loss_slip + loss_cur

                        val_losses.append(summary_loss.item())
                        val_tqdm.set_postfix(batch_loss=f"{summary_loss.item():.4f}")

                res_loss_val = sum(val_losses)/len(val_loader)
                sum_val_losses.append(res_loss_val)

                scheduler.step(res_loss_val)

                current_lr = optimizer.param_groups[0]['lr']

                epoch_log = (f"Эпоха {idx+1}/{epochs} | "
                             f"Train Loss: {res_loss_train:.6f} | "
                             f"Val Loss: {res_loss_val:.6f} | "
                             f"LR: {current_lr:.8f}\n")

                print(epoch_log)
                log_txt.write(epoch_log)
                log_txt.flush()

                if res_loss_val < best_val_loss:
                    best_val_loss = res_loss_val
                    counter = 0
                    torch.save(self.state_dict(), best_model_path)
                    msg = f"--- Найдена лучшая модель на эпохе {idx+1} (Loss: {best_val_loss:.6f}) ---\n"
                else:
                    counter += 1
                    msg = f"Терпение: {counter} из {patience}\n"

                print(msg)
                log_txt.write(msg)
                log_txt.flush()

                if counter >= patience:
                    stop_msg = f"Early stopping на эпохе {idx+1}. Возвращаемся к лучшим весам.\n"
                    print(stop_msg)
                    log_txt.write(stop_msg)
                    log_txt.flush()
                    break


        if not np.isfinite(best_val_loss):
            raise RuntimeError("Обучение не дало конечного значения ошибки на валидации.")
        self.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))

        plt.figure(figsize=(10, 5))
        plt.plot(sum_train_losses, label='Лосс тренировки')
        plt.plot(sum_val_losses, label='Лосс валидации')
        plt.xlabel('Эпохи')
        plt.ylabel('Лосс')
        plt.title('Лосс тренировки и валидации')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(root_path, "training_res.png"), dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Сборка, дообучение и оценка полного каскада NPM.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--session", type=int)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/npm"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trained-weights", type=Path)
    mode.add_argument("--epochs", type=int, default=0, help="число эпох дообучения")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.epochs < 0:
        parser.error("--epochs должен быть неотрицательным")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.data)

    df = df.sort_index()
    group_cols = ["surf_copy", "speedamp", "movedir"]
    df_grouped = df.groupby(by=group_cols)

    df["session_id"] = df_grouped["t"].transform(lambda x: (x.diff() < 0)).cumsum()

    CHUNK_SIZE = 300
    df["chunk_id"] = df.groupby("session_id").cumcount() // CHUNK_SIZE
    df["unique_chunk_key"] = df["session_id"].astype(str) + "_" + df["chunk_id"].astype(str)

    full_group_cols = group_cols + ["unique_chunk_key"]

    columns_to_standartize = [
        "vx", "vy", "omega",         # delta_st4
        "m1vel", "m2vel", "m3vel",   # v_st1
        "w1slip", "w2slip", "w3slip", # slip_st3
        "m1cur", "m2cur", "m3cur"    # cur_st2
    ]

    features = [
        "m1setvel", "m2setvel", "m3setvel",
        "type_brown", "type_gray", "type_green", "type_table",
        "xpos", "ypos", "sin(ang)", "cos(ang)"
    ]

    targets_all = ["xpos", "ypos", "sin(ang)", "cos(ang)"] + columns_to_standartize

    unique_sessions = df["session_id"].unique()
    session = args.session
    if session is None:
        print("Доступные сессии:", ", ".join(map(str, unique_sessions)))
        session = int(input("Введите номер сессии: "))
    if session not in unique_sessions:
        parser.error(f"Сессия {session} отсутствует в данных.")

    df = df[df["session_id"] == session]

    train, temp = chunk_split(
        df=df,
        strat="surf_copy",
        group_cols=full_group_cols,
        target_cols=targets_all,
        train_size=0.7
    )

    val, test = chunk_split(
        df=temp,
        strat="surf_copy",
        group_cols=full_group_cols,
        target_cols=targets_all,
        train_size=0.5
    )

    SC_X = StandardScaler()
    SC_X.fit(train[columns_to_standartize])

    train_dataset = RobotDataset(
        grouped_df=train,
        sequence_length=20,
        feature_cols=features,
        target_cols=targets_all
    )
    val_dataset = RobotDataset(
        grouped_df=val,
        sequence_length=20,
        feature_cols=features,
        target_cols=targets_all
    )
    test_dataset = RobotDataset(
        grouped_df=test,
        sequence_length=20,
        feature_cols=features,
        target_cols=targets_all
    )

    if not all(map(len, (train_dataset, val_dataset, test_dataset))):
        parser.error("В каждой части выбранной сессии нужны чанки с более чем 20 строками.")

    print(f"Размер обучающей выборки (окон): {len(train_dataset)}")
    print(f"Размер валидационной выборки (окон): {len(val_dataset)}")
    print(f"Размер тестовой выборки (окон): {len(test_dataset)}")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, pin_memory=pin_memory)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    root_path = str(args.output_dir)

    def build_cascade():
        stages = load_mlp_stages(args.model_dir, device)
        recurrent = [load_model(name, args.model_dir, device) for name in ("x", "y", "phi")]
        return NPM(SC_X, [*stages, recurrent], device=str(device))

    models = {"Склеенная": build_cascade()}
    if args.epochs or args.trained_weights:
        trained = build_cascade()
        if args.trained_weights:
            trained.load_state_dict(torch.load(args.trained_weights, map_location=device, weights_only=True))
        else:
            optimizer = torch.optim.Adam(trained.parameters(), lr=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
            trained.fit(optimizer, nn.MSELoss(), scheduler, train_loader, val_loader,
                        epochs=args.epochs, root_path=root_path)
        models["Тренированная"] = trained

    columns_names = [
        "X", "Y", "sin(Фи)", "cos(Фи)",
        "Дельта Х", "Дельта У", "Дельта Фи",
        "Проскальзывание М1", "Проскальзывание М2", "Проскальзывание М3",
        "Ток М1", "Ток М2", "Ток М3",
        "Скорость М1", "Скорость М2", "Скорость М3",
        "Сумма"
    ]

    df_session = df[df["session_id"] == session].copy()
    df_session["original_index"] = df_session.index

    # Добавляем этот индекс во временный список таргетов для графиков
    targets_for_graphs = targets_all + ["original_index"]

    # 2. Создаем датасет
    single_session_dataset = RobotDataset(
        grouped_df=df_session,
        sequence_length=20,
        feature_cols=features,
        target_cols=targets_for_graphs # <--- Передаем расширенный список таргетов
    )

    single_loader = DataLoader(
        single_session_dataset,
        batch_size=512,
        shuffle=False,
        pin_memory=pin_memory
    )

    predict_list = []
    output_list = []
    index_list = [] # <--- Сюда будем собирать индексы строк для восстановления времени
    plot_model = next(reversed(models.values()))
    plot_model.eval()

    with torch.no_grad():
        for x_batch, y_batch in single_loader:
            x_batch = x_batch.to(device)
            current_batch_size = x_batch.shape[0]

            coords_st5, delta_st4, slip_st3, cur_st2, v_st1 = plot_model(x_batch)

            delta_3d = delta_st4.reshape(current_batch_size, -1, 3)
            slip_3d = slip_st3.reshape(current_batch_size, -1, 3)
            vel_3d = v_st1.reshape(current_batch_size, -1, 3)
            cur_3d = cur_st2.reshape(current_batch_size, -1, 3)

            predict_ordered = np.hstack([
                coords_st5.cpu().numpy(),
                delta_3d[:, -1, :].cpu().numpy(),
                slip_3d[:, -1, :].cpu().numpy(),
                cur_3d[:, -1, :].cpu().numpy(),
                vel_3d[:, -1, :].cpu().numpy()
            ])

            y_last = y_batch[:, -1, :] if y_batch.dim() == 3 else y_batch
            true_value = y_last.numpy()

            # Разделяем реальные физические таргеты и наш технический индекс
            # Физические таргеты (первые 16 колонок):
            true_ordered = np.hstack([
                true_value[:, 0:4],
                true_value[:, 4:7],
                true_value[:, 10:13],
                true_value[:, 13:16],
                true_value[:, 7:10]
            ])

            # Индекс оригинальной строки (самая последняя колонка в true_value)
            batch_indices = true_value[:, -1].astype(int)

            predict_list.append(predict_ordered)
            output_list.append(true_ordered)
            index_list.append(batch_indices)

    # 3. Склеиваем все батчи
    predict_np = np.vstack(predict_list)
    output_true_ordered = np.vstack(output_list)
    all_windows_indices = np.concatenate(index_list)

    # 4. Восстанавливаем точное время 't' для каждого окна по сохраненным индексам
    # Мы маппим индексы строк датасета на реальные значения времени из исходного df
    timestamps = df_session.loc[all_windows_indices, "t"].values

    # 5. Сортируем все массивы по меткам времени, полностью убирая «пилу»
    sort_indices = np.argsort(timestamps)

    timestamps_sorted = timestamps[sort_indices]
    predict_np_sorted = predict_np[sort_indices]
    output_true_ordered_sorted = output_true_ordered[sort_indices]

    # Названия параметров
    param_names = [
        "Coords X", "Coords Y", "Coords Sin", "Coords Cos",
        "Delta X", "Delta Y", "Delta Phi",
        "Slip S1", "Slip S2", "Slip S3",
        "Токи M1", "Токи M2", "Токи M3",
        "Скор. V1", "Скор. V2", "Скор. V3"
    ]

    # 6. Отрисовка идеально последовательных графиков
    for i in range(16):
        plt.figure(figsize=(12, 5))
        plt.plot(timestamps_sorted, predict_np_sorted[:, i], label='Предсказание модели', color='blue', alpha=0.9)
        plt.plot(timestamps_sorted, output_true_ordered_sorted[:, i], label='Реальные данные (Истина)', color='orange', linestyle='--', alpha=0.8)
        plt.title(f"Сессия #{session} | Параметр: {param_names[i]}")
        plt.xlabel("Время сессии, с")
        plt.ylabel("Значение")
        plt.legend()
        plt.xlim((0, 500))
        plt.grid(True, linestyle=':')
        plt.savefig(args.output_dir / f"parameter_{i + 1:02d}.png")
        if args.show:
            plt.show()
        plt.close()

    rows = {}
    for name, model in models.items():
        metrics = model.evaluate(test_loader, name="test", save_path=root_path, device=str(device))
        values = list(metrics["MAE"])
        rows[name] = values + [sum(values)]
    if "Тренированная" in rows:
        rows["Разность (Скл - Трен)"] = np.subtract(rows["Склеенная"], rows["Тренированная"])

    final_df = pd.DataFrame.from_dict(rows, orient="index", columns=columns_names)
    output_path = args.output_dir / "FINAL_NPM_metrics_test.xlsx"
    final_df.to_excel(output_path)
    print(f"Таблица сохранена в {output_path}")


if __name__ == "__main__":
    main()
