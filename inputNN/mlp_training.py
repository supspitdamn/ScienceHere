"""Batch training and regression metrics shared by the MLP experiments."""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


def mean_epoch_loss(model, loader, loss_func, device, *, optimizer=None, progress=None, epoch=None):
    training = optimizer is not None
    model.train(training)
    batches = tqdm(loader, desc=progress) if progress is not None else loader
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, targets in batches:
            loss = loss_func(model(inputs.to(device)), targets.to(device))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            value = loss.item()
            total += value
            if epoch is not None:
                phase = "Обучение" if training else "Валидация"
                batches.set_postfix({f"Epoch [{phase}]": epoch, "Loss": f"{value:.2f}"})
    return total / len(loader)


def fit_with_scheduler(
    self, epochs, op, scheduler, train_loader: DataLoader, val_loader: DataLoader,
    save_path, model_state_dict, verbose=True, patience=15, loss_func=None,
    lr=None, batch_size=None, *, batch_progress=False,
) -> float:

    device = next(self.parameters()).device

    log_txt_path = os.path.join(save_path, "LOG.txt")
    trigger = 0

    best_val_loss = float('inf')
    train_loss_res = []
    val_loss_res = []
    lr_history = []

    with open(log_txt_path, "w", encoding="utf-8") as log_file:

        log_file.write(f"Обучаемая сеть: {type(self).__name__}, стукутра: {"->".join(map(str,self.struct))}, оптимизатор - {type(op).__name__}, шаг обучения - {lr}, функция потерь - {type(loss_func).__name__}, Эпох обучения: {epochs}, Размер батча: {batch_size}\n")

        for _ in range(0, epochs):

            epoch_progress = f"{_ + 1}/{epochs}" if batch_progress else None
            avg_loss = mean_epoch_loss(
                self, train_loader, loss_func, device, optimizer=op,
                progress="" if batch_progress else "Тренировка", epoch=epoch_progress,
            )
            train_loss_res.append(avg_loss)
            avg_val_loss = mean_epoch_loss(
                self, val_loader, loss_func, device,
                progress="" if batch_progress else "Валидация", epoch=epoch_progress,
            )
            val_loss_res.append(avg_val_loss)

            scheduler.step(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                trigger = 0

                model_state_dict["model"] = self.state_dict()
                model_state_dict["optimizer"] = op.state_dict()
                file_path = os.path.join(save_path, "MLPconfig.pth")
                torch.save(model_state_dict, file_path)

                log_file.write(f"-> Лучшая модель сохранена на эпохе {_} с лоссом {avg_val_loss:.6f}\n")
            else:
                trigger += 1

            lr_history.append(op.param_groups[0]['lr'])
            log_str = f"Эпоха: {_}, Лосс обучения: {avg_loss}, Лосс валидации: {avg_val_loss}. Шаг обучения : {op.param_groups[0]['lr']}\n"

            if _ % 5 == 0:
                log_file.write(log_str)

            if _ % 20 == 0 and verbose:

                print(f"Эпоха: {_}, Лосс обучения: {avg_loss}")
                print(f"Эпоха: {_}, Лосс валидации: {avg_val_loss}")

            if trigger == patience:

                log_file.write(f"Остановка алг. Early Stopping\n")
                log_file.write(log_str)
                print(f"Останов. Эпоха : {_}, Лосс обучения: {avg_loss}")
                print(f"Останов. Эпоха : {_}, Лосс валидации: {avg_val_loss}")
                break

        else:
            log_file.write(f"Штатный останов на эпохе {_}\n")
            log_file.write(f"Лосс обучения: {avg_loss},  Лосс валидации: {avg_val_loss}\n")
            print(f"Запланированный конец обучения. Эпоха : {_}, Лосс обучения: {avg_loss}")
            print(f"Запланированный конец обучения. Эпоха : {_}, Лосс валидации: {avg_val_loss}")


    # График Loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss_res, color="blue", label="Обучение")
    plt.plot(val_loss_res, color="red", label="Валидация")
    plt.legend()
    plt.grid(True)
    plt.title("Кривые обучения")
    plt.savefig(os.path.join(save_path, "Loss_MLP.png"), dpi=300, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()

    # График Learning Rate
    plt.figure(figsize=(10, 5))
    plt.plot(lr_history, color="green")
    plt.title(f"Изменение шага обучения (LR). Последний: {op.param_groups[0]["lr"]}")
    plt.xlabel("Эпохи")
    plt.ylabel("LR")
    plt.grid(True)
    plt.yscale('log')
    plt.savefig(os.path.join(save_path, "LR_history.png"), dpi=300, bbox_inches="tight")
    if verbose:
        plt.show()
    plt.close()

    return best_val_loss


@torch.no_grad()
def evaluate_regression(
    self, data_loader, save_path, name, device="cpu", *,
    mape_reference=None, progress=True, log_mode="a",
):
    self.eval()
    predictions, targets = [], []
    batches = tqdm(data_loader, "Оценка результатов: ") if progress else data_loader
    for inputs, target in batches:
        prediction = self.forward(inputs.to(device))
        predictions.append(prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
    all_pred, all_true = np.vstack(predictions), np.vstack(targets)
    metrics = {
        "MSE": tuple(mean_squared_error(all_pred, all_true, multioutput="raw_values")),
        "MAE": tuple(mean_absolute_error(all_pred, all_true, multioutput="raw_values")),
    }

    # Preserve the MAPE reference and metric order used by archived reports.
    if mape_reference == "prediction":
        mape = mean_absolute_percentage_error(all_pred, all_true, multioutput="raw_values")
        metrics["MAPE"] = tuple(mape)
    metrics["R2"] = tuple(r2_score(all_true, all_pred, multioutput="raw_values"))
    if mape_reference == "target":
        mape = mean_absolute_percentage_error(all_true, all_pred, multioutput="raw_values")
        metrics["MAPE"] = tuple(mape)

    with open(os.path.join(save_path, "LOG.txt"), log_mode, encoding="utf-8") as log:
        if name == "test":
            labels = "M1, M2, M3" if mape_reference == "prediction" else "Дельта Х, Дельта У, Дельта Фи"
            mae_text = "  ".join(map(str, np.round(metrics["MAE"], 4)))
            log.write(f"{20 * '-'}\nРезультаты для тестовой выборки:\n")
            log.write(f"Абсолютная ошибка ({labels}): {mae_text}\n")
            if mape_reference == "prediction":
                mape_text = "  ".join(map(str, np.round(mape * 100, 4)))
                log.write(f"Относительная ошибка ({labels}): {mape_text}\n")
    return metrics
