import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optimizer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import optuna
import datetime
import json
from best_NPM_config.models import MLP_NORM as BaseMLP_NORM
from mlp_training import evaluate_regression, fit_with_scheduler


class LogCoshLoss(nn.Module):

    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target):

        diff = pred - target
        return torch.mean(torch.log(torch.cosh(diff)))

class MLP_NORM(BaseMLP_NORM):
    teaching = fit_with_scheduler
    
    evaluate = evaluate_regression
    
    @staticmethod

    def objective(trial, input_size, output_dim, train_dataset, val_dataset, root_path, device = "cpu")->float:

        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        num_layers = trial.suggest_int("num_layers", 1, 4)
        hidden_size = trial.suggest_int("hidden_size", 16, 128, step=16)
        b_size = trial.suggest_int("batch_size", 16, 128, step=16)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log = True)

        layers_struct = [input_size] + [hidden_size]*num_layers + [output_dim]

        trial_model = MLP_NORM(*layers_struct).to(device=device)

        trial_op = torch.optim.Adam(trial_model.parameters(), lr=lr, weight_decay=weight_decay)
        trial_loss = LogCoshLoss()
        trial_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=trial_op, factor = 0.5, patience = 10)

        v_load = DataLoader(val_dataset, 
                            batch_size=512,
                            shuffle=False,
                            num_workers=0,
                            pin_memory=True)
        
        t_load = DataLoader(train_dataset, 
                            batch_size=b_size, 
                            shuffle=True,
                            num_workers=0,
                            pin_memory=True)

        save_path = os.path.join(root_path, f"MLP_{trial.number}_{"-".join(map(str, trial_model.struct))}_{type(trial_op).__name__}_{lr}_{type(trial_loss).__name__}_Batch_{b_size}")
        os.makedirs(save_path, exist_ok = True)

        best_val_loss = trial_model.teaching(
            epochs=100, 
            train_loader=t_load, 
            val_loader=v_load, 
            model_state_dict={},
            op=trial_op,
            loss_func=trial_loss,
            scheduler = trial_scheduler,
            lr=lr,
            batch_size=b_size,
            save_path=save_path,
            verbose=False,
            patience=30
        )

        return best_val_loss

if __name__ == "__main__":

    timestamp_main = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    root_dir = "Slippage_to_DeltaCoords"
    root_path = os.path.join(root_dir, f"peredelka_modeli_izza_privat_{timestamp_main}")
    os.makedirs(root_path, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на {device}")

    df = pd.read_csv(os.environ.get("NPM_RAW_DATA", "data/filtered_robot_data.csv"), encoding="cp1251", sep=";")
    
    cols_to_use = ["m1vel", "m2vel", "m3vel", "surf", "m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip", "vx", "vy", "omega"]
    df_filtered = df[cols_to_use].copy()

    train_raw, temp_raw = train_test_split(
        df_filtered, 
        test_size=0.2, 
        random_state=42, 
        shuffle=True, 
        stratify=df_filtered["surf"]
    )

    val_raw, test_raw = train_test_split(
        temp_raw, 
        test_size=0.5, 
        random_state=42, 
        shuffle=True, 
        stratify=temp_raw["surf"]
    )

    train = pd.get_dummies(train_raw, columns=["surf"], prefix="type_").astype(float)
    val = pd.get_dummies(val_raw, columns=["surf"], prefix="type_").astype(float)
    test = pd.get_dummies(test_raw, columns=["surf"], prefix="type_").astype(float)

    filter_cols = ["m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"]
    train = train[(train[filter_cols] > 1e-2).all(axis=1)]
    val = val[(val[filter_cols] > 1e-2).all(axis=1)]
    test = test[(test[filter_cols] > 1e-2).all(axis=1)]

    print(f"После фильтрации: {len(train)}. До фильтрации: {df.shape[0]}. Потери: {(1-len(train)/df.shape[0])*100:.2f}%")

    features_variations = [
        # ["m1vel", "m2vel", "m3vel"],
        # ["m1cur", "m2cur", "m3cur"],
        # ["w1slip", "w2slip", "w3slip"],
        # ["type__brown", "type__gray", "type__green", "type__table"],
        # ["m1vel", "m2vel", "m3vel", "m1cur", "m2cur", "m3cur"],
        # ["m1vel", "m2vel", "m3vel", "w1slip", "w2slip", "w3slip"],
        # ["m1vel", "m2vel", "m3vel", "type__brown", "type__gray", "type__green", "type__table"],
        # ["m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"],
        # ["m1cur", "m2cur", "m3cur", "type__brown", "type__gray", "type__green", "type__table"],
        # ["w1slip", "w2slip", "w3slip", "type__brown", "type__gray", "type__green", "type__table"],
        # ["m1vel", "m2vel", "m3vel", "m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"],
        # ["m1vel", "m2vel", "m3vel", "m1cur", "m2cur", "m3cur", "type__brown", "type__gray", "type__green", "type__table"],
        ["m1vel", "m2vel", "m3vel", "w1slip", "w2slip", "w3slip", "type__brown", "type__gray", "type__green", "type__table"],
        # ["m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip", "type__brown", "type__gray", "type__green", "type__table"],
        # ["m1vel", "m2vel", "m3vel", "m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip", "type__brown", "type__gray", "type__green", "type__table"]
    ]

    for features in features_variations:

        targets = ["vx", "vy", "omega"]

        print(f"Подбор лучших параметров MLP для набора фичей {', '.join(features)} для таргетов {', '.join(targets)}")
        
        x_train = torch.tensor(train[features].values, dtype=torch.float32)
        y_train = torch.tensor(train[targets].values, dtype=torch.float32)
        x_val = torch.tensor(val[features].values, dtype=torch.float32)
        y_val = torch.tensor(val[targets].values, dtype=torch.float32)
        x_test = torch.tensor(test[features].values, dtype=torch.float32)
        y_test = torch.tensor(test[targets].values, dtype=torch.float32)

        train_dataset = TensorDataset(x_train, y_train)
        val_dataset = TensorDataset(x_val, y_val)
        test_dataset = TensorDataset(x_test, y_test)

        feat_folder_name = f"feat_count_{'_'.join(features)}"
        current_feat_path = os.path.join(root_path, feat_folder_name)
        os.makedirs(current_feat_path, exist_ok=True)

        best_weight_path = os.path.join(current_feat_path, "MLPconfig.pth")

        model = MLP_NORM(10, 128, 128, 128, 3).to(device)

        op = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=9.55638933553592e-09)
        loss = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.5, patience=10)

        model_state_dict = {"model": None, "optimizer": None}

        loaders = {
            "train": DataLoader(train_dataset, batch_size=128, shuffle=True),
            "val": DataLoader(val_dataset, batch_size=512, shuffle=False),
            "test": DataLoader(test_dataset, batch_size=512, shuffle=False)
        }

        model.teaching(400, op, scheduler, loaders["train"], loaders["val"], current_feat_path,
                       model_state_dict=model_state_dict, patience=25, loss_func=loss, verbose=True, lr=1e-3, batch_size=128)
        
        checkpoint = torch.load(best_weight_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

        for key, loader in loaders.items():
            res = model.evaluate(loader, name=key, save_path=current_feat_path, device=device)
            metrics_df = pd.DataFrame(res, index=["Дельта Х", "Дельта У", "Дельта Фи"]).T

            metrics_df.to_csv(os.path.join(current_feat_path, 
                                           f"FINAL_metrics_{key}.csv"), 
                                           index_label="Метрики", 
                                           encoding="utf-8-sig")
