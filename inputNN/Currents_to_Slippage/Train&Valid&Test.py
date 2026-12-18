from functools import partialmethod

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optimizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import optuna
import datetime
import json
from best_NPM_config.models import MLP as BaseMLP
from mlp_training import evaluate_regression, fit_with_scheduler


class MLP(BaseMLP):
    teaching = fit_with_scheduler
    
    evaluate = partialmethod(evaluate_regression, mape_reference="prediction")
    
    @staticmethod

    def objective(trial, input_size, output_dim, train_dataset, val_dataset, root_path, device = "cpu")->float:

        lr = trial.suggest_float("lr", 1e-4, 1e-2)
        num_layers = trial.suggest_int("num_layers", 1, 5)
        hidden_size = trial.suggest_categorical("hidden_size", [16, 32, 64, 128])
        b_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
        weight_decay = trial.suggest_float("weight_decay", 0, 1e-8)

        layers_struct = [input_size] + [hidden_size]*num_layers + [output_dim]

        trial_model = MLP(*layers_struct).to(device=device)

        trial_op = torch.optim.Adam(trial_model.parameters(), lr=lr, weight_decay=weight_decay)
        trial_loss = nn.MSELoss()
        trial_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=trial_op, factor = 0.5, patience = 10)

        v_load = DataLoader(val_dataset, 
                            batch_size=b_size,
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
            patience=10
        )

        return best_val_loss

if __name__ == "__main__":

    timestamp_main = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    root_dir = r"./Currents_to_Slippage"
    root_path = os.path.join(root_dir, f"Seeking_for_best_features_{timestamp_main}")
    os.makedirs(root_path, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на {device}")

    df = pd.read_csv(os.environ.get("NPM_RAW_DATA", "data/filtered_robot_data.csv"), encoding="cp1251", sep=";")
    
    cols_to_use = ["m1vel", "m2vel", "m3vel", "surf", "m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"]
    df = pd.get_dummies(df[cols_to_use], columns=["surf"], prefix="type_").astype(float)

    train, temp = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
    val, test = train_test_split(temp, test_size=0.5, random_state=42, shuffle=True)

    filter_cols = ["m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"]
    train = train[(train[filter_cols] > 1e-2).all(axis=1)]
    val = val[(val[filter_cols] > 1e-2).all(axis=1)]
    test = test[(test[filter_cols] > 1e-2).all(axis=1)]

    print(f"После фильтрации: {len(train)}. До фильтрации: {df.shape[0]}. Потери: {(1-len(train)/df.shape[0])*100:.2f}%")

    features_variations = [
        ["m1vel", "m2vel", "m3vel"], 
        ["m1cur", "m2cur", "m3cur"], 
        ["m1cur", "m2cur", "m3cur", "type__brown", "type__gray", "type__green", "type__table"], 
        ["m1vel", "m2vel", "m3vel","type__brown", "type__gray", "type__green", "type__table"], 
        ["m1cur", "m2cur", "m3cur", "m1vel", "m2vel", "m3vel", "type__brown", "type__gray", "type__green", "type__table"]
    ] 

    for features in features_variations:

        targets = ["w1slip", "w2slip", "w3slip"]

        print(f"Подбор лучших параметров MLP для набора фичей {", ".join(features)} для таргетов {", ".join(targets)}")
        
        x_train = torch.tensor(train[features].values, dtype=torch.float32)
        y_train = torch.tensor(train[targets].values, dtype=torch.float32)
        x_val = torch.tensor(val[features].values, dtype=torch.float32)
        y_val = torch.tensor(val[targets].values, dtype=torch.float32)
        x_test = torch.tensor(test[features].values, dtype=torch.float32)
        y_test = torch.tensor(test[targets].values, dtype=torch.float32)

        train_dataset = TensorDataset(x_train, y_train)
        val_dataset = TensorDataset(x_val, y_val)
        test_dataset = TensorDataset(x_test, y_test)

        feat_folder_name = f"feat_count_{"_".join(features)}"
        current_feat_path = os.path.join(root_path, feat_folder_name)
        os.makedirs(current_feat_path, exist_ok=True)

        study = optuna.create_study(direction="minimize")

        input_dim = len(features)
        output_dim = len(targets)

        study.optimize(lambda trial: MLP.objective(trial, 
                                                   input_dim, 
                                                   output_dim, 
                                                   train_dataset, 
                                                   val_dataset, 
                                                   current_feat_path, 
                                                   device), 
                                                   n_trials=40)

        best_trial = study.best_trial
        best_struct = [input_dim] + [best_trial.params["hidden_size"]] * best_trial.params["num_layers"] + [output_dim]
        
        folder_name = f"MLP_{best_trial.number}_{'-'.join(map(str, best_struct))}_Adam_{best_trial.params['lr']}_MSELoss_Batch_{best_trial.params['batch_size']}"
        best_weight_path = os.path.abspath(os.path.join(current_feat_path, folder_name, "MLPconfig.pth"))

        result = {
            "features": features,
            "best_trial": best_trial.number,
            "best_loss": best_trial.value,
            "params": best_trial.params,
            "best_model_path": best_weight_path
        }

        with open(os.path.join(current_feat_path, "optuna_results.json"), "w") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        model = MLP(*best_struct).to(device)
        checkpoint = torch.load(best_weight_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

        loaders = {
            "train": DataLoader(train_dataset, batch_size=best_trial.params["batch_size"], shuffle=False),
            "val": DataLoader(val_dataset, batch_size=best_trial.params["batch_size"], shuffle=False),
            "test": DataLoader(test_dataset, batch_size=best_trial.params["batch_size"], shuffle=False)
        }

        for key, loader in loaders.items():
            res = model.evaluate(loader, name=key, save_path=current_feat_path, device=device)
            metrics_df = pd.DataFrame(res, index=["Двигатель 1", "Двигатель 2", "Двигатель 3"]).T
            
            if "MAPE" in metrics_df.index:
                metrics_df.loc["MAPE, %"] = metrics_df.loc["MAPE"] * 100
                metrics_df.drop("MAPE", inplace=True)

            metrics_df.to_csv(os.path.join(current_feat_path, 
                                           f"FINAL_metrics_{key}.csv"), 
                                           index_label="Метрики", 
                                           encoding="utf-8-sig")
