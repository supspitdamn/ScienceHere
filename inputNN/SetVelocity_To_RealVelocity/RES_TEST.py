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

from best_NPM_config.models import MLP_RES as BaseMLP_RES
from mlp_training import evaluate_regression, fit_with_scheduler


class MLP_RES(BaseMLP_RES):
    teaching = fit_with_scheduler
    
    evaluate = evaluate_regression

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Обучение на {device}")

df_raw = pd.read_csv(os.environ.get("NPM_RAW_DATA", "data/filtered_robot_data.csv"), encoding="cp1251", sep=";")

for col in ["m1setvel", "m2setvel", "m3setvel", "m1vel", "m2vel", "m3vel"]:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
df_raw = df_raw.dropna(subset=["m1setvel", "m2setvel", "m3setvel", "m1vel", "m2vel", "m3vel"]).reset_index(drop=True)

train_raw, temp_raw = train_test_split(df_raw, test_size=0.2, random_state=42, shuffle=True, stratify=df_raw["surf"])
val_raw, test_raw = train_test_split(temp_raw, test_size=0.5, random_state=42, shuffle=True, stratify=temp_raw["surf"])

def prepare_split(df_split):
    surf_cols = ["surf"]
    vel_cols = ["m1vel", "m2vel", "m3vel"]
    setvel_cols = ["m1setvel", "m2setvel", "m3setvel"]

    df_vel = df_split.melt(id_vars=surf_cols, value_vars=vel_cols, value_name="mvel")
    df_setvel = df_split.melt(value_vars=setvel_cols, value_name="msetvel")

    final_split = pd.concat([df_vel[["mvel", "surf"]], df_setvel["msetvel"]], axis=1)
    final_split = pd.get_dummies(final_split, columns=["surf"], prefix="type", prefix_sep="_")
    return final_split

train = prepare_split(train_raw)
val = prepare_split(val_raw)
test = prepare_split(test_raw)

features = ["msetvel", "type_brown", "type_gray", "type_green", "type_table"]
targets = ["mvel"]

x_train = torch.tensor(train[features].values.astype(np.float32), dtype=torch.float32).to(device)
y_train = torch.tensor(train[targets].values.astype(np.float32), dtype=torch.float32).to(device)

x_val = torch.tensor(val[features].values.astype(np.float32), dtype=torch.float32).to(device)
y_val = torch.tensor(val[targets].values.astype(np.float32), dtype=torch.float32).to(device)

x_test = torch.tensor(test[features].values.astype(np.float32), dtype=torch.float32).to(device)
y_test = torch.tensor(test[targets].values.astype(np.float32), dtype=torch.float32).to(device)

train_dataset = TensorDataset(x_train, y_train)
val_dataset = TensorDataset(x_val, y_val)
test_dataset = TensorDataset(x_test, y_test)

timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
root_path = f".//SetVelocity_to_RealVelocity//MLP_study_{timestamp}"
os.makedirs(root_path, exist_ok=True)

model = MLP_RES(5, 32, 3, 1).to(device)

op = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-6)
loss = nn.MSELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.5, patience=10)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

model_state_dict = {"model": None, "optimizer": None}

model.teaching(200, op, scheduler, train_loader, val_loader, root_path, 
               model_state_dict=model_state_dict, patience=25, loss_func=loss, verbose=True, lr=1e-3, batch_size=128)

data = {"train": train_loader, "val": val_loader, "test": test_loader}

for key, value in data.items():
    res = model.evaluate(value, name=key, save_path=root_path, device=device)
    metrics_df = pd.DataFrame(res, index=["Общая по двигателям"]).T
    table_path = os.path.join(root_path, f"FINAL_MLP_metrics_{key}.csv")
    metrics_df.to_csv(table_path, index_label="Метрики", encoding="utf-8-sig")
