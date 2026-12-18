from functools import partialmethod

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
    teaching = partialmethod(fit_with_scheduler, batch_progress=True)
    
    evaluate = evaluate_regression

timestamp_main = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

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

train = pd.get_dummies(train_raw, columns=["surf"], prefix="type", prefix_sep="_").astype(float)
val = pd.get_dummies(val_raw, columns=["surf"], prefix="type", prefix_sep="_").astype(float)
test = pd.get_dummies(test_raw, columns=["surf"], prefix="type", prefix_sep="_").astype(float)

filter_cols = ["m1cur", "m2cur", "m3cur", "w1slip", "w2slip", "w3slip"]
train = train[(train[filter_cols] > 1e-2).all(axis=1)]
val = val[(val[filter_cols] > 1e-2).all(axis=1)]
test = test[(test[filter_cols] > 1e-2).all(axis=1)]

features = ["m1vel", "m2vel", "m3vel", "w1slip", "w2slip", "w3slip", "type_brown", "type_gray", "type_green", "type_table"]
targets = ["vx", "vy", "omega"]

print(f"После фильтрации: {len(train)}. До фильтрации: {df.shape[0]}. Потери: {(1-len(train)/df.shape[0])*100:.2f}%")

x_train = torch.tensor(train[features].values, dtype=torch.float32)
y_train = torch.tensor(train[targets].values, dtype=torch.float32)

x_val = torch.tensor(val[features].values, dtype=torch.float32)
y_val = torch.tensor(val[targets].values, dtype=torch.float32)

x_test = torch.tensor(test[features].values, dtype=torch.float32)
y_test = torch.tensor(test[targets].values, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)
val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=512, shuffle=False)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=512, shuffle=False)


timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
root_path = f".//Currents_to_Slippage//MLP_RES_study_{timestamp}"
os.makedirs(root_path, exist_ok=True)

model = MLP_RES(10, 128, 3, 3).to(device)

op = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=9.55638933553592e-09)
loss = nn.MSELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.5, patience=10)

model_state_dict = {"model": None, "optimizer": None}

# model.teaching(400, op, scheduler, train_loader, val_loader, root_path, 
#                model_state_dict=model_state_dict, patience=25, loss_func=loss, verbose=True, lr=1e-3, batch_size=128)

st = torch.load(os.environ["NPM_RES_WEIGHTS"], map_location=device, weights_only=True)
model.load_state_dict(st["model"])

data = {"train": train_loader, "val": val_loader, "test": test_loader}

for key, loader in data.items():
    res = model.evaluate(loader, name=key, save_path=root_path, device=device)
    metrics_df = pd.DataFrame(res, index=["Дельта Х", "Дельта У", "Дельта Фи"]).T

    metrics_df.to_csv(os.path.join(root_path, 
                                    f"FINAL_metrics_{key}.csv"), 
                                    index_label="Метрики", 
                                    encoding="utf-8-sig")
