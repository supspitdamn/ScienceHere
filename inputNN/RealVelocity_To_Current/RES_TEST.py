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
    
    evaluate = partialmethod(evaluate_regression, mape_reference="target")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Обучение на {device}")

df = pd.read_csv(os.environ.get("NPM_RAW_DATA", "data/filtered_robot_data.csv"), encoding="cp1251", sep=";")

df = pd.get_dummies(df[["m1vel", "m2vel", "m3vel", "surf", "m1cur", "m2cur", "m3cur"]], columns = ["surf"], prefix = "type_").astype(float)

train, temp = train_test_split(df, test_size = 0.2, random_state = 42, shuffle = True)
val, test = train_test_split(temp, test_size = 0.5, random_state = 42, shuffle = True)

train = train[(train[["m1cur", "m2cur", "m3cur"]] > 1e-2).all(axis=1)]
val = val[(val[["m1cur", "m2cur", "m3cur"]] > 1e-2).all(axis=1)]
test = test[(test[["m1cur", "m2cur", "m3cur"]] > 1e-2).all(axis=1)]

features = ["m1vel", "m2vel", "m3vel", "type__brown", "type__gray", "type__green", "type__table"]
targets = ["m1cur", "m2cur", "m3cur"]

df.info()

x_train = torch.tensor((train[features].values), dtype = torch.float32)
y_train = torch.tensor((train[targets].values), dtype = torch.float32)

x_val = torch.tensor((val[features].values), dtype = torch.float32)
y_val = torch.tensor((val[targets].values), dtype = torch.float32)

x_test = torch.tensor((test[features].values), dtype = torch.float32)
y_test = torch.tensor((test[targets].values), dtype = torch.float32)

batch_size = 64

train_dataset = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)

val_dataset = TensorDataset(x_val, y_val)
val_loader = DataLoader(val_dataset, batch_size = batch_size, shuffle = True)

test_dataset = TensorDataset(x_test, y_test)
test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = True)

df.info()

timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
root_path = f".//RealVelocity_To_Current//MLP_RES_study_{timestamp}"
os.makedirs(root_path, exist_ok=True)

model = MLP_RES(7, 64, 3, 3).to(device)

op = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-6)
loss = nn.MSELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.5, patience=10)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

model_state_dict = {"model": None, "optimizer": None}

# model.teaching(400, op, scheduler, train_loader, val_loader, root_path, 
#                model_state_dict=model_state_dict, patience=25, loss_func=loss, verbose=True, lr=1e-3, batch_size=128)

st = torch.load(os.environ["NPM_RES_WEIGHTS"], map_location=device, weights_only=True)
model.load_state_dict(st["model"])

data = {"train": train_loader, "val": val_loader, "test": test_loader}

for key, value in data.items():

    res = model.evaluate(value, name=key, save_path=root_path, device=device)

    metrics_df = pd.DataFrame(res, index=["Двигатель 1", "Двигатель 2", "Двигатель 3"]).T

    metrics_df.loc["MAPE, %"] = metrics_df.loc["MAPE"]*100
    metrics_df.drop("MAPE", inplace=True)

    table_path = os.path.join(root_path, f"FINAL_MLP_metrics_{key}.csv")

    metrics_df.to_csv(table_path, index_label="Метрики", encoding="utf-8-sig")
