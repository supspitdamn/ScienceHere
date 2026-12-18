# inputNN

Нейрофизический каскад для модели мобильного робота. В `best_NPM_config` лежат веса четырёх MLP-стадий и трёх LSTM-моделей, которые прогнозируют X, Y и ориентацию Phi.

## Установка

Откройте PowerShell в папке `inputNN`. Для установки используйте Python 3.12.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m best_NPM_config list
```

Для CPU-сборки PyTorch перед установкой `requirements.txt` выполните `& $python -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu`. Команды ниже используют переменную `$python` из примера. В Linux и macOS замените `& $python` на `.venv/bin/python`.

## Прогноз по CSV

Создайте `data/commands.csv` с заданными скоростями трёх моторов и one-hot признаками поверхности. В примере обе строки относятся к коричневой поверхности.

```csv
m1setvel,m2setvel,m3setvel,type_brown,type_gray,type_green,type_table
0.2,0.2,0.2,1,0,0,0
0.3,0.2,0.1,1,0,0,0
```

```powershell
& $python -m best_NPM_config predict cascade --input data/commands.csv --output outputs/cascade.csv
```

В файл добавятся столбцы `pred_*` со скоростями, токами, проскальзыванием и выходами `vx`, `vy`, `omega`. Команда также принимает имена `velocity`, `current`, `slippage`, `delta`, `x`, `y`, `phi`. `list` показывает входы, выходы и размер окна каждой модели. Для столбцов поверхности также поддерживается исторический формат `type__brown` и т. п.

Укажите `--device cpu` для явного запуска на CPU. По умолчанию используется CUDA, если она доступна. Для исходного CSV с разделителем `;` и кодировкой Windows-1251 добавьте `--sep ";" --encoding cp1251`. `--model-dir` указывает на другой каталог с той же структурой весов.

Для `x`, `y` и `phi` подавайте один непрерывный заезд на CSV и располагайте строки в порядке времени. Первые 12 динамических признаков уже должны быть стандартизированы параметрами обучающей выборки. Эти параметры в комплекте LSTM не сохранены. Поверхности и исторические координаты подаются в исходном масштабе. Окно для X содержит 15 строк, для Y — 10, для Phi — 20. Прогноз записывается в строку после окна истории, поэтому первые 15, 10 или 20 строк соответственно остаются без прогноза. Phi выдаёт `sin(ang)` и `cos(ang)`.

## Проверка на траекториях

```powershell
& $python -m testing_trajectories.test_tr --square data/square.csv --circle data/circle.csv
```

В каждом CSV нужны `t` в миллисекундах, `surf` со значениями `brown`, `gray`, `green`, `table`, заданные и измеренные скорости моторов, токи, `w1vel…w3vel`, `w1effvel…w3effvel`, `vx`, `vy`, `omega`. Скрипт вычисляет проскальзывание и сохраняет метрики, временные ряды и графики интегральной траектории в `outputs/trajectories`. Для сравнения с предыдущим запуском передайте вместе `--baseline-metrics путь/FINAL_NPM_metrics_test.xlsx` и `--baseline-data путь/robot_data_with_chunks.csv`.

## Полный каскад и авторегрессия

```powershell
& $python -m 'neuro_physical_model.Train&Valid&Test' --data data/robot_data_with_chunks.csv
& $python -m experiment.trt x --data data/robot_data_with_chunks.csv
```

Первый скрипт собирает MLP и LSTM из `best_NPM_config`, стандартизирует динамические признаки по обучающей части выбранной сессии и сохраняет оценку полного каскада в `outputs/npm`. CSV должен содержать `t`, `surf_copy`, `speedamp`, `movedir`, входы и измеренные выходы каскада, а также `xpos`, `ypos`, `sin(ang)`, `cos(ang)`. Сессию можно указать через `--session`. Добавьте `--epochs 20`, чтобы дообучить каскад и сохранить лучшие веса, или `--trained-weights путь/best_model.pth`, чтобы оценить уже дообученный вариант.

Второй скрипт проверяет авторегрессию по измеренным динамическим признакам и сохраняет график в `outputs/autoregression`. Выберите `x`, `y` или `phi`. В этом CSV также нужен `unique_chunk_key`. Для воспроизводимого запуска укажите `--chunk`, `--start` и `--steps`. Ключ `--show` открывает графики после сохранения.

## Обучение отдельных стадий

Исходный CSV для MLP читается из `data/filtered_robot_data.csv` с разделителем `;` и кодировкой Windows-1251. Для другого пути задайте `$env:NPM_RAW_DATA`. Каждый скрипт сохраняет результаты в папке своей стадии.

```powershell
& $python -m 'SetVelocity_To_RealVelocity.Train&Valid&Test_M1'
& $python -m 'RealVelocity_To_Current.Train&Valid&Test'
& $python -m 'Currents_to_Slippage.Train&Valid&Test'
& $python -m 'Slippage_to_DeltaCoords.Train&Valid&Test'
```

Для обучения X или Y через `& $python -m RNN.trt` задайте `$env:NPM_COORDINATE = "x"` или `"y"` (по умолчанию Y). Путь к CSV можно указать через `$env:NPM_SEQUENCE_DATA`. Обучение Phi запускается через `& $python -m RNN.Phi.trt_phi` и читает `NPM_RAW_DATA`. Экспериментальные `RES_TEST` запускаются аналогично через `-m имя_папки.RES_TEST`. Для оценки ранее обученной остаточной модели укажите путь к её весам в `$env:NPM_RES_WEIGHTS`.

CSV с данными, результаты запусков и новые веса игнорируются Git. Исключения в `.gitignore` позволяют добавить в Git комплект предобученных весов в `best_NPM_config`.
