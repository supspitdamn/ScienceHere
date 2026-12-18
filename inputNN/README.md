# inputNN

Готовый нейрофизический каскад для прогноза дельта-координат мобильного робота. Он принимает заданные скорости трёх моторов и тип поверхности, затем выдаёт `vx`, `vy` и `omega` для каждой строки. Четыре файла весов входят в комплект в папке `best_NPM_config`.

## Установка

Откройте PowerShell в папке `inputNN`. Команды рассчитаны на Python 3.12.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

Для установки CPU-сборки PyTorch выполните перед установкой зависимостей `& $python -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu`.

## Прогноз по CSV

Создайте `data/commands.csv`. Для каждой строки укажите три заданные скорости и один тип поверхности. Пример для коричневой поверхности и стола.

```csv
m1setvel,m2setvel,m3setvel,type_brown,type_gray,type_green,type_table
0.2,0.2,0.2,1,0,0,0
0.3,0.2,0.1,0,0,0,1
```

```powershell
& $python -m best_NPM_config predict cascade --input data/commands.csv --output outputs/cascade.csv --device cpu
```

Выходной CSV сохраняет исходные столбцы и добавляет `pred_vx`, `pred_vy` и `pred_omega`. Строки идут в исходном порядке.

- Уберите `--device cpu`, чтобы автоматически использовать CUDA, когда она доступна.
- Для входного файла с разделителем `;` и кодировкой Windows-1251 добавьте `--sep ";" --encoding cp1251`. Результат записывается с разделителем-запятой в UTF-8.
- Для столбцов поверхности также поддерживается прежний формат имён, например `type__brown`.
- `& $python -m best_NPM_config list` показывает входы и выходы каскада.

Код обучения и материалы экспериментов хранятся в ветке `archive/training`.
