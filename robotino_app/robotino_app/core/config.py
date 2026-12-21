import yaml
from pathlib import Path
from typing import Any

def load_config(path : str | Path)->dict[str, Any]:

    """
    Функция чтения .yaml конфигурации Robotino. 
    Принимает на вход ''path'' - путь до файла конфигурации.
    На выходе возвращает словарь с параметрами Robotino
    """

    config_path = Path(path)

    if not config_path.is_file():

        raise FileNotFoundError(
            f"Не найден файл конфигурации по пути: {config_path}"
        )
    
    with config_path.open("r", encoding="utf-8") as file:

        document = yaml.safe_load(file)
    
    if not isinstance(document, dict):

        raise ValueError("YAML должен быть извлечен как словарь")
    
    robotino = document.get("robotino")

    if not isinstance(robotino, dict):

        raise ValueError(
            "YAML должен содержать 'robotino'-словарь, но содержит что-то другое"
        )

    return robotino


