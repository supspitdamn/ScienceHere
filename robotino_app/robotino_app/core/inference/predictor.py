import numpy as np
import torch
from robotino_app.core.inference.models import load_weights, NPM

predictor = NPM(*load_weights()).to("cuda:0" if torch.cuda.is_available() else "cpu").eval()

def predict_states(m1setvel : float, m2setvel : float, m3setvel : float, surface: int)->np.ndarray:

    """
    Инференс разработанной нейросетевой модели Festo Robotino\n
    -----
    Вход:\n
    m**X**setvel - ``м/с``\n
    surface - ``None``\n
    -----
    Выход:\n
    m**X**vel - ``м/с``, m**X**cur - ``А``, w**X**slip - ``None``, vx - ``м/с``, vy - ``м/с``,
    omega - ``рад/c``\n
    """
    
    device = next(predictor.parameters()).device
    surface_encoded = [1 if i == surface - 1 else 0 for i in range(4)]

    input_data = [m1setvel, m2setvel, m3setvel]
    input_data.extend(surface_encoded)
    x = torch.tensor(input_data, dtype=torch.float32, device=device)

    states = None

    with torch.no_grad():

        states = predictor(x)
        states = torch.cat(states, dim=0)

    return states.cpu().numpy()

if __name__ == "__main__":

    print(predict_states(0, 0, 0.6, 1))
