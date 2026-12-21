std_msgs/Header header

# Тип поверхности
uint8 surface

# Заданные скорости колес: m1, m2, m3 (рад/с)
float32[3] set_velocity

# Реальные скорости: m1, m2, m3 (рад/с)
float32[3] velocity

# Токи в цепи якоря двигателя: m1, m2, m3 (A)
float32[3] current

# Проскальзывание колес: m1, m2, m3
float32[3] slippage

# Приращение координат
float32 delta_x
float32 delta_y
float32 delta_yaw
