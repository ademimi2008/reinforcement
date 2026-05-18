import matplotlib.pyplot as plt

# Настраиваем стиль один раз при импорте
plt.style.use('bmh')


def draw_smooth_graph(episodes, scores):
    """Функция, которая будет покадрово перерисовывать график"""
    ax = plt.gca()  # Получаем текущие оси
    ax.clear()  # Очищаем старый кадр

    # Задаем красивый цвет фона
    ax.set_facecolor('#F5F5F5')

    if len(episodes) < 2:
        return

    x_view = episodes[-50:]
    y_view = scores[-50:]

    ax.plot(x_view, y_view, color='#4FB9AF', linewidth=3, label='Текущая серия')

    ax.plot(x_view[-1], y_view[-1], 'o', color='#FF5F5F', markersize=8)

    ax.fill_between(x_view, y_view, color='#4FB9AF', alpha=0.15)

    ax.set_xlim(min(x_view), max(x_view) + 2)
    ax.set_ylim(-0.5, max(15, max(y_view) + 3))

    ax.set_title("Успеваемость агента (Стрик побед)", fontsize=11, weight='bold', color='#333333')
    ax.grid(True, color='gray', linestyle='--', alpha=0.2)