from flask import Flask, render_template_string, jsonify, request
from flask_socketio import SocketIO, emit
import numpy as np
import random
import matplotlib.pyplot as plt
import io
import base64
import time

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*")

# ============= ПАРАМЕТРЫ ИГРЫ =============
GAME_WIDTH = 800
GAME_HEIGHT = 600
AGENT_WIDTH = 120
AGENT_HEIGHT = 20
BALL_RADIUS = 15

# ============= RL ПАРАМЕТРЫ =============
Q_TABLE = np.zeros((20, 20, 3))
LEARNING_RATE = 0.1
GAMMA = 0.95
EPSILON = 0.1

# ============= ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ =============
game_state = {
    'running': False,
    'agent_x': GAME_WIDTH // 2,
    'ball_x': 0,
    'ball_y': 0,
    'ball_speed': 5,
    'score': 0,
    'high_score': 0,
    'episode': 0
}

episodes_history = [0]
scores_history = [0]
scores_raw = [0]


def get_state(ball_x, agent_x):
    grid_width = GAME_WIDTH / 19
    return min(19, int(ball_x / grid_width)), min(19, int(agent_x / grid_width))


def update_q_table(state, action, reward, new_state):
    old_value = Q_TABLE[state + (action,)]
    future_max = np.max(Q_TABLE[new_state])
    new_value = old_value + LEARNING_RATE * (reward + GAMMA * future_max - old_value)
    Q_TABLE[state + (action,)] = new_value


def get_action(state, training=True):
    if training and random.random() < EPSILON:
        return random.randint(0, 2)
    return np.argmax(Q_TABLE[state])


def apply_action(action, agent_x):
    if action == 0:
        return max(0, agent_x - 15)
    elif action == 2:
        return min(GAME_WIDTH - AGENT_WIDTH, agent_x + 15)
    return agent_x


HTML_CODE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Survival - Обучение с подкреплением</title>
    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 {
            text-align: center;
            color: white;
            margin-bottom: 20px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .game-container {
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            justify-content: center;
        }
        .game-area {
            background: #1a1a2e;
            border-radius: 20px;
            padding: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }
        canvas {
            border-radius: 10px;
            display: block;
            margin: 0 auto;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            cursor: pointer;
        }
        .controls {
            background: #16213e;
            border-radius: 20px;
            padding: 20px;
            width: 300px;
            color: white;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }
        .stats {
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 15px;
            margin-bottom: 20px;
        }
        .stat-item {
            display: flex;
            justify-content: space-between;
            margin: 10px 0;
            font-size: 1.1em;
        }
        .stat-label { font-weight: bold; color: #4FB9AF; }
        .stat-value { font-family: monospace; font-size: 1.2em; font-weight: bold; }
        button {
            width: 100%;
            padding: 12px;
            margin: 10px 0;
            border: none;
            border-radius: 10px;
            font-size: 1em;
            font-weight: bold;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.3);
        }
        .btn-start {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .btn-reset {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        .control-group { margin: 20px 0; }
        .control-group label {
            display: block;
            margin-bottom: 8px;
            font-size: 0.9em;
            color: #4FB9AF;
        }
        input[type="range"] { width: 100%; cursor: pointer; }
        .param-value {
            display: inline-block;
            margin-left: 10px;
            font-family: monospace;
            font-size: 0.9em;
        }
        .graph-container {
            margin-top: 30px;
            background: #1a1a2e;
            border-radius: 20px;
            padding: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }
        .graph-container img { width: 100%; border-radius: 10px; }
        .badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 5px;
            font-size: 0.8em;
            margin-left: 10px;
        }
        .badge-train {
            background: #4CAF50;
            animation: pulse 1s infinite;
        }
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        .manual-controls {
            margin-top: 15px;
            text-align: center;
        }
        .manual-btn {
            width: 60px;
            margin: 5px;
            background: #4FB9AF;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 AI Survival: Обучение с подкреплением 🎯</h1>

        <div class="game-container">
            <div class="game-area">
                <canvas id="gameCanvas" width="800" height="600"></canvas>
            </div>

            <div class="controls">
                <div class="stats">
                    <div class="stat-item">
                        <span class="stat-label">🎮 Эпизод:</span>
                        <span class="stat-value" id="episode">0</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">🏆 Текущая серия:</span>
                        <span class="stat-value" id="score">0</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">⭐ Рекорд:</span>
                        <span class="stat-value" id="highScore">0</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">🧠 Epsilon:</span>
                        <span class="stat-value" id="epsilon">0.10</span>
                    </div>
                </div>

                <button class="btn-start" id="startBtn">▶ Начать обучение</button>
                <button class="btn-reset" id="resetBtn">🔄 Сбросить обучение</button>

                <div class="manual-controls">
                    <button id="leftBtn" class="manual-btn" style="background: #FF6B6B;">◀ Влево</button>
                    <button id="rightBtn" class="manual-btn" style="background: #4ECDC4;">Вправо ▶</button>
                </div>

                <div class="control-group">
                    <label>📚 Learning Rate: 
                        <span id="lrValue" class="param-value">0.10</span>
                    </label>
                    <input type="range" id="learningRate" min="0.01" max="0.5" step="0.01" value="0.1">
                </div>

                <div class="control-group">
                    <label>🎯 Gamma: 
                        <span id="gammaValue" class="param-value">0.95</span>
                    </label>
                    <input type="range" id="gamma" min="0.5" max="0.99" step="0.01" value="0.95">
                </div>

                <div class="control-group">
                    <label>🔍 Epsilon: 
                        <span id="epsValue" class="param-value">0.10</span>
                    </label>
                    <input type="range" id="epsilonSlider" min="0.01" max="0.5" step="0.01" value="0.1">
                </div>

                <div class="stats" style="margin-top: 20px;">
                    <div class="stat-item">
                        <span class="stat-label">📊 Статус:</span>
                        <span class="stat-value" id="status">Остановлен</span>
                    </div>
                </div>
            </div>
        </div>

        <div class="graph-container">
            <h3 style="color: white; margin-bottom: 15px;">📈 Прогресс обучения</h3>
            <img id="statsPlot" alt="График обучения">
        </div>
    </div>

    <script>
        const canvas = document.getElementById('gameCanvas');
        const ctx = canvas.getContext('2d');

        const GAME_WIDTH = 800;
        const GAME_HEIGHT = 600;
        const AGENT_WIDTH = 120;
        const AGENT_HEIGHT = 20;
        const BALL_RADIUS = 15;

        let gameState = {
            agent_x: GAME_WIDTH / 2,
            ball_x: 400,
            ball_y: 0,
            score: 0,
            episode: 0
        };

        let trainingActive = false;
        let socket = io();

        function drawGame() {
            ctx.clearRect(0, 0, GAME_WIDTH, GAME_HEIGHT);

            const gradient = ctx.createLinearGradient(0, 0, 0, GAME_HEIGHT);
            gradient.addColorStop(0, '#1a1a2e');
            gradient.addColorStop(1, '#16213e');
            ctx.fillStyle = gradient;
            ctx.fillRect(0, 0, GAME_WIDTH, GAME_HEIGHT);

            // Платформа
            ctx.shadowBlur = 10;
            ctx.shadowColor = '#4FB9AF';
            ctx.fillStyle = '#4FB9AF';
            ctx.fillRect(gameState.agent_x, GAME_HEIGHT - 40, AGENT_WIDTH, AGENT_HEIGHT);

            // Шарик
            const ballGradient = ctx.createRadialGradient(
                gameState.ball_x, gameState.ball_y, 0,
                gameState.ball_x, gameState.ball_y, BALL_RADIUS
            );
            ballGradient.addColorStop(0, '#FFE66D');
            ballGradient.addColorStop(1, '#FF6B6B');
            ctx.fillStyle = ballGradient;
            ctx.beginPath();
            ctx.arc(gameState.ball_x, gameState.ball_y, BALL_RADIUS, 0, Math.PI * 2);
            ctx.fill();

            ctx.shadowBlur = 0;
            ctx.strokeStyle = '#4FB9AF';
            ctx.lineWidth = 2;
            ctx.strokeRect(gameState.agent_x, GAME_HEIGHT - 40, AGENT_WIDTH, AGENT_HEIGHT);

            ctx.fillStyle = 'white';
            ctx.font = 'bold 20px "Segoe UI"';
            ctx.fillText(`Score: ${gameState.score}`, 20, 50);
            ctx.fillText(`Episode: ${gameState.episode}`, 20, 90);
        }

        async function updateStats() {
            const response = await fetch('/get_stats');
            const data = await response.json();
            document.getElementById('statsPlot').src = 'data:image/png;base64,' + data.plot;
            document.getElementById('epsilon').innerText = data.epsilon.toFixed(3);
            document.getElementById('epsValue').innerText = data.epsilon.toFixed(3);
        }

        socket.on('connect', () => {
            console.log('Connected to server');
        });

        socket.on('game_update', (data) => {
            gameState.agent_x = data.agent_x;
            gameState.ball_x = data.ball_x;
            gameState.ball_y = data.ball_y;
            gameState.score = data.score;
            gameState.episode = data.episode;

            document.getElementById('score').innerText = data.score;
            document.getElementById('episode').innerText = data.episode;

            drawGame();
        });

        socket.on('episode_end', (data) => {
            gameState.score = data.score;
            gameState.episode = data.episode;
            document.getElementById('highScore').innerText = data.high_score;
            document.getElementById('status').innerHTML = '🎓 Эпизод завершен';
            setTimeout(() => {
                if (trainingActive) {
                    document.getElementById('status').innerHTML = '🧠 Обучение... <span class="badge badge-train">ACTIVE</span>';
                }
            }, 2000);
            updateStats();
        });

        socket.on('training_reset', (data) => {
            gameState.score = 0;
            gameState.episode = 0;
            document.getElementById('score').innerText = '0';
            document.getElementById('episode').innerText = '0';
            document.getElementById('highScore').innerText = '0';
            updateStats();
            alert(data.message);
        });

        socket.on('params_updated', (data) => {
            document.getElementById('lrValue').innerText = data.learning_rate.toFixed(3);
            document.getElementById('gammaValue').innerText = data.gamma.toFixed(3);
            document.getElementById('epsValue').innerText = data.epsilon.toFixed(3);
        });

        document.getElementById('startBtn').onclick = () => {
            if (!trainingActive) {
                trainingActive = true;
                socket.emit('start_training');
                document.getElementById('status').innerHTML = '🧠 Обучение... <span class="badge badge-train">ACTIVE</span>';
            }
        };

        document.getElementById('resetBtn').onclick = () => {
            if (confirm('Сбросить всё обучение? Q-таблица будет очищена!')) {
                trainingActive = false;
                socket.emit('reset_training');
                document.getElementById('status').innerHTML = 'Остановлен';
                updateStats();
            }
        };

        // Ручное управление
        document.getElementById('leftBtn').onclick = () => {
            socket.emit('manual_move', { direction: 'left' });
        };

        document.getElementById('rightBtn').onclick = () => {
            socket.emit('manual_move', { direction: 'right' });
        };

        document.getElementById('learningRate').oninput = (e) => {
            const val = parseFloat(e.target.value);
            document.getElementById('lrValue').innerText = val.toFixed(3);
            socket.emit('update_params', { learning_rate: val });
        };

        document.getElementById('gamma').oninput = (e) => {
            const val = parseFloat(e.target.value);
            document.getElementById('gammaValue').innerText = val.toFixed(3);
            socket.emit('update_params', { gamma: val });
        };

        document.getElementById('epsilonSlider').oninput = (e) => {
            const val = parseFloat(e.target.value);
            document.getElementById('epsValue').innerText = val.toFixed(3);
            socket.emit('update_params', { epsilon: val });
        };

        drawGame();
        updateStats();
        setInterval(updateStats, 3000);
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_CODE)


@app.route('/get_stats')
def get_stats():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.patch.set_facecolor('#1a1a2e')

    ax1.set_facecolor('#16213e')
    if len(episodes_history) > 1:
        ax1.plot(episodes_history[-100:], scores_history[-100:],
                 color='#4FB9AF', linewidth=2, label='Сглаженная серия')
        ax1.plot(episodes_history[-100:], scores_raw[-100:],
                 color='#FF5F5F', linewidth=1, alpha=0.3, label='Реальные очки')
    ax1.set_title('Прогресс обучения', color='white', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Эпизод', color='white')
    ax1.set_ylabel('Очки', color='white')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    ax1.tick_params(colors='white')

    q_actions = Q_TABLE.mean(axis=(0, 1))
    actions = ['Влево', 'Стоять', 'Вправо']
    bars = ax2.bar(actions, q_actions, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax2.set_title('Предпочтения агента', color='white', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Средняя ценность', color='white')
    ax2.set_facecolor('#16213e')
    ax2.tick_params(colors='white')
    ax2.grid(True, alpha=0.2)

    for bar, val in zip(bars, q_actions):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{val:.2f}', ha='center', va='bottom', color='white')

    buffer = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buffer, format='png', facecolor='#1a1a2e', dpi=100)
    buffer.seek(0)
    plot_data = base64.b64encode(buffer.getvalue()).decode()
    plt.close()

    return jsonify({
        'plot': plot_data,
        'episode': game_state['episode'],
        'score': game_state['score'],
        'high_score': game_state['high_score'],
        'epsilon': EPSILON
    })


@socketio.on('start_training')
def start_training(data):
    if game_state['running']:
        return

    game_state['running'] = True
    game_state['episode'] += 1
    game_state['score'] = 0
    game_state['ball_x'] = random.randint(BALL_RADIUS, GAME_WIDTH - BALL_RADIUS)
    game_state['ball_y'] = 0
    game_state['ball_speed'] = 7
    game_state['agent_x'] = GAME_WIDTH // 2

    socketio.start_background_task(game_loop)


@socketio.on('manual_move')
def manual_move(data):
    """Ручное управление платформой"""
    if data['direction'] == 'left':
        game_state['agent_x'] = max(0, game_state['agent_x'] - 30)
    elif data['direction'] == 'right':
        game_state['agent_x'] = min(GAME_WIDTH - AGENT_WIDTH, game_state['agent_x'] + 30)

    socketio.emit('game_update', {
        'agent_x': game_state['agent_x'],
        'ball_x': game_state['ball_x'],
        'ball_y': game_state['ball_y'],
        'score': game_state['score'],
        'episode': game_state['episode']
    })


def game_loop():
    episode_done = False

    while game_state['running'] and not episode_done:
        # Получаем состояние
        state = get_state(game_state['ball_x'], game_state['agent_x'])

        # Выбираем действие
        action = get_action(state, training=True)

        # Применяем действие
        game_state['agent_x'] = apply_action(action, game_state['agent_x'])

        # Двигаем мяч
        game_state['ball_y'] += game_state['ball_speed']

        reward = 0

        # Проверяем столкновение с платформой
        if game_state['ball_y'] >= GAME_HEIGHT - AGENT_HEIGHT - BALL_RADIUS:
            # Попадание?
            if (game_state['agent_x'] - BALL_RADIUS < game_state['ball_x'] <
                    game_state['agent_x'] + AGENT_WIDTH + BALL_RADIUS):
                reward = 10
                game_state['score'] += 1
                if game_state['score'] > game_state['high_score']:
                    game_state['high_score'] = game_state['score']
                # Увеличиваем скорость с каждым очком
                game_state['ball_speed'] = 7 + (game_state['score'] // 5)
            else:
                reward = -20
                # Конец эпизода
                episodes_history.append(game_state['episode'])
                scores_raw.append(game_state['score'])
                smooth_score = scores_history[-1] * 0.7 + game_state['score'] * 0.3
                scores_history.append(smooth_score)

                socketio.emit('episode_end', {
                    'episode': game_state['episode'],
                    'score': game_state['score'],
                    'high_score': game_state['high_score']
                })

                episode_done = True
                game_state['running'] = False
                break

            # Сбрасываем мяч
            game_state['ball_x'] = random.randint(BALL_RADIUS, GAME_WIDTH - BALL_RADIUS)
            game_state['ball_y'] = 0

        # Обновляем Q-таблицу (только если не конец эпизода)
        if not episode_done:
            new_state = get_state(game_state['ball_x'], game_state['agent_x'])
            update_q_table(state, action, reward, new_state)

        # Отправляем обновление клиенту
        socketio.emit('game_update', {
            'agent_x': game_state['agent_x'],
            'ball_x': game_state['ball_x'],
            'ball_y': game_state['ball_y'],
            'score': game_state['score'],
            'episode': game_state['episode']
        })

        # Задержка для контроля FPS
        socketio.sleep(0.016)


@socketio.on('reset_training')
def reset_training():
    global Q_TABLE, episodes_history, scores_history, scores_raw, EPSILON, LEARNING_RATE, GAMMA
    Q_TABLE = np.zeros((20, 20, 3))
    episodes_history = [0]
    scores_history = [0]
    scores_raw = [0]
    game_state['score'] = 0
    game_state['high_score'] = 0
    game_state['episode'] = 0
    game_state['running'] = False
    game_state['ball_x'] = 0
    game_state['ball_y'] = 0
    EPSILON = 0.1
    LEARNING_RATE = 0.1
    GAMMA = 0.95

    socketio.emit('training_reset', {'message': 'Обучение сброшено!'})


@socketio.on('update_params')
def update_params(data):
    global LEARNING_RATE, GAMMA, EPSILON

    if 'learning_rate' in data:
        LEARNING_RATE = float(data['learning_rate'])
    if 'gamma' in data:
        GAMMA = float(data['gamma'])
    if 'epsilon' in data:
        EPSILON = float(data['epsilon'])

    socketio.emit('params_updated', {
        'learning_rate': LEARNING_RATE,
        'gamma': GAMMA,
        'epsilon': EPSILON
    })


if __name__ == '__main__':
    print("🎮 Сервер запущен! Откройте http://localhost:5000 в браузере")
    socketio.run(app, debug=False, port=5000, allow_unsafe_werkzeug=True)