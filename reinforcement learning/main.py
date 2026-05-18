import numpy as np
import pygame
import random
import sys
import matplotlib.pyplot as plt
from drawnow import drawnow
from plotter import draw_smooth_graph

WIDTH, HEIGHT = 800, 600
AGENT_WIDTH, AGENT_HEIGHT = 120, 20
BALL_RADIUS = 15
FPS = 60

q_table = np.zeros((20, 20, 3))
LR = 0.1
GAMMA = 0.95
EPS = 0.1

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI Survival: Episode Tracker")
clock = pygame.time.Clock()

font_main = pygame.font.SysFont("Segoe UI", 32, bold=True)
font_sub = pygame.font.SysFont("Segoe UI", 20)


def get_state(bx, ax):
    return int(bx / (WIDTH / 19)), int(ax / (WIDTH / 19))

episodes_history = [0]
scores_history = [0]

plt.ion()
fig = plt.figure(figsize=(7, 4))

agent_x = WIDTH // 2
score = 0
high_score = 0
episode = 0
flash_timer = 0

while True:
    episode += 1
    ball_x = random.randint(BALL_RADIUS, WIDTH - RADIUS if 'RADIUS' in locals() else WIDTH - BALL_RADIUS)
    ball_y = 0
    ball_speed = 7 + (score // 5)

    done = False
    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit();
                sys.exit()

        state = get_state(ball_x, agent_x)
        action = np.argmax(q_table[state]) if random.random() > EPS else random.randint(0, 2)

        if action == 0 and agent_x > 0:
            agent_x -= 15
        elif action == 2 and agent_x < WIDTH - AGENT_WIDTH:
            agent_x += 15

        ball_y += ball_speed

        reward = 0
        if ball_y >= HEIGHT - AGENT_HEIGHT - 25:
            if agent_x - 15 < ball_x < agent_x + AGENT_WIDTH + 15:
                reward = 10
                score += 1
                if score > high_score: high_score = score
            else:
                reward = -20
                score = 0
                flash_timer = 15
                agent_x = WIDTH // 2

            episodes_history.append(episode)

            smooth_score = scores_history[-1] * 0.7 + score * 0.3
            scores_history.append(smooth_score)

            drawnow(lambda: draw_smooth_graph(episodes_history, scores_history))
            done = True

        new_state = get_state(ball_x, agent_x)
        q_table[state + (action,)] += LR * (reward + GAMMA * np.max(q_table[new_state]) - q_table[state + (action,)])
        
        if flash_timer > 0:
            screen.fill((120, 10, 10))
            flash_timer -= 1
        else:
            screen.fill((20, 22, 28))

        pygame.draw.rect(screen, (0, 255, 180), (agent_x, HEIGHT - 40, AGENT_WIDTH, AGENT_HEIGHT), border_radius=10)
        pygame.draw.circle(screen, (255, 200, 0), (int(ball_x), int(ball_y)), BALL_RADIUS)

        txt_ep = font_sub.render(f"EPISODE: {episode}", True, (200, 200, 200))
        txt_streak = font_main.render(f"STREAK: {score}", True, (255, 255, 255))
        txt_best = font_sub.render(f"BEST SCORE: {high_score}", True, (0, 255, 180))

        screen.blit(txt_ep, (20, 20))
        screen.blit(txt_streak, (20, 50))
        screen.blit(txt_best, (20, 95))

        pygame.display.flip()
        clock.tick(FPS)