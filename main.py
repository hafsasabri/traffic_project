"""
main_pygame.py — Smart Traffic Simulation with RL (STABLE FIXED VERSION)
"""

import pygame
import random

from environment import IntersectionEnv
from agent import QLearningAgent


# ─────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────
pygame.init()

WIDTH, HEIGHT = 800, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Smart Traffic Control - RL")

clock = pygame.time.Clock()
FPS = 60

font = pygame.font.SysFont("Arial", 22)

GREEN_DURATION = 10 * FPS
YELLOW_DURATION = 5 * FPS


# ─────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────
GRAY = (40, 40, 40)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

GREEN = (0, 220, 0)
RED = (220, 0, 0)
YELLOW = (255, 215, 0)

BLUE = (50, 120, 255)


# ─────────────────────────────────────────────
# ENV + AGENT
# ─────────────────────────────────────────────
env = IntersectionEnv(seed=42)

agent = QLearningAgent(
    n_states=env.n_states,
    n_actions=env.n_actions,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.1
)

state = env.reset()
s_idx = env.state_to_index(state)


# ─────────────────────────────────────────────
# TRAFFIC LIGHT SYSTEM (SOURCE OF TRUTH)
# ─────────────────────────────────────────────
traffic_phase = 0   # 0 = N/S green, 1 = E/W green
next_phase = 1

light_timer = 0
yellow_timer = 0
yellow_active = False


# ─────────────────────────────────────────────
# CAR CLASS
# ─────────────────────────────────────────────
class Car:

    def __init__(self, x, y, direction):
        self.x = x
        self.y = y
        self.direction = direction
        self.speed = 2
        self.width = 20
        self.height = 20
        self.color = BLUE

    def move(self, cars):

        # ─────────────────────────────
        # FIXED LIGHT LOGIC
        # ─────────────────────────────
        ns_green = (traffic_phase == 0)
        ew_green = (traffic_phase == 1)

        if self.direction in ["N", "S"] and not ns_green:
            return

        if self.direction in ["E", "W"] and not ew_green:
            return

        # ─────────────────────────────
        # SAFE DISTANCE (same direction only)
        # ─────────────────────────────
        for other in cars:

            if other == self or other.direction != self.direction:
                continue

            if self.direction == "S" and other.y > self.y and other.y - self.y < 35:
                return

            if self.direction == "N" and other.y < self.y and self.y - other.y < 35:
                return

            if self.direction == "E" and other.x > self.x and other.x - self.x < 35:
                return

            if self.direction == "W" and other.x < self.x and self.x - other.x < 35:
                return

        # ─────────────────────────────
        # MOVE
        # ─────────────────────────────
        if self.direction == "S":
            self.y += self.speed
        elif self.direction == "N":
            self.y -= self.speed
        elif self.direction == "E":
            self.x += self.speed
        elif self.direction == "W":
            self.x -= self.speed

    def draw(self, screen):
        pygame.draw.rect(screen, self.color, (self.x, self.y, self.width, self.height))


# ─────────────────────────────────────────────
# CARS
# ─────────────────────────────────────────────
cars = []


def spawn_car():
    d = random.choice(["N", "S", "E", "W"])

    if d == "S":
        cars.append(Car(390, -40, "S"))
    elif d == "N":
        cars.append(Car(370, HEIGHT + 40, "N"))
    elif d == "E":
        cars.append(Car(-40, 390, "E"))
    elif d == "W":
        cars.append(Car(WIDTH + 40, 370, "W"))


# ─────────────────────────────────────────────
# DRAW
# ─────────────────────────────────────────────
def draw_scene():

    screen.fill(GRAY)

    pygame.draw.rect(screen, BLACK, (300, 0, 200, HEIGHT))
    pygame.draw.rect(screen, BLACK, (0, 300, WIDTH, 200))

    pygame.draw.line(screen, WHITE, (400, 0), (400, HEIGHT), 3)
    pygame.draw.line(screen, WHITE, (0, 400), (WIDTH, 400), 3)

    # LIGHT COLOR
    if yellow_active:
        if traffic_phase == 0:
            color_ns = YELLOW
            color_ew = RED
        else:
            color_ns = RED
            color_ew = YELLOW
    else:
        if traffic_phase == 0:
            color_ns = GREEN
            color_ew = RED
        else:
            color_ns = RED
            color_ew = GREEN

    pygame.draw.circle(screen, color_ns, (370, 280), 15)
    pygame.draw.circle(screen, color_ns, (430, 520), 15)
    pygame.draw.circle(screen, color_ew, (520, 370), 15)
    pygame.draw.circle(screen, color_ew, (280, 430), 15)

    for car in cars:
        car.draw(screen)

    phase_text = "YELLOW" if yellow_active else ("N/S GREEN" if traffic_phase == 0 else "E/W GREEN")

    screen.blit(font.render(f"Cars: {len(cars)}", True, WHITE), (20, 20))
    screen.blit(font.render(f"Phase: {phase_text}", True, WHITE), (20, 50))

    pygame.display.update()


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
running = True
spawn_timer = 0

while running:

    clock.tick(FPS)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # ─────────────────────────────
    # RL UPDATE (continuous)
    # ─────────────────────────────
    state = env._get_state()
    s_idx = env.state_to_index(state)

    action = agent.select_action(s_idx)

    next_state, reward, done = env.step(traffic_phase)
    next_idx = env.state_to_index(next_state)

    agent.update(s_idx, traffic_phase, reward, next_idx)

    s_idx = next_idx

    # ─────────────────────────────
    # TRAFFIC LIGHT LOGIC
    # ─────────────────────────────
    if yellow_active:

        yellow_timer += 1

        if yellow_timer >= YELLOW_DURATION:
            yellow_active = False
            traffic_phase = next_phase
            yellow_timer = 0
            light_timer = 0

    else:

        light_timer += 1

        if light_timer >= GREEN_DURATION:

            if action != traffic_phase:
                next_phase = action
                yellow_active = True
                yellow_timer = 0

            light_timer = 0

    # ─────────────────────────────
    # SPAWN
    # ─────────────────────────────
    spawn_timer += 1
    if spawn_timer >= 40:
        spawn_car()
        spawn_timer = 0

    # ─────────────────────────────
    # MOVE
    # ─────────────────────────────
    for car in cars:
        car.move(cars)

    cars[:] = [
        car for car in cars
        if -100 < car.x < WIDTH + 100 and -100 < car.y < HEIGHT + 100
    ]

    draw_scene()

pygame.quit()