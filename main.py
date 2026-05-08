"""
main_pygame.py — Smart Traffic Simulation with RL
"""

import pygame
import random

from environment import IntersectionEnv
from agent import QLearningAgent


# ─────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────
pygame.init()

WIDTH = 800
HEIGHT = 800

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Smart Traffic Control - RL")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 22)


# ─────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────
GRAY = (40, 40, 40)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

GREEN = (0, 220, 0)
RED = (220, 0, 0)

BLUE = (50, 120, 255)


# ─────────────────────────────────────────────
# ENVIRONMENT + AGENT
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

    # ─────────────────────────
    # MOVE VEHICLE
    # ─────────────────────────
    def move(self, env, cars):

        ns_green = env.phase == 0
        ew_green = env.phase == 1

        # ─────────────────────────
        # SAFE DISTANCE
        # ─────────────────────────
        for other in cars:

            if other == self:
                continue

            if other.direction != self.direction:
                continue

            # SOUTH
            if self.direction == "S":

                if other.y > self.y and other.y - self.y < 35:
                    return

            # NORTH
            elif self.direction == "N":

                if other.y < self.y and self.y - other.y < 35:
                    return

            # EAST
            elif self.direction == "E":

                if other.x > self.x and other.x - self.x < 35:
                    return

            # WEST
            elif self.direction == "W":

                if other.x < self.x and self.x - other.x < 35:
                    return

        # ─────────────────────────
        # INTERSECTION PROTECTION
        # ─────────────────────────
        for other in cars:

            if other == self:
                continue

            in_center_self = (
                300 < self.x < 500 and
                300 < self.y < 500
            )

            in_center_other = (
                300 < other.x < 500 and
                300 < other.y < 500
            )

            # prevent crossing collision
            if in_center_other and not in_center_self:

                if other.direction != self.direction:
                    return

        # ─────────────────────────
        # TRAFFIC LIGHTS
        # ─────────────────────────

        # NORTH → SOUTH
        if self.direction == "S":

            stop_line = 320

            if self.y + self.height >= stop_line and not ns_green:
                return

            self.y += self.speed

        # SOUTH → NORTH
        elif self.direction == "N":

            stop_line = 460

            if self.y <= stop_line and not ns_green:
                return

            self.y -= self.speed

        # WEST → EAST
        elif self.direction == "E":

            stop_line = 320

            if self.x + self.width >= stop_line and not ew_green:
                return

            self.x += self.speed

        # EAST → WEST
        elif self.direction == "W":

            stop_line = 460

            if self.x <= stop_line and not ew_green:
                return

            self.x -= self.speed

    # ─────────────────────────
    # DRAW VEHICLE
    # ─────────────────────────
    def draw(self, screen):

        pygame.draw.rect(
            screen,
            self.color,
            (self.x, self.y, self.width, self.height)
        )


# ─────────────────────────────────────────────
# VEHICLES
# ─────────────────────────────────────────────
cars = []


# ─────────────────────────────────────────────
# SPAWN VEHICLES
# ─────────────────────────────────────────────
def spawn_car():

    direction = random.choice(["N", "S", "E", "W"])

    if direction == "S":
        cars.append(Car(390, -40, "S"))

    elif direction == "N":
        cars.append(Car(370, HEIGHT + 40, "N"))

    elif direction == "E":
        cars.append(Car(-40, 390, "E"))

    elif direction == "W":
        cars.append(Car(WIDTH + 40, 370, "W"))


# ─────────────────────────────────────────────
# DRAW SCENE
# ─────────────────────────────────────────────
def draw_scene(env):

    screen.fill(GRAY)

    # ─────────────────────────
    # ROADS
    # ─────────────────────────
    pygame.draw.rect(screen, BLACK, (300, 0, 200, HEIGHT))
    pygame.draw.rect(screen, BLACK, (0, 300, WIDTH, 200))

    # ─────────────────────────
    # ROAD LINES
    # ─────────────────────────
    pygame.draw.line(screen, WHITE, (400, 0), (400, HEIGHT), 3)
    pygame.draw.line(screen, WHITE, (0, 400), (WIDTH, 400), 3)

    # ─────────────────────────
    # TRAFFIC LIGHTS
    # ─────────────────────────
    ns_green = env.phase == 0
    ew_green = env.phase == 1

    color_ns = GREEN if ns_green else RED
    color_ew = GREEN if ew_green else RED

    # NORTH/SOUTH LIGHTS
    pygame.draw.circle(screen, color_ns, (370, 280), 15)
    pygame.draw.circle(screen, color_ns, (430, 520), 15)

    # EAST/WEST LIGHTS
    pygame.draw.circle(screen, color_ew, (520, 370), 15)
    pygame.draw.circle(screen, color_ew, (280, 430), 15)

    # ─────────────────────────
    # DRAW VEHICLES
    # ─────────────────────────
    for car in cars:
        car.draw(screen)

    # ─────────────────────────
    # TEXT INFO
    # ─────────────────────────
    phase_name = "N/S GREEN" if env.phase == 0 else "E/W GREEN"

    text1 = font.render(f"Cars: {len(cars)}", True, WHITE)
    text2 = font.render(f"Phase: {phase_name}", True, WHITE)

    screen.blit(text1, (20, 20))
    screen.blit(text2, (20, 50))

    pygame.display.update()


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
running = True

spawn_timer = 0

while running:

    clock.tick(60)

    # ─────────────────────────
    # EVENTS
    # ─────────────────────────
    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    # ─────────────────────────
    # RL UPDATE
    # ─────────────────────────
    state = env._get_state()

    s_idx = env.state_to_index(state)

    action = agent.select_action(s_idx)

    next_state, reward, done = env.step(action)

    next_idx = env.state_to_index(next_state)

    agent.update(s_idx, action, reward, next_idx)

    s_idx = next_idx

    # ─────────────────────────
    # SPAWN VEHICLES
    # ─────────────────────────
    spawn_timer += 1

    if spawn_timer >= 40:

        spawn_car()

        spawn_timer = 0

    # ─────────────────────────
    # MOVE VEHICLES
    # ─────────────────────────
    for car in cars:
        car.move(env, cars)

    # ─────────────────────────
    # REMOVE OUTSIDE VEHICLES
    # ─────────────────────────
    cars[:] = [

        car for car in cars

        if -100 < car.x < WIDTH + 100
        and -100 < car.y < HEIGHT + 100
    ]

    # ─────────────────────────
    # DRAW EVERYTHING
    # ─────────────────────────
    draw_scene(env)

# ─────────────────────────────────────────────
# QUIT
# ─────────────────────────────────────────────
pygame.quit()