
import pygame
import random

import numpy as np

import config

# Game settings
# Target window size in pixels. The cell size adapts to the
# board size (grid_size in config.py) so the window stays
# roughly this big no matter how many cells the board has
WINDOW_SIZE = 600

BLACK = (20, 20, 20)
GREEN = (0, 200, 0)
DARK_GREEN = (0, 130, 0)
RED = (220, 40, 40)
WHITE = (255, 255, 255)
GRAY = (50, 50, 50)


class SnakeGame:

    def __init__(
        self,
        cell_size=None,
        state_mode=None,
        grid_size=None
    ):
        pygame.init()

        # Board size in cells (the board is always square).
        # Falls back to the grid_size setting in config.py
        if grid_size is None:
            grid_size = config.grid_size

        # The snake starts 3 cells long, so the board needs
        # at least 4x4 cells
        if grid_size < 4:
            raise ValueError(
                f"Grid size must be at least 4, got {grid_size} "
                "(the snake starts 3 cells long)."
            )

        # Pick a cell size that keeps the window a reasonable
        # size, unless one is given explicitly
        if cell_size is None:
            cell_size = max(1, WINDOW_SIZE // grid_size)

        self.cell_size = cell_size

        # Observation space the states are built for:
        #   "classic" | "compact" | "grid" (see config.py).
        # Falls back to the state_mode setting in config.py
        if state_mode is not None:
            self.state_mode = state_mode
        else:
            self.state_mode = config.state_mode

        # Grid size in pixels (can grow during training,
        # see expand_grid)
        self.width = grid_size * self.cell_size
        self.height = grid_size * self.cell_size

        self.screen = None
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 25)

        self.reset()

    @property
    def grid_shape(self):
        """Board size in cells: (rows, cols)."""

        return (
            self.height // self.cell_size,
            self.width // self.cell_size
        )

    def expand_grid(self, factor=1.2):
        """Grow the grid by the given factor (1.2 = +20%)."""

        # The 'grid' state mode feeds the whole board to a CNN
        # with a fixed input shape, so the board cannot grow
        if self.state_mode == "grid":
            print(
                "WARNING: grid expansion is not supported in "
                "'grid' state mode and has been skipped."
            )
            return

        self.width = int(self.width * factor)
        self.height = int(self.height * factor)

        # Keep the grid aligned to whole cells
        self.width -= self.width % self.cell_size
        self.height -= self.height % self.cell_size

        # Force the window to be recreated at the new
        # size the next time the game is drawn
        self.screen = None

    def reset(self):

        # Start the snake in the middle of the grid, snapped to
        # a cell boundary so the head lines up with the food
        # cells (the plain window centre is usually between
        # two cells, and then food could never be reached)
        center_x = (
            (self.width // self.cell_size // 2) * self.cell_size
        )
        center_y = (
            (self.height // self.cell_size // 2) * self.cell_size
        )

        self.snake = [
            (center_x, center_y),
            (center_x - self.cell_size, center_y),
            (center_x - self.cell_size * 2, center_y)
        ]

        # Directions: right, down, left, up
        self.direction = (self.cell_size, 0)

        self.food = self._place_food()

        self.score = 0
        self.frame_iteration = 0
        self.steps_since_food = 0

        return self.get_state()

    def _place_food(self):

        occupied = set(self.snake)

        available = [
            (x, y)
            for x in range(0, self.width, self.cell_size)
            for y in range(0, self.height, self.cell_size)
            if (x, y) not in occupied
        ]

        if not available:
            return None

        return random.choice(available)

    def _is_collision(self, point):

        x, y = point

        # Wall collision
        if (
            x < 0 or x >= self.width or
            y < 0 or y >= self.height
        ):
            return True

        # Snake collision
        return point in self.snake

    def get_state(self):
        """Return the observation for the configured state mode."""

        if self.state_mode == "classic":
            return self.get_state_classic()

        if self.state_mode == "compact":
            return self.get_state_compact()

        if self.state_mode == "grid":
            return self.get_state_grid()

        raise ValueError(
            f"Unknown state mode '{self.state_mode}'. "
            "Use 'classic', 'compact' or 'grid'."
        )

    def _danger_at(self, direction, distance):
        """1 if the cell `distance` steps along `direction`
        (relative to the head) is a wall or part of the snake."""

        head = self.snake[0]
        dx, dy = direction

        point = (
            head[0] + dx * distance,
            head[1] + dy * distance
        )

        return int(self._is_collision(point))

    def get_state_classic(self):
        """Original observation: 11 booleans.

        Danger one cell straight/right/left, moving direction
        and rough food direction.
        """

        head = self.snake[0]

        dx, dy = self.direction

        # Relative directions
        right_dir = (-dy, dx)
        left_dir = (dy, -dx)

        # Direction information
        moving_up = self.direction == (0, -self.cell_size)
        moving_down = self.direction == (0, self.cell_size)
        moving_left = self.direction == (-self.cell_size, 0)
        moving_right = self.direction == (self.cell_size, 0)

        # Food information
        food_left = self.food is not None and self.food[0] < head[0]
        food_right = self.food is not None and self.food[0] > head[0]
        food_up = self.food is not None and self.food[1] < head[1]
        food_down = self.food is not None and self.food[1] > head[1]

        state = [
            self._danger_at((dx, dy), 1),
            self._danger_at(right_dir, 1),
            self._danger_at(left_dir, 1),

            int(moving_up),
            int(moving_down),
            int(moving_left),
            int(moving_right),

            int(food_left),
            int(food_right),
            int(food_up),
            int(food_down)
        ]

        return np.array(state, dtype=np.float32)

    def get_state_compact(self):
        """Enriched observation: 24 values.

        The classic features plus danger 2 and 3 cells ahead
        (so dead ends become visible), real food distances,
        how much of the board the snake fills, and the tail
        direction (where space will free up next step).
        """

        head = self.snake[0]

        dx, dy = self.direction

        # Relative directions
        straight_dir = (dx, dy)
        right_dir = (-dy, dx)
        left_dir = (dy, -dx)

        # Danger 1, 2 and 3 cells ahead in each relative direction
        danger = [
            self._danger_at(direction, distance)
            for direction in (straight_dir, right_dir, left_dir)
            for distance in (1, 2, 3)
        ]

        # Direction information
        moving_up = self.direction == (0, -self.cell_size)
        moving_down = self.direction == (0, self.cell_size)
        moving_left = self.direction == (-self.cell_size, 0)
        moving_right = self.direction == (self.cell_size, 0)

        # Food information
        food_left = self.food is not None and self.food[0] < head[0]
        food_right = self.food is not None and self.food[0] > head[0]
        food_up = self.food is not None and self.food[1] < head[1]
        food_down = self.food is not None and self.food[1] > head[1]

        # Distance to the food, normalized to roughly -1 to 1
        if self.food is not None:
            food_dx = (self.food[0] - head[0]) / self.width
            food_dy = (self.food[1] - head[1]) / self.height
        else:
            food_dx = 0.0
            food_dy = 0.0

        # How much of the board the snake fills (0 to 1)
        total_cells = (
            (self.width // self.cell_size)
            * (self.height // self.cell_size)
        )
        fill_ratio = len(self.snake) / total_cells

        # Direction the tail is travelling (towards the body).
        # The tail tip frees its cell on the next step, so this
        # tells the agent where space will open up
        cell = self.cell_size
        tail_dx = self.snake[-2][0] - self.snake[-1][0]
        tail_dy = self.snake[-2][1] - self.snake[-1][1]

        tail_up = int(tail_dy == -cell)
        tail_down = int(tail_dy == cell)
        tail_left = int(tail_dx == -cell)
        tail_right = int(tail_dx == cell)

        state = [
            *danger,

            int(moving_up),
            int(moving_down),
            int(moving_left),
            int(moving_right),

            int(food_left),
            int(food_right),
            int(food_up),
            int(food_down),

            food_dx,
            food_dy,

            fill_ratio,

            tail_up,
            tail_down,
            tail_left,
            tail_right
        ]

        return np.array(state, dtype=np.float32)

    def get_state_grid(self):
        """Full-board observation: three 0/1 channels
        (head, body, food) shaped (3, rows, cols).

        The whole snake is visible, so the agent can learn to
        plan around its own body instead of only reacting one
        cell ahead.
        """

        rows, cols = self.grid_shape

        state = np.zeros((3, rows, cols), dtype=np.uint8)

        # Channel 0: head
        head = self.snake[0]
        state[0, head[1] // self.cell_size, head[0] // self.cell_size] = 1

        # Channel 1: body (everything behind the head)
        for segment in self.snake[1:]:
            state[
                1,
                segment[1] // self.cell_size,
                segment[0] // self.cell_size
            ] = 1

        # Channel 2: food
        if self.food is not None:
            state[
                2,
                self.food[1] // self.cell_size,
                self.food[0] // self.cell_size
            ] = 1

        return state

    def play_step(self, action):

        self.frame_iteration += 1

        # Actions:
        # 0 = Straight
        # 1 = Right
        # 2 = Left

        dx, dy = self.direction

        if action == 1:
            self.direction = (-dy, dx)

        elif action == 2:
            self.direction = (dy, -dx)

        # Calculate new head position
        dx, dy = self.direction

        new_head = (
            self.snake[0][0] + dx,
            self.snake[0][1] + dy
        )

        reward = config.move_loss
        game_over = False

        ate_food = new_head == self.food

        # Check collision.
        # The tail moves away when food isn't eaten.
        body_to_check = self.snake if ate_food else self.snake[:-1]

        x, y = new_head

        if (
            x < 0 or x >= self.width or
            y < 0 or y >= self.height or
            new_head in body_to_check
        ):
            reward = config.death_loss
            game_over = True

            return reward, game_over, self.score

        # Move snake
        self.snake.insert(0, new_head)

        if ate_food:

            reward = config.apple_reward
            self.score += 1
            self.steps_since_food = 0

            self.food = self._place_food()

            # Board is full
            if self.food is None:
                game_over = True

        else:

            self.snake.pop()
            self.steps_since_food += 1

        # Prevent endless wandering
        if self.steps_since_food > 100 * len(self.snake):
            reward = config.death_loss
            game_over = True

        return reward, game_over, self.score

    def draw(self):

        if self.screen is None:
            self.screen = pygame.display.set_mode(
                (self.width, self.height)
            )
            pygame.display.set_caption("Snake AI - DQN")

        self.screen.fill(BLACK)

        # Grid
        for x in range(0, self.width, self.cell_size):
            pygame.draw.line(
                self.screen, GRAY,
                (x, 0), (x, self.height)
            )

        for y in range(0, self.height, self.cell_size):
            pygame.draw.line(
                self.screen, GRAY,
                (0, y), (self.width, y)
            )

        # Food
        if self.food is not None:
            pygame.draw.circle(
                self.screen,
                RED,
                (
                    self.food[0] + self.cell_size // 2,
                    self.food[1] + self.cell_size // 2
                ),
                self.cell_size // 2
            )

        # Snake
        for i, segment in enumerate(self.snake):

            color = GREEN if i == 0 else DARK_GREEN

            pygame.draw.rect(
                self.screen,
                color,
                (
                    segment[0],
                    segment[1],
                    self.cell_size,
                    self.cell_size
                ),
                border_radius=5
            )

        # Score
        score_text = self.font.render(
            f"Score: {self.score}",
            True,
            WHITE
        )

        self.screen.blit(score_text, (10, 10))

        pygame.display.flip()

    def close(self):
        pygame.quit()
