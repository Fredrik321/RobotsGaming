
import pygame
import random
import config
# Game settings
WIDTH = 600
HEIGHT = 600
CELL_SIZE = 20

BLACK = (20, 20, 20)
GREEN = (0, 200, 0)
DARK_GREEN = (0, 130, 0)
RED = (220, 40, 40)
WHITE = (255, 255, 255)
GRAY = (50, 50, 50)


class SnakeGame:

    def __init__(self, cell_size=CELL_SIZE):
        pygame.init()

        self.cell_size = cell_size

        # Grid size (can grow during training, see expand_grid)
        self.width = WIDTH
        self.height = HEIGHT

        self.screen = None
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 25)

        self.reset()

    def expand_grid(self, factor=1.2):
        """Grow the grid by the given factor (1.2 = +20%)."""

        self.width = int(self.width * factor)
        self.height = int(self.height * factor)

        # Keep the grid aligned to whole cells
        self.width -= self.width % self.cell_size
        self.height -= self.height % self.cell_size

        # Force the window to be recreated at the new
        # size the next time the game is drawn
        self.screen = None

    def reset(self):

        # Start the snake in the middle of the grid
        center_x = self.width // 2
        center_y = self.height // 2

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

        head = self.snake[0]

        dx, dy = self.direction

        # Relative directions
        right_dir = (-dy, dx)
        left_dir = (dy, -dx)

        point_straight = (
            head[0] + dx,
            head[1] + dy
        )

        point_right = (
            head[0] + right_dir[0],
            head[1] + right_dir[1]
        )

        point_left = (
            head[0] + left_dir[0],
            head[1] + left_dir[1]
        )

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
            int(self._is_collision(point_straight)),
            int(self._is_collision(point_right)),
            int(self._is_collision(point_left)),

            int(moving_up),
            int(moving_down),
            int(moving_left),
            int(moving_right),

            int(food_left),
            int(food_right),
            int(food_up),
            int(food_down)
        ]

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
