
import argparse
import pygame
import config

from game import SnakeGame
from agent import Agent

model_path = "models/"+config.model_name+"/model.pth"


def parse_args():

    parser = argparse.ArgumentParser(
        description="Watch the trained Snake AI play"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "gpu", "cpu"],
        default=None,
        help="Where to run the AI: 'auto' (GPU if available, "
             "else CPU), 'gpu' or 'cpu'. Overrides the setting "
             "in config.py."
    )

    return parser.parse_args()


def play(device=None):

    # Load the agent first: the checkpoint tells us which
    # observation space the model was trained with, and the
    # game has to produce the same kind of states
    agent = Agent(device=device)

    try:
        agent.load(model_path)
    except FileNotFoundError:
        print("No trained model found!")
        print("Run train.py first.")
        return

    # In 'grid' state mode the model's input shape fixes the
    # board size, so the game must use the exact board the
    # model was trained on. The other modes work on any board
    # size, so there the grid_size setting in config.py is used
    grid_size = (
        agent.grid_shape[0]
        if agent.grid_shape is not None else None
    )

    game = SnakeGame(
        state_mode=agent.state_mode,
        grid_size=grid_size
    )

    print("State mode:", agent.state_mode)
    print(
        f"Board: {game.grid_shape[0]}x{game.grid_shape[1]} cells "
        f"({game.width}x{game.height} px, "
        f"cell {game.cell_size} px)"
    )

    # Disable exploration
    agent.epsilon = 0

    agent.model.eval()

    state = game.reset()

    running = True

    print("Watching trained Snake AI!")
    print("Press ESC to quit.")

    while running:

        # Handle events
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        if not running:
            break

        # AI chooses best action
        action = agent.get_action(state, explore=False)

        # Execute action
        reward, game_over, score = game.play_step(action)

        # Get new state
        state = game.get_state()

        # Draw game
        game.draw()

        # Game speed
        game.clock.tick(12)

        # Restart after death
        if game_over:

            print("AI score:", score)

            pygame.time.wait(800)

            state = game.reset()

    game.close()


if __name__ == "__main__":

    args = parse_args()

    play(device=args.device)
