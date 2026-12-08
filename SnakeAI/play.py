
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

    game = SnakeGame(state_mode=agent.state_mode)

    print("State mode:", agent.state_mode)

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
