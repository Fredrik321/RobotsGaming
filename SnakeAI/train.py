
import argparse
import json
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import torch
import config
from game import SnakeGame
from agent import Agent

# Score window size for calculating the average score
window_size = 100

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train the Snake DQN agent"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "gpu", "cpu"],
        default=None,
        help="Where to run the training: 'auto' (GPU if available, "
             "else CPU), 'gpu' or 'cpu'. Overrides the setting "
             "in config.py."
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=config.epochs,
        help="Number of episodes to train."
    )

    parser.add_argument(
        "--state",
        choices=["classic", "compact", "grid"],
        default=None,
        help="Observation space to train with: 'classic' (11 features), "
             "'compact' (24 features) or 'grid' (full board + CNN). "
             "Overrides the setting in config.py."
    )

    parser.add_argument(
        "--grid",
        type=int,
        default=None,
        help="Board size in cells (square), e.g. --grid 5 for a "
             "5x5 board. Overrides grid_size in config.py. "
             "Must be at least 4."
    )

    return parser.parse_args()


def plot_training(
    scores, average_scores, epsilon_history, filename,
    title="Snake DQN Training"
):

    fig, (score_axis, epsilon_axis) = plt.subplots(
        2, 1, figsize=(10, 8)
    )

    # Score per episode
    score_axis.plot(scores, label="Score")
    score_axis.plot(average_scores, label="Average score")

    score_axis.set_xlabel("Episode")
    score_axis.set_ylabel("Score")
    score_axis.set_title(title)

    score_axis.legend()
    score_axis.grid()

    # Exploration rate per episode
    epsilon_axis.plot(epsilon_history, color="orange", label="Epsilon")

    epsilon_axis.set_xlabel("Episode")
    epsilon_axis.set_ylabel("Epsilon")
    epsilon_axis.set_title("Exploration rate")

    epsilon_axis.legend()
    epsilon_axis.grid()

    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)



def train(
    device=None,
    episodes=config.epochs,
    state_mode=None,
    grid_size=None
):

    # Which observation space to use (CLI flag overrides config.py)
    mode = (
        state_mode if state_mode is not None else config.state_mode
    )

    if mode not in ("classic", "compact", "grid"):
        raise ValueError(
            f"Unknown state mode '{mode}'. "
            "Use 'classic', 'compact' or 'grid'."
        )

    print("State mode:", mode)

    start_time = time.time()

    game = SnakeGame(state_mode=mode, grid_size=grid_size)
    agent = Agent(
        device=device,
        state_mode=mode,
        grid_shape=game.grid_shape
    )

    # Board size at the start of training, in cells
    initial_grid = game.grid_shape

    print(
        f"Board: {initial_grid[0]}x{initial_grid[1]} cells "
        f"({game.width}x{game.height} px, "
        f"cell {game.cell_size} px)"
    )

    scores = []
    average_scores = []
    epsilon_history = []

    total_score = 0
    record = 0

    # Expand the grid once this many episodes are done.
    # The 'grid' state mode has a fixed network input shape,
    # so the board cannot grow mid-training there
    expand_episode = episodes // 5
    grid_expanded = False
    grid_expansion_active = (
        config.GRID_EXPANSION_ENABLED and mode != "grid"
    )

    if config.GRID_EXPANSION_ENABLED and not grid_expansion_active:
        print(
            "NOTE: GRID_EXPANSION_ENABLED is ignored for the "
            "'grid' state mode (the CNN expects a fixed board size)."
        )

    for episode in range(1, episodes + 1):

        state = game.reset()

        game_over = False
        score = 0

        while not game_over:

            # AI chooses action
            action = agent.get_action(state)

            # Execute action
            reward, game_over, score = game.play_step(action)

            # Get next state
            next_state = game.get_state()

            # Store experience
            agent.remember(
                state,
                action,
                reward,
                next_state,
                game_over
            )

            # Train neural network
            agent.learn()

            state = next_state

        # Episode finished
        scores.append(score)
        epsilon_history.append(agent.epsilon)



        average_score = sum(scores[-window_size:]) / len(scores[-window_size:])
        average_scores.append(average_score)

        if score > record:
            record = score

        # Print progress
        if episode % 10 == 0:

            print(
                f"Episode: {episode} | "
                f"Score: {score} | "
                f"Record: {record} | "
                f"Average: {average_score:.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

        # Update training graph (progress preview in the
        # current directory)
        if episode % 50 == 0:
            plot_training(
                scores,
                average_scores,
                epsilon_history,
                "training.png",
                title=f"Snake DQN Training - {mode} state"
            )

        # Expand the grid once 1/5 of the episodes have passed
        if grid_expansion_active and not grid_expanded and expand_episode > 0 and episode >= expand_episode:
            game.expand_grid(config.GRID_EXPANSION_FACTOR)
            grid_expanded = True

            print(
                f"--- Grid expanded by "
                f"{round((config.GRID_EXPANSION_FACTOR - 1) * 100)}% "
                f"to {game.width}x{game.height} ---"
            )

    # Final save: model, graph and results all go
    # into the model folder together
    agent.save()

    training_duration = time.time() - start_time

    # Save the final training graph next to the model
    plot_training(
        scores,
        average_scores,
        epsilon_history,
        os.path.join(agent.model_folder, "training.png"),
        title=f"Snake DQN Training - {mode} state"
    )

    # Save the results and useful information about the training
    results = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_seconds": round(training_duration, 1),
        "episodes": episodes,
        "state_mode": mode,
        "device": str(agent.device),
        "torch_version": torch.__version__,
        "model_architecture": str(agent.model),
        "grid": {
            "initial_size_cells": f"{initial_grid[0]}x{initial_grid[1]}",
            "expansion_factor": config.GRID_EXPANSION_FACTOR,
            "expanded_at_episode": expand_episode if grid_expanded else None,
            "final_size": f"{game.width}x{game.height}",
            "final_size_cells": f"{game.grid_shape[0]}x{game.grid_shape[1]}"
        },
        "final": {
            "record_score": record,
            "average_score": round(average_scores[-1], 2) if average_scores else 0,
            "last_score": scores[-1] if scores else 0,
            "epsilon": agent.epsilon,
            "steps_done": agent.steps_done,
            "learn_steps": agent.learn_steps
        },
        "hyperparameters": {
            "gamma": agent.gamma,
            "learning_rate": agent.learning_rate,
            "batch_size": agent.batch_size,
            "memory_size": agent.memory_size,
            "epsilon_min": agent.epsilon_min,
            "epsilon_decay_steps": agent.epsilon_decay_steps
        },
        "scores": scores,
        "average_scores": average_scores,
        "epsilon_history": epsilon_history
    }

    with open(
        os.path.join(agent.model_folder, "results.json"),
        "w"
    ) as f:
        json.dump(results, f, indent=2)

    game.close()

    print("\nTraining finished!")
    print("State mode:", mode)
    print("Best score:", record)
    print("Everything saved in:", agent.model_folder)
    print("  - model.pth     (model weights)")
    print("  - training.png  (training graph)")
    print("  - results.json  (training data and info)")


if __name__ == "__main__":

    args = parse_args()

    train(
        device=args.device,
        episodes=args.episodes,
        state_mode=args.state,
        grid_size=args.grid
    )
