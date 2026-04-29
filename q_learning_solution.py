import random
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np


GRID_HEIGHT = 4
GRID_WIDTH = 4

START = (0, 0)
GOAL = (3, 3)
TRAPS = [(0, 3), (2, 2)]
OBSTACLE = (1, 1)

UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3
EXIT = 4

ACTIONS = [UP, DOWN, LEFT, RIGHT]
ACTION_NAMES = {
    UP: "Up",
    DOWN: "Down",
    LEFT: "Left",
    RIGHT: "Right",
    EXIT: "Exit",
}
POLICY_SYMBOLS = {
    UP: "  U  ",
    DOWN: "  D  ",
    LEFT: "  L  ",
    RIGHT: "  R  ",
}

GAMMA = 0.9
EPISODES = 1500
LAST_WINDOW = 100
TRAINING_SEED = 35
TEST_SEED = 1


class GridWorld:
    def __init__(self):
        self.height = GRID_HEIGHT
        self.width = GRID_WIDTH
        self.start = START
        self.goal = GOAL
        self.traps = set(TRAPS)
        self.obstacle = OBSTACLE

    def is_terminal(self, state: tuple[int, int]) -> bool:
        return state == self.goal or state in self.traps

    def get_allowed_actions(self, state: tuple[int, int]) -> list[int]:
        return [EXIT] if self.is_terminal(state) else ACTIONS

    def get_actual_move(self, action: int, rng: random.Random) -> int:
        draw = rng.random()
        if draw < 0.8:
            return action
        if draw < 0.9:
            return self.turn_left(action)
        return self.turn_right(action)

    @staticmethod
    def turn_left(action: int) -> int:
        if action == UP:
            return LEFT
        if action == LEFT:
            return DOWN
        if action == DOWN:
            return RIGHT
        return UP

    @staticmethod
    def turn_right(action: int) -> int:
        if action == UP:
            return RIGHT
        if action == RIGHT:
            return DOWN
        if action == DOWN:
            return LEFT
        return UP

    def apply_move(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        row, col = state
        if action == UP:
            row -= 1
        elif action == DOWN:
            row += 1
        elif action == LEFT:
            col -= 1
        elif action == RIGHT:
            col += 1

        next_state = (row, col)
        out_of_bounds = row < 0 or row >= self.height or col < 0 or col >= self.width
        if out_of_bounds or next_state == self.obstacle:
            return state
        return next_state

    def transition(
        self,
        state: tuple[int, int],
        action: int,
        rng: random.Random,
    ) -> tuple[tuple[int, int], int, bool, int]:
        if self.is_terminal(state):
            if action != EXIT:
                raise ValueError("Only Exit is allowed in terminal states.")
            reward = 10 if state == self.goal else -10
            return state, reward, True, EXIT

        if action == EXIT:
            raise ValueError("Exit is only allowed in terminal states.")

        actual_action = self.get_actual_move(action, rng)
        next_state = self.apply_move(state, actual_action)
        return next_state, -1, False, actual_action

    def build_q_table(self) -> dict[tuple[int, int], dict[int, float]]:
        q_table = {}
        for row in range(self.height):
            for col in range(self.width):
                state = (row, col)
                if state == self.obstacle:
                    continue
                q_table[state] = {
                    action: 0.0 for action in self.get_allowed_actions(state)
                }
        return q_table


def epsilon_greedy_action(
    state: tuple[int, int],
    q_table: dict[tuple[int, int], dict[int, float]],
    epsilon: float,
    env: GridWorld,
    rng: random.Random,
) -> int:
    allowed_actions = env.get_allowed_actions(state)
    if rng.random() < epsilon:
        return rng.choice(allowed_actions)

    max_q = max(q_table[state][action] for action in allowed_actions)
    best_actions = [
        action for action in allowed_actions if q_table[state][action] == max_q
    ]
    return rng.choice(best_actions)


def q_learning(
    env: GridWorld,
    episodes: int,
    gamma: float,
    schedule: Callable[[int], tuple[float, float]],
    seed: int,
) -> tuple[dict[tuple[int, int], dict[int, float]], list[int]]:
    rng = random.Random(seed)
    q_table = env.build_q_table()
    rewards_per_episode = []

    for episode in range(1, episodes + 1):
        state = env.start
        done = False
        total_reward = 0
        alpha, epsilon = schedule(episode)

        while not done:
            action = epsilon_greedy_action(state, q_table, epsilon, env, rng)
            next_state, reward, done, _ = env.transition(state, action, rng)

            if done:
                max_next_q = 0.0
            else:
                max_next_q = max(
                    q_table[next_state][next_action]
                    for next_action in env.get_allowed_actions(next_state)
                )

            current_q = q_table[state][action]
            q_table[state][action] = current_q + alpha * (
                reward + gamma * max_next_q - current_q
            )

            total_reward += reward
            state = next_state

        rewards_per_episode.append(total_reward)

    return q_table, rewards_per_episode


def fixed_schedule(_episode: int) -> tuple[float, float]:
    return 0.1, 0.5


def batch_schedule(episode: int) -> tuple[float, float]:
    if episode <= 500:
        return 0.5, 0.7
    if episode <= 1000:
        return 0.2, 0.2
    return 0.05, 0.01


def average_last_rewards(rewards: list[int], window: int = LAST_WINDOW) -> float:
    return float(np.mean(rewards[-window:]))


def format_q_values(
    q_table: dict[tuple[int, int], dict[int, float]],
    env: GridWorld,
) -> str:
    lines = ["A. Final Q-Values"]
    for row in range(env.height):
        for col in range(env.width):
            state = (row, col)
            if state == env.obstacle:
                continue

            if state == env.goal:
                lines.append(f"State {state}: Exit=+10 (Goal)")
                continue

            if state in env.traps:
                lines.append(f"State {state}: Exit=-10 (Trap)")
                continue

            lines.append(
                f"State {state}: "
                f"Up={q_table[state][UP]:.2f}, "
                f"Down={q_table[state][DOWN]:.2f}, "
                f"Left={q_table[state][LEFT]:.2f}, "
                f"Right={q_table[state][RIGHT]:.2f}"
            )
    return "\n".join(lines)


def extract_policy(
    q_table: dict[tuple[int, int], dict[int, float]],
    env: GridWorld,
) -> dict[tuple[int, int], int | str]:
    policy = {}
    for row in range(env.height):
        for col in range(env.width):
            state = (row, col)
            if state == env.obstacle:
                policy[state] = "X"
            elif state == env.goal:
                policy[state] = "G"
            elif state in env.traps:
                policy[state] = "T"
            else:
                policy[state] = max(
                    env.get_allowed_actions(state),
                    key=lambda action: q_table[state][action],
                )
    return policy


def format_policy(
    q_table: dict[tuple[int, int], dict[int, float]],
    env: GridWorld,
) -> str:
    policy = extract_policy(q_table, env)
    lines = ["B. Learned Policy", "+-----+-----+-----+-----+"]

    for row in range(env.height):
        top_cells = []
        bottom_cells = []
        for col in range(env.width):
            state = (row, col)
            marker = policy[state]
            if marker == "X":
                top_cells.append("  X  ")
                bottom_cells.append("     ")
            elif marker == "G":
                top_cells.append(" Exit")
                bottom_cells.append(" (G) ")
            elif marker == "T":
                top_cells.append(" Exit")
                bottom_cells.append(" (T) ")
            else:
                top_cells.append(POLICY_SYMBOLS[marker])
                bottom_cells.append("     ")

        lines.append("|" + "|".join(top_cells) + "|")
        lines.append("|" + "|".join(bottom_cells) + "|")
        lines.append("+-----+-----+-----+-----+")

    return "\n".join(lines)


def run_test_episode(
    q_table: dict[tuple[int, int], dict[int, float]],
    env: GridWorld,
    seed: int,
    max_steps: int = 50,
) -> tuple[str, int]:
    rng = random.Random(seed)
    state = env.start
    done = False
    total_reward = 0
    steps = 0
    lines = ["C. Test Episode", "Test Episode:", f"Start at {state}", ""]

    while not done and steps < max_steps:
        action = epsilon_greedy_action(state, q_table, 0.0, env, rng)
        next_state, reward, done, actual_action = env.transition(state, action, rng)

        if action == EXIT:
            lines.append(f"Chosen action at {state}: Exit -> Reward = {reward:+d}")
        else:
            lines.append(
                f"Chosen action: {ACTION_NAMES[action]} -> "
                f"Actual move: {ACTION_NAMES[actual_action]} -> "
                f"Next state: {next_state}, Reward = {reward}"
            )

        total_reward += reward
        state = next_state
        steps += 1

    lines.append("")
    if done:
        lines.append("Episode finished successfully.")
    else:
        lines.append("Episode stopped because the step limit was reached.")
    lines.append(f"Total reward = {total_reward}")
    return "\n".join(lines), total_reward


def training_summary(
    fixed_rewards: list[int],
    batch_rewards: list[int],
    episodes: int = EPISODES,
    gamma: float = GAMMA,
) -> str:
    fixed_avg = average_last_rewards(fixed_rewards)
    batch_avg = average_last_rewards(batch_rewards)

    lines = [
        "D. Training Summary",
        "Training Summary:",
        f"Episodes = {episodes}",
        f"Gamma = {gamma}",
        "",
        "Run 1: Fixed Parameters",
        "Alpha = 0.1",
        "Epsilon = 0.5",
        f"Average reward over last 100 episodes = {fixed_avg:.2f}",
        "",
        "Run 2: Batch-Based Parameters",
        "Episodes 1-500: alpha=0.5, epsilon=0.7",
        "Episodes 501-1000: alpha=0.2, epsilon=0.2",
        "Episodes 1001-1500: alpha=0.05, epsilon=0.01",
        f"Average reward over last 100 episodes = {batch_avg:.2f}",
    ]
    return "\n".join(lines)


def moving_average(values: list[int], window: int = 50) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if len(values_array) < window:
        return values_array.copy()

    kernel = np.ones(window) / window
    return np.convolve(values_array, kernel, mode="valid")


def plot_rewards(
    fixed_rewards: list[int],
    batch_rewards: list[int],
    moving_window: int = 50,
):
    fixed_ma = moving_average(fixed_rewards, moving_window)
    batch_ma = moving_average(batch_rewards, moving_window)

    plt.figure(figsize=(12, 5))
    plt.plot(fixed_rewards, alpha=0.25, label="Fixed Rewards")
    plt.plot(batch_rewards, alpha=0.25, label="Batch Rewards")
    plt.plot(
        range(moving_window - 1, moving_window - 1 + len(fixed_ma)),
        fixed_ma,
        linewidth=2,
        label=f"Fixed {moving_window}-Episode Average",
    )
    plt.plot(
        range(moving_window - 1, moving_window - 1 + len(batch_ma)),
        batch_ma,
        linewidth=2,
        label=f"Batch {moving_window}-Episode Average",
    )
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training Reward per Episode")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()


def train_both_runs(training_seed: int = TRAINING_SEED) -> dict[str, object]:
    env = GridWorld()
    fixed_q_table, fixed_rewards = q_learning(
        env=env,
        episodes=EPISODES,
        gamma=GAMMA,
        schedule=fixed_schedule,
        seed=training_seed,
    )
    batch_q_table, batch_rewards = q_learning(
        env=env,
        episodes=EPISODES,
        gamma=GAMMA,
        schedule=batch_schedule,
        seed=training_seed,
    )
    return {
        "env": env,
        "fixed_q_table": fixed_q_table,
        "fixed_rewards": fixed_rewards,
        "batch_q_table": batch_q_table,
        "batch_rewards": batch_rewards,
    }


def main():
    results = train_both_runs()
    env = results["env"]
    batch_q_table = results["batch_q_table"]
    fixed_rewards = results["fixed_rewards"]
    batch_rewards = results["batch_rewards"]

    print(format_q_values(batch_q_table, env))
    print()
    print(format_policy(batch_q_table, env))
    print()
    test_output, _ = run_test_episode(batch_q_table, env, seed=TEST_SEED)
    print(test_output)
    print()
    print(training_summary(fixed_rewards, batch_rewards))

    plot_rewards(fixed_rewards, batch_rewards)
    plt.savefig("training_rewards.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
