# Q-Learning in a Non-Deterministic Grid World

This repository contains a complete implementation of a Q-learning agent designed to navigate a stochastic grid world environment. The project is structured to solve a reinforcement learning assignment, covering environment definition, training, and policy evaluation.

## Project Overview

The agent learns to navigate a 4x4 grid containing:
- **S (Start):** Starting position (0, 0).
- **G (Goal):** Target state with a +10 reward (3, 3).
- **T (Traps):** Penalty states with a -10 reward [(0, 3), (2, 2)].
- **X (Obstacle):** Non-traversable cell (1, 1).

The environment is non-deterministic, meaning there is a chance the agent's movement won't go as intended (80% success, 10% turn left, 10% turn right).

## Key Features

- **Custom Environment:** A robust `GridWorld` class handling transitions and rewards.
- **Q-Learning Implementation:** Core algorithm supporting epsilon-greedy exploration.
- **Training Schedules:** 
  - **Fixed Parameters:** Constant alpha and epsilon.
  - **Batch-Based Schedule:** Dynamic parameters that adjust over training episodes for better convergence.
- **Visualization:** Tools for plotting training rewards and displaying the learned policy.
- **Policy Extraction:** Automatic extraction of the optimal policy from the trained Q-table.

## Contents

- `QLearning_Assignment.ipynb`: The main Jupyter Notebook containing the full implementation, training runs, and analysis.
- `Assignment.pdf`: The original assignment description.

## How to Run

1. Ensure you have Python installed with the necessary dependencies:
   ```bash
   pip install numpy matplotlib
   ```
2. Open the Jupyter Notebook:
   ```bash
   jupyter notebook QLearning_Assignment.ipynb
   ```
3. Run all cells to see the training process and final results.

## Results

The agent successfully learns an optimal path to the goal while avoiding traps, even in the presence of stochastic transitions. The batch-based training schedule shows significantly improved stability and performance compared to fixed parameters.
