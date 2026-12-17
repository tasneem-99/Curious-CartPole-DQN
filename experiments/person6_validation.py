"""Stage 3 - Task 3.3: greedy evaluation, without learning."""
import numpy as np
import torch
from pathlib import Path
from dqn_network import DQN


def validate_agent(env, q_network, episodes=10, render=False, *, seed=10001, return_rewards=False):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    device = next(q_network.parameters()).device
    was_training = q_network.training
    q_network.eval()
    total_rewards = []
    try:
        with torch.no_grad():
            for episode in range(episodes):
                state, _ = env.reset(seed=seed + episode)
                episode_reward = 0.0
                terminated = truncated = False
                while not (terminated or truncated):
                    # epsilon = 0: always select the largest Q-value.
                    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(q_network(state_tensor).argmax(dim=1).item())
                    state, reward, terminated, truncated, _ = env.step(action)
                    episode_reward += float(reward)
                    if render and episode == 0:
                        env.render()
                total_rewards.append(episode_reward)
    finally:
        q_network.train(was_training)
    return total_rewards if return_rewards else float(np.mean(total_rewards))


def main():
    import gymnasium as gym
    import csv
    folder = Path(__file__).resolve().parent
    model = DQN()
    model.load_state_dict(torch.load(folder / 'cartpole_dqn_policy.pth', map_location='cpu', weights_only=True))
    env = gym.make('CartPole-v1')
    try:
        rewards = validate_agent(env, model, episodes=10, return_rewards=True)
    finally:
        env.close()
    for i, reward in enumerate(rewards, 1):
        print(f'Episode {i}: Reward = {reward:.0f}')
    print(f'Average validation reward: {np.mean(rewards):.2f}')
    print(f'Best: {max(rewards):.0f} | Worst: {min(rewards):.0f} | Std: {np.std(rewards):.2f}')
    print(f'Full 500-step episodes: {sum(r >= 500 for r in rewards)}/{len(rewards)}')
    print(f'Mean meets course reference threshold (195): {np.mean(rewards) >= 195}')
    with (folder / 'validation_rewards.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward'])
        writer.writerows(enumerate(rewards, 1))


if __name__ == '__main__':
    main()
