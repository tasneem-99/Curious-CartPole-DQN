"""
Person 5 - DQN training, saving, and evaluation for CartPole-v1.

Run:
    python person5_train_dqn_test.py

This script trains the DQN, saves the trained policy weights, then evaluates
the trained policy over 10 episodes with exploration disabled.
"""

import random
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import matplotlib.pyplot as plt
from person6_validation import validate_agent


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        )
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden_dims=(128, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def select_action(policy_net, state, epsilon, action_dim=2, device="cpu"):
    if random.random() < epsilon:
        return random.randrange(action_dim)
    with torch.no_grad():
        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=device
        ).unsqueeze(0)
        return int(policy_net(state_t).argmax(dim=1).item())


def decay_epsilon(epsilon, eps_min=0.01, eps_decay=0.995):
    return max(eps_min, epsilon * eps_decay)


def train_batch(policy_net, target_net, replay_buffer, optimizer,
                batch_size=64, gamma=0.99, device="cpu"):
    if len(replay_buffer) < batch_size:
        return None

    policy_net.train()
    target_net.eval()
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device)

    current_q = policy_net(states_t).gather(1, actions_t).squeeze(1)
    with torch.no_grad():
        max_next_q = target_net(next_states_t).max(dim=1).values
        target_q = rewards_t + gamma * max_next_q * (1.0 - dones_t)

    loss = nn.SmoothL1Loss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_dqn(
    env_name="CartPole-v1",
    num_episodes=500,
    buffer_capacity=10_000,
    batch_size=64,
    gamma=0.99,
    learning_rate=1e-3,
    epsilon_start=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    warmup_steps=1_000,
    target_update_episodes=10,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy_net = DQN(state_dim, action_dim).to(device)
    target_net = DQN(state_dim, action_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(buffer_capacity)
    epsilon = epsilon_start
    training_rewards, losses = [], []
    validation_rewards = []
    total_steps = 0

    print(f"Device: {device}")
    print(f"Environment: {env_name}")
    print("Starting DQN training...")

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset(seed=seed if episode == 1 else None)
        episode_reward = 0.0
        episode_losses = []
        terminated = truncated = False

        while not (terminated or truncated):
            action = select_action(policy_net, state, epsilon, action_dim, device)
            next_state, reward, terminated, truncated, _ = env.step(action)

            # A time-limit truncation ends the episode, but is not a true terminal state.
            replay_buffer.push(state, action, reward, next_state, terminated)

            state = next_state
            episode_reward += float(reward)
            total_steps += 1

            if len(replay_buffer) >= max(batch_size, warmup_steps):
                loss_value = train_batch(
                    policy_net, target_net, replay_buffer, optimizer,
                    batch_size=batch_size, gamma=gamma, device=device
                )
                if loss_value is not None:
                    episode_losses.append(loss_value)
                    losses.append(loss_value)

        training_rewards.append(episode_reward)
        epsilon = decay_epsilon(epsilon, epsilon_min, epsilon_decay)

        if episode % target_update_episodes == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if episode % 50 == 0:
            val_env = gym.make(env_name)
            try:
                val_reward = validate_agent(val_env, policy_net, episodes=5, seed=20001)
            finally:
                val_env.close()
            validation_rewards.append((episode, val_reward))
            print(f"Validation reward: {val_reward:.2f}")

        mean_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")
        recent_mean = float(np.mean(training_rewards[-20:]))
        print(
            f"Episode {episode:4d}/{num_episodes} | "
            f"Reward: {episode_reward:6.1f} | "
            f"Mean(20): {recent_mean:6.1f} | "
            f"Epsilon: {epsilon:.3f} | "
            f"Mean Loss: {mean_loss:.5f} | "
            f"Buffer: {len(replay_buffer)}"
        )

    env.close()

    # Save the trained policy so it can be reused without training again.
    torch.save(policy_net.state_dict(), "cartpole_dqn_policy.pth")
    print("\nSaved trained model to cartpole_dqn_policy.pth")

    return {
        "policy_net": policy_net,
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "final_epsilon": epsilon,
        "total_steps": total_steps,
        "device": str(device),
    }


def evaluate_policy(policy_net, env_name="CartPole-v1", episodes=10, device="cpu"):
    """Evaluate without random exploration; no learning or weight updates."""
    env = gym.make(env_name)
    policy_net.eval()
    evaluation_rewards = []

    print("\nStarting evaluation (epsilon = 0; no exploration)...")
    for episode in range(1, episodes + 1):
        state, _ = env.reset(seed=10_000 + episode)
        terminated = truncated = False
        episode_reward = 0.0

        while not (terminated or truncated):
            with torch.no_grad():
                state_t = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)
                action = int(policy_net(state_t).argmax(dim=1).item())

            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)

        evaluation_rewards.append(episode_reward)
        print(f"Evaluation episode {episode:2d}/{episodes} | Reward: {episode_reward:.1f}")

    env.close()
    print(f"\nAverage evaluation reward ({episodes} episodes): "
          f"{np.mean(evaluation_rewards):.2f}")
    print(f"Best evaluation reward: {np.max(evaluation_rewards):.1f}")
    return evaluation_rewards


def plot_training_results(training_rewards, losses, window=20):
    episodes = np.arange(1, len(training_rewards) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, training_rewards, label="Training Reward")
    if len(training_rewards) >= window:
        moving_average = np.convolve(
            training_rewards, np.ones(window) / window, mode="valid"
        )
        plt.plot(
            np.arange(window, len(training_rewards) + 1),
            moving_average,
            label=f"Moving Average ({window} episodes)"
        )
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Rewards - CartPole-v1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_rewards.png", dpi=150)

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(1, len(losses) + 1), losses, label="Training Loss")
    plt.xlabel("Training Update")
    plt.ylabel("Loss")
    plt.title("DQN Training Loss - CartPole-v1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_losses.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    results = train_dqn()
    plot_training_results(results["training_rewards"], results["losses"])
    evaluate_policy(
        results["policy_net"],
        episodes=10,
        device=results["device"]
    )

    print("\nTraining and evaluation finished.")
    print(f"Training episodes: {len(results['training_rewards'])}")
    print(f"Final epsilon: {results['final_epsilon']:.4f}")
    print(f"Total environment steps: {results['total_steps']}")
    print(f"Recorded loss values: {len(results['losses'])}")
    print(f"Average training reward over last 20 episodes: "
          f"{np.mean(results['training_rewards'][-20:]):.2f}")
