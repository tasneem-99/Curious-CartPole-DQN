"""Consolidated team DQN code for the Stage 5 (500-episode) experiments.

ReplayBuffer, DQN, epsilon-greedy, epsilon decay and the Bellman update are taken
from the team's Person 2-5 code (experiments/team_p5.py); the only change is
gradient clipping in train_batch (project sheet: max norm 1.0).
validate_agent is Person 6's greedy evaluation (experiments/person6_validation.py).
"""
import random
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym


def validate_agent(env, q_network, episodes=10, *, seed=10001, return_rewards=False):
    """Greedy evaluation (epsilon = 0, no learning)."""
    was_training = q_network.training
    q_network.eval()
    rewards = []
    try:
        with torch.no_grad():
            for ep in range(episodes):
                state, _ = env.reset(seed=seed + ep)
                total, done = 0.0, False
                while not done:
                    q = q_network(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
                    state, r, term, trunc, _ = env.step(int(q.argmax(dim=1).item()))
                    total += float(r)
                    done = term or trunc
                rewards.append(total)
    finally:
        q_network.train(was_training)
    return rewards if return_rewards else float(np.mean(rewards))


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
                batch_size=64, gamma=0.99, device="cpu", max_norm=1.0):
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
    if max_norm:  # gradient clipping (project sheet: norm 1.0)
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm)
    optimizer.step()
    return float(loss.item())

