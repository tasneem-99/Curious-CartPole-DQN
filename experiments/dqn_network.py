import random

import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden_dims=(128, 128)):
        super().__init__()

        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def select_action(policy_net, state, epsilon, action_dim=2, device="cpu"):
    if random.random() < epsilon:
        return random.randrange(action_dim)

    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = policy_net(state_t)
        return int(q_values.argmax(dim=1).item())


def decay_epsilon(epsilon, eps_min=0.01, eps_decay=0.995):
    return max(eps_min, epsilon * eps_decay)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = DQN(state_dim=4, action_dim=2, hidden_dims=(128, 128)).to(device)
    print(net)

    dummy_state = [0.01, 0.02, -0.03, 0.04]

    out = net(torch.tensor(dummy_state, dtype=torch.float32, device=device).unsqueeze(0))
    print("Q-values:", out)

    batch = torch.randn(32, 4, device=device)
    print("Batch output shape:", net(batch).shape)

    print("Action (epsilon=1.0, random):", select_action(net, dummy_state, 1.0, 2, device))
    print("Action (epsilon=0.0, greedy):", select_action(net, dummy_state, 0.0, 2, device))
