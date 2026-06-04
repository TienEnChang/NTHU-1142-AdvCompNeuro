import torch
import torch.nn as nn
import torch.optim as optim
import random

# =========================
# AD Layer（含 temporal memory）
# =========================
class ADLayer(nn.Module):
    def __init__(self, input_dim, hidden_size, num_actions, alpha=0.7):
        super().__init__()

        self.hidden_size = hidden_size
        self.alpha = alpha

        self.fc_h = nn.Linear(input_dim + hidden_size, hidden_size)
        self.fc_q = nn.Linear(hidden_size, num_actions)

    def forward(self, x, last_h=None):
        batch_size = x.shape[0]

        if last_h is None:
            last_h = torch.zeros(batch_size, self.hidden_size)

        h_in = torch.cat([x, last_h], dim=-1)

        h_new = torch.tanh(self.fc_h(h_in))
        h = self.alpha * h_new + (1 - self.alpha) * last_h

        q = self.fc_q(h)

        return h, q


# =========================
# 簡單 Q Network（2-layer）
# =========================
class QNet(nn.Module):
    def __init__(self, obs_dim, num_actions):
        super().__init__()

        hidden = 64

        self.layer1 = ADLayer(obs_dim, hidden, num_actions)
        self.layer2 = ADLayer(hidden, hidden, num_actions)

    def forward(self, obs, h1=None, h2=None):
        h1, q1 = self.layer1(obs, h1)
        h2, q2 = self.layer2(h1, h2)

        return h1, h2, q2   # 用最後一層當 Q


# =========================
# 簡單 MDP（自己造）
# =========================
def step(state, action):
    """
    state: scalar
    action: 0 or 1
    """

    # transition
    if action == 0:
        next_state = state + 0.1
    else:
        next_state = state - 0.1

    # reward（越接近 0 越好）
    reward = -abs(next_state)

    return next_state, reward


# =========================
# TD learning
# =========================
def train():
    obs_dim = 1
    num_actions = 2

    model = QNet(obs_dim, num_actions)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    gamma = 0.99

    for episode in range(50):

        state = random.uniform(-1, 1)

        h1, h2 = None, None

        for t in range(20):

            obs = torch.tensor([[state]], dtype=torch.float32)

            # ===== forward =====
            h1, h2, q_values = model(obs, h1, h2)

            # ===== ε-greedy =====
            if random.random() < 0.2:
                action = random.randint(0, 1)
            else:
                action = torch.argmax(q_values).item()

            # ===== environment =====
            next_state, reward = step(state, action)

            next_obs = torch.tensor([[next_state]], dtype=torch.float32)

            # ===== next Q =====
            with torch.no_grad():
                _, _, next_q = model(next_obs, h1, h2)
                max_next_q = torch.max(next_q)

            # ===== TD target =====
            target = reward + gamma * max_next_q

            # ===== current Q(s,a) =====
            q_sa = q_values[0, action]

            # ===== loss =====
            loss = (q_sa - target) ** 2

            # ===== update =====
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            h1 = h1.detach()
            h2 = h2.detach()
            # ===== update state =====
            state = next_state

        print(f"Episode {episode}, last loss={loss.item():.4f}")


if __name__ == "__main__":
    train()