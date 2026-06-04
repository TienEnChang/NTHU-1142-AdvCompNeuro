import torch
import torch.nn as nn

# =========================
# AD Layer（支援 temporal + forward connection）
# =========================
class ADLayer(nn.Module):
    def __init__(self, input_dim, hidden_size, num_actions, use_forward=False, alpha=0.7):
        super().__init__()

        self.hidden_size = hidden_size
        self.alpha = alpha
        self.use_forward = use_forward

        # input_dim:
        # x + last_h + (optional forward_h)
        extra = hidden_size if use_forward else 0
        self.fc_h = nn.Linear(input_dim + hidden_size + extra, hidden_size)

        self.fc_q = nn.Linear(hidden_size, num_actions)

    def forward(self, x, last_h=None, forward_h=None):
        batch_size = x.shape[0]

        if last_h is None:
            last_h = torch.zeros(batch_size, self.hidden_size, device=x.device)

        inputs = [x, last_h]

        # 🔥 forward connection（上層回傳）
        if self.use_forward:
            if forward_h is None:
                forward_h = torch.zeros(batch_size, self.hidden_size, device=x.device)
            inputs.append(forward_h)

        h_in = torch.cat(inputs, dim=-1)

        h_new = torch.tanh(self.fc_h(h_in))
        h = self.alpha * h_new + (1 - self.alpha) * last_h

        q = self.fc_q(h)

        return h, q


# =========================
# 兩層 network（正確版）
# =========================
class SimpleADDQN(nn.Module):
    def __init__(self, obs_dim, num_actions):
        super().__init__()

        hidden_size = 64

        # layer1：有 forward connection（吃 h2(t-1)）
        self.layer1 = ADLayer(
            input_dim=obs_dim,
            hidden_size=hidden_size,
            num_actions=num_actions,
            use_forward=True
        )

        # layer2：沒有 forward connection
        self.layer2 = ADLayer(
            input_dim=hidden_size,
            hidden_size=hidden_size,
            num_actions=num_actions,
            use_forward=False
        )

    def forward(self, obs, last_h1=None, last_h2=None):

        # Layer1（吃 obs + h1(t-1) + h2(t-1)）
        h1, q1 = self.layer1(obs, last_h1, forward_h=last_h2)

        # Layer2（吃 h1 + h2(t-1)）
        h2, q2 = self.layer2(h1, last_h2)

        return h1, h2, q1, q2


# =========================
# 測試
# =========================
if __name__ == "__main__":
    model = SimpleADDQN(obs_dim=10, num_actions=3)

    obs = torch.randn(2, 10)

    h1, h2 = None, None

    for t in range(5):
        h1, h2, q1, q2 = model(obs, h1, h2)

        print(f"t={t}")
        print(f"  h1 mean = {h1.mean().item():.4f}")
        print(f"  h2 mean = {h2.mean().item():.4f}")