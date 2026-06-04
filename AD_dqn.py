import torch
import torch.nn as nn
import torch.nn.functional as F

class ADLayer(nn.Module):
    def __init__(self, input_dim, hidden_size, num_actions, alpha=0.7):
        super().__init__()

        self.hidden_size = hidden_size
        self.alpha = alpha   # memory mixing（很重要）

        # 現在 input 會包含：x + last_h
        self.fc_h = nn.Linear(input_dim + hidden_size, hidden_size)

        self.fc_q = nn.Linear(hidden_size, num_actions)

    def forward(self, x, last_h=None):
        batch_size = x.shape[0]

        # ===== 如果沒有過去記憶 → 初始化 =====
        if last_h is None:
            last_h = torch.zeros(batch_size, self.hidden_size, device=x.device)

        # ===== 把「現在 + 過去」拼在一起 =====
        h_in = torch.cat([x, last_h], dim=-1)

        # ===== 新的 hidden =====
        h_new = torch.tanh(self.fc_h(h_in))

        # ===== 🔥 temporal memory（核心） =====
        h = self.alpha * h_new + (1 - self.alpha) * last_h

        # ===== Q output =====
        q = self.fc_q(h)

        return h, q

# =========================
# 兩層 AD network
# =========================
class SimpleADDQN(nn.Module):
    def __init__(self, obs_dim, num_actions):
        super().__init__()

        hidden_size = 64

        # layer 1
        self.layer1 = ADLayer(
            input_dim=obs_dim + hidden_size,   # current obs + last h1
            hidden_size=hidden_size,
            num_actions=num_actions
        )

        # layer 2
        self.layer2 = ADLayer(
            input_dim=hidden_size + hidden_size,  # h1 + last h2
            hidden_size=hidden_size,
            num_actions=num_actions
        )

    def forward(self, obs, last_h1=None, last_h2=None):
        batch_size = obs.shape[0]

        # 如果沒有過去 activation → 用 0 初始化
        if last_h1 is None:
            last_h1 = torch.zeros(batch_size, 64)
        if last_h2 is None:
            last_h2 = torch.zeros(batch_size, 64)

        # ===== Layer 1 =====
        l1_input = torch.cat([obs, last_h1], dim=-1)
        h1, q1 = self.layer1(l1_input)

        # ===== Layer 2 =====
        l2_input = torch.cat([h1, last_h2], dim=-1)
        h2, q2 = self.layer2(l2_input)

        return {
            "h1": h1,
            "h2": h2,
            "q1": q1,
            "q2": q2
        }


# =========================
# 測試
# =========================
if __name__ == "__main__":
    layer = ADLayer(input_dim=10, hidden_size=64, num_actions=3)

    obs = torch.randn(2, 10)

    h = None

    for t in range(5):
        h, q = layer(obs, h)
        print(f"t={t}, h mean={h.mean().item():.4f}")