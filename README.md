# Artificial Dopamine — Firing-Rate 版本

把論文 **"Temporal-Difference Learning Using Distributed Error Signals"** (Guan et al., NeurIPS 2024) 的 *Artificial Dopamine (AD)* 深度 Q 學習網路，改造成更仿生的 **firing-rate model**。

AD 的核心特色（本專案完整保留）：
- **分散式 TD error**：每一層都有自己的局部 TD error δ[l]（像多巴胺一樣的局部 RPE），不是全網共用一個誤差。
- **不做跨層反向傳播 / 不做 BPTT**：靠 `stop_gradient` 切斷跨層與跨時間的梯度，各層只更新自己的權重。
- **forward-in-time 連接**：上層「前一刻」的活動往下餵給下層。

在這之上，本專案加入 **L1a firing-rate 沉降動態**：把原本瞬間的 `h = relu(W_in·x)`，換成有時間常數 τ 的 leaky-integrator，逐步沉降到 firing rate。

---

## Firing-rate cell 在做什麼

```
原版 (瞬間):   h = relu(W_in · x)

L1a (沉降):    drive = W_in · x                       # 突觸輸入電流 (pre-activation)
               r ← 0
               重複 K 次:  r ← r + (dt/τ)·(-r + relu(drive))   # leaky integrator 沉降
               h = r                                  # 沉降後的 firing rate (≥0)

讀出:          Q̂(s,a) = tanh(W_att · x)ᵀ · h          # 每個 action 一組 attention 與 h 點積
```

兩個關鍵設計（見 `v0/agent.py` 的 `attention_ad_cell`）：

1. **兩個不同的「軸」**
   - **軸 1（層 layer，`l=1..L`）**：網路深度，每層有自己的 δ[l]。
   - **軸 2（沉降微步 settling step，`k=1..K`）**：同一層、同一時刻內，firing rate 從 0 暖機爬升的過程。這是 firing-rate 版新增的內層迴圈。
2. **梯度只穿過最後一個沉降微步**：前 `K-1` 步用 `stop_gradient` 凍住，避免對 ODE 解算器做 BPTT；各層仍各自保有自己的梯度（軸 1 不受影響）。

向後相容：`n_settle=1, dt_over_tau=1.0` 時，`r = relu(W_in·x)`，與原版逐位元等價。

---

## 每一層的神經元 & 每層怎麼算 TD error

- **每層 = `hidden_size` 個 rate 神經元 `h_l` + 自己的一組 Q 讀出 `y_l`**。
  輸入 `x = concat([下層當下 h_{l-1}, 上層前一刻 h_{l+1}])`。
- **每層各自吐出一整套 Q(s,a)**；選動作時取各層平均 `argmax (1/L)Σ_l Q_l`，但學習時每層用自己那套 Q。
- **每層自己的 TD error**：
  ```
  Y_l = r + γ · max_{a'} Q̄_l(s', a')      # 用第 l 層自己的 target Q
  δ_l = Y_l − Q_l(s, a)                    # 第 l 層自己的「多巴胺」
  loss = Σ_l Huber(δ_l)                    # 相加後 minimize；因 stop_gradient，δ_l 只更新第 l 層
  ```

---

## 安裝

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用

### 1) 迷宮 (5×5 grid)
```bash
# 訓練 firing-rate (L1a) 版：n_settle=5, dt/τ=0.5，存到 checkpoints/SimpleGrid-L1a
PYTHONPATH=. python train_l1a_maze.py

# 對照組（n_settle=1，等價原版瞬間 ReLU）
PYTHONPATH=. python train_l1a_maze.py --n_settle 1 --env_name SimpleGrid-ctrl

# 錄一段玩迷宮的影片 → ad_l1a_demo.mp4
PYTHONPATH=. python play_l1a_demo.py
```

### 2) MinAtar（論文採用的迷你 Atari）
```bash
# 訓練（breakout / space_invaders / freeway / seaquest / asterix）
PYTHONPATH=. python minatar_main.py --game breakout --max_step 500000

# 載入權重評估
PYTHONPATH=. python minatar_main.py --game breakout --play

# 錄影 → ad_minatar_<game>.mp4
PYTHONPATH=. python play_minatar_demo.py --game breakout --episodes 4
```

---

## 已驗證結果（L1a）

| 測試 | 設定 | 結果 |
|------|------|------|
| 向後相容 | `n_settle=1`（無沉降）+ 原 checkpoint | 迷宮 5/5 過關 |
| **L1a 訓練** | `n_settle=5, dt/τ=0.5`（全新訓練） | 收斂 `avg_ep_r ≈ 0.96`（與原版同級） |
| 貪婪評估 | 載入 L1a checkpoint | **20/20 過關，平均路徑 4.2 步**（接近最短） |

> 訓練中段曾出現一次自我恢復的抖動，符合「沉降動態稍不穩」的預期；要更穩可調小 `dt/τ` 或設 `r_max`。

---

## 檔案結構

```
v0/
  agent.py          # AD agent：firing-rate cell、per-layer 分散式 TD error、target net
  environment.py    # 5×5 迷宮環境
  minatar_env.py    # MinAtar 包裝（介面與迷宮一致）
  History.py        # 狀態歷史堆疊
  replay_memory.py  # experience replay
  base.py / ops.py / utils.py
train_l1a_maze.py   # L1a 迷宮訓練（--n_settle / --dt_over_tau 可調）
play_l1a_demo.py    # L1a 迷宮錄影
minatar_main.py     # MinAtar 訓練 / 評估
play_minatar_demo.py# MinAtar 錄影
```

> `checkpoints/`、`logs/`、`.venv/`、論文 PDF 因體積/版權不納入版本控制，用上面的指令重新產生。

---

## 仿生化路線圖

- **L1a（已完成）**：rate 沉降動態，學習規則仍用梯度。驗證「加了時間動態還學得起來」。
- **L1b（規劃中）**：MinAtar 上拿掉 history stacking，改用 τ 跨步持續積分當記憶（需 sequence replay）。
- **L2**：把 δ[l] 換成顯式多巴胺神經元群 + 三因子 Hebbian + eligibility trace（完全局部、無 BP）。
- **L3**：Dale 定律 E/I 分群、分裂式正規化、WTA 動作選擇、突觸延遲。
