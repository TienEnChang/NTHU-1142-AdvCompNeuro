# Artificial Dopamine — Firing-Rate Models (L1b + LIF-AD + AD baseline)

A **biologically-motivated firing-rate** reimplementation of the *Artificial
Dopamine* (AD) distributed-TD deep Q-learning algorithm from
**Guan et al., "Temporal-Difference Learning Using Distributed Error Signals",
NeurIPS 2024** (PDF in repo root).

This project takes AD's defining idea — **distributed, per-layer TD errors with
no cross-layer backpropagation** — and replaces the paper's instantaneous ReLU
units with **leaky-integrator rate neurons whose membrane potential persists
across timesteps** (the "L1b" firing-rate model). The dynamics itself becomes
the network's memory.

> This document is intended to be self-contained so a human **or another AI** can
> understand the whole project from it alone.

---

## 1. What is from the paper vs. what is our extension

The paper's *only* biological claim is the **distributed/local error signal**
(dopamine analogy) and the absence of cross-layer backprop / BPTT. Everything
about firing-rate dynamics is **our addition**.

| Aspect | In the paper? |
|---|---|
| Per-layer local TD error (distributed "dopamine"), no cross-layer backprop, no BPTT | ✅ **this is the paper** |
| Attention-style per-action Q readout; forward-in-time top→down connections | ✅ paper |
| Weight updates by gradient descent (per layer), Adam/MSE | ✅ paper |
| **Instantaneous ReLU AD baseline with top-down connections** | ✅ paper-style baseline |
| **Firing-rate leaky-integrator neurons with time constant τ (L1b)** | ❌ our extension |
| **LIF spiking-rate neurons with K-step voltage integration (LIF-AD)** | ❌ our extension |
| Three-factor Hebbian plasticity / eligibility traces / explicit DA neurons | ❌ not in paper (paper lists Hebbian only as *future work*) |
| Dale's law (E/I), divisive normalization, winner-take-all, synaptic delays | ❌ not in paper |

Verified by full-text keyword search of the paper: it contains **0** mentions of
"three-factor", "eligibility", "Dale", "divisive", "winner-take-all", "spiking",
"membrane", or "time constant". "Hebbian" appears only in related/future work.

---

## 2. The L1b firing-rate neuron

Each hidden unit is a **leaky integrator** (Wilson–Cowan style rate model). Per
environment step `t`:

```
drive_t = W_in · x_t                                    # synaptic input current
f_t     = relu(drive_t)                                 # threshold-linear f-I curve (rate ≥ 0), optional cap r_max
r_t     = r_{t-1} + (dt/τ) · (-r_{t-1} + f_t)           # leaky integrator; r PERSISTS across t
h_t     = norm(r_t)                                     # (optional) rate used for readout
```

Two key properties:

1. **Persistent membrane state = memory.** `r` is carried forward through the
   sequence rollout instead of being reset each step. A short observation window
   plus this persistence gives the network temporal memory.
2. **No BPTT.** Between timesteps `r` is wrapped in `stop_gradient`, so gradients
   never flow backward through time — consistent with AD's "distributed local
   error, no backprop" discipline. Gradient flows only through the current step's
   weights.

The single dynamics knob is **`dt_over_tau` = dt/τ** (default **0.5**):
- 0.5 → τ ≈ 2 steps, the membrane keeps 50% of its state per step (memory ≈ last
  2–3 steps).
- Smaller → longer memory; larger → shorter. Tune with `--dt_over_tau`.

Backward note: this is the **L1b** stage. An earlier **L1a** stage (settle from
rest each step) existed but has been removed. The `ctrl` instantaneous-ReLU
baseline is still available with `--instant_relu`, the paper-style AD baseline
is available with `--model_type ad_baseline`, and LIF-AD is available with
`--model_type lif_ad`.

---

## 3. The LIF-AD spiking-rate model

`--model_type lif_ad` adds a second model family. Each hidden unit integrates a
constant input current for `K` internal LIF steps, counts threshold crossings,
and exposes the spike count as a rate:

```
I_t[l] = W_in[l] · u_t[l] + b_in[l]
V_0[l] = 0
V_k[l] = V_{k-1}[l] + (dk/tau) · (-V_{k-1}[l] + R · I_t[l])  if V_{k-1}[l] < V_th
       = V_reset                                             otherwise
h_t[l] = (1 / K) · Σ_k 1{V_k[l] >= V_th}
```

The layer input follows the requested top-down AD form:

```
u_t[l] = concat(h_t[l-1], h_{t-1}[l+1])
h_t[0] = x_t
h_{t-1}[L+1] = 0
```

The per-layer readout is:

```
Q_t[l](a) = tanh(W_att[l,a] · u_t[l] + b_att[l,a])^T h_t[l]
Q_AD(x_t, a) = (1 / L) · Σ_l Q_t[l](a)
```

Defaults are `net_arch=[128, 96, 96]`, `K=30`, `R=3`,
`dk_over_tau=0.5`, `V_th=1`, and `V_reset=0`. The forward pass uses hard spike
indicators; training uses a straight-through sigmoid surrogate at the threshold
so `W_in` receives gradients.

---

## 4. The AD baseline model

`--model_type ad_baseline` adds the instantaneous ReLU baseline with the same
top-down AD layer input and per-action readout as LIF-AD:

```
u_t[l] = concat(h_t[l-1], h_{t-1}[l+1])
h_t[0] = x_t
h_{t-1}[L+1] = 0
h_t[l] = ReLU(W_in[l] · u_t[l] + b_in[l])
Q_t[l](a) = tanh(W_att[l,a] · u_t[l] + b_att[l,a])^T h_t[l]
Q_AD(x_t, a) = (1 / L) · Σ_l Q_t[l](a)
```

Like LIF-AD, it defaults to `net_arch=[128, 96, 96]` and uses only the current
lower-layer activity plus previous-step upper-layer activity as `u_t[l]`.

---

## 5. The Artificial Dopamine core (kept from the paper)

- The network is a stack of **L AD cells** (layers). Each cell outputs both a
  hidden rate `h[l]` and its **own full vector of Q-values** `Q[l](s, ·)`.
- **Per-layer local TD error** (the "distributed dopamine"):
  ```
  Y_l = r + γ · max_a' Q̄_l(s', a')        # Q̄_l = layer l of a frozen target network
  δ_l = Y_l − Q_l(s, a)                    # layer l's own error
  loss = Σ_l  HuberOrMSE(δ_l)              # summed, then minimized
  ```
- **`stop_gradient` everywhere between layers and across time**, so the summed
  loss decomposes into independent per-layer updates — no cross-layer backprop,
  no BPTT. `var_list` for the optimizer is the prediction network only; the
  target network is a periodic copy.
- **Action selection** uses the **mean** Q over layers: `argmax_a (1/L) Σ_l Q_l(s,a)`.

### AD cell internals
A cell receives `x = concat([...])` of (all `stop_gradient`-ed):
- `h_lower` — the **current-step** output of the layer below (obs for layer 0),
- optional `obs` skip connection (`input_skip_connections`),
- optional `h_prev[i]` self-recurrence (`recurrent_connections`),
- optional `h_prev[i+1]` — the **previous-step** output of the layer above
  (`forward_connections`, the paper's forward-in-time top→down path).

Then it computes the rate `h` (Section 2) and a Q readout:
- **`legacy` cell** (maze, MinAtar): one `tanh` weight matrix per action applied
  to `h` (matches the paper's Figure 3 description).
- **`attention` cell** (CartPole): multi-head `z1`/`z2` projections form
  attention weights `w = z2ᵀz1`, normalized, `tanh`, then `w · h`.

---

## 6. Project structure

```
.
├── train_eval.py        # MAIN entry: build config → env → Agent → train / greedy-eval
├── record.py            # render a trained agent to an mp4 (reuses train_eval's config)
├── v1/                  # the package
│   ├── agent.py         #   Agent + the firing-rate AD cells + per-layer TD graph (the hub)
│   ├── base.py          #   BaseModel: checkpoint save/load, checkpoint/log dir naming
│   ├── envs.py          #   SimpleGrid (maze), MinAtar, CartPole — one shared interface
│   ├── history.py       #   History: stacks recent frames into the input window
│   ├── ops.py           #   linear(), clipped_error() (Huber)
│   └── replay_memory.py #   SequenceReplayMemory: samples contiguous time windows
├── tests/               # environment and model graph unit tests
├── requirements.txt     # CPU install (TensorFlow 2.15.1, numpy 1.26, MinAtar, ...)
├── requirements-gpu.txt # GPU install (CUDA TensorFlow; see Section 6)
├── checkpoints/         # saved models (git-ignored)
├── logs/                # TensorBoard event files (git-ignored)
├── videos/              # recorded rollouts
└── Temporal-...pdf      # the source paper (git-ignored)
```

### Module dependency graph (who imports whom)

```
        train_eval.py ───────────────┐        record.py
            │  imports                │  imports │  imports build_config/make_env/seed_everything
            ▼                         ▼          ▼  (single source of truth for config)
       v1/envs.py                v1/agent.py ◀───┘ (+ v1/history.py)
                                     │ imports
              ┌──────────────┬───────┴───────┬──────────────────┐
              ▼              ▼               ▼                   ▼
         v1/base.py   v1/history.py     v1/ops.py     v1/replay_memory.py
        (leaves: no internal imports; only numpy / tensorflow)

   tests/test_envs.py ── imports ──▶ v1/envs.py
```

- `v1/agent.py` is the **hub**: it composes the four leaf modules into the network
  and training loop.
- `record.py` imports from `train_eval.py` on purpose, so recording uses the
  *exact* same config/env construction as training.
- The three environments in `v1/envs.py` share one interface
  (`new_random_game()`, `act()`, `state`, `action_size`, `obs_dim`), which is why
  one `Agent` runs all three tasks.

---

## 5. Environment setup (CPU)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> ⚠️ **Common pitfall:** running with the system / Anaconda `python` (e.g. TF 2.21
> + numpy 2.x) **segfaults on `import tensorflow`**. Always use an environment
> with the pinned stack (the project `.venv`, TF 2.15.1 + numpy 1.26.4). Check
> with `which python` before running.

All commands below assume `PYTHONPATH=.` from the repo root and an activated env.

---

## 6. Training on GPU (recommended for the paper-size MinAtar run)

The paper's MinAtar config is large; CPU is slow (see Section 9). Use a CUDA GPU.

```bash
# 1. install a CUDA-enabled TensorFlow (see requirements-gpu.txt)
pip install -r requirements-gpu.txt

# 2. confirm the GPU is visible (MUST print a GPU device, else it falls back to CPU)
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# 3. train one seed, full paper settings
PYTHONPATH=. python -m train_eval --task minatar --game breakout
```

Notes:
- **GPU is used by default.** The code no longer force-disables CUDA. To force
  CPU instead (e.g. on macOS, or to dodge driver issues), set `AD_FORCE_CPU=1`.
- **RTX 50-series (Blackwell, compute capability sm_120)** needs a recent
  TensorFlow built against **CUDA 12.8 / cuDNN 9**. `tensorflow==2.15.1` will NOT
  use a 50-series GPU. Install a Blackwell-capable build (e.g.
  `pip install "tensorflow[and-cuda]"` at a recent version) and verify with step 2.
- **Replay RAM:** the paper buffer (`5e6` float32 obs) needs ≈ **8 GB system RAM**
  (not VRAM). On a low-RAM machine pass `--memory_size 1000000` (≈ 1.6 GB).
- **Resumable:** training saves the global step; rerunning the *same* command
  resumes from the latest checkpoint automatically.
- Benchmark before committing hours: `--max_step 50000`, read the tqdm it/s, then
  extrapolate to 5e6.

---

## 7. Train / Evaluate / Record (all tasks)

```bash
# Train (defaults below are baked per task in configure_for_task)
PYTHONPATH=. python -m train_eval --task maze
PYTHONPATH=. python -m train_eval --task minatar --game breakout
PYTHONPATH=. python -m train_eval --task cartpole

# Pure-AD control: same CartPole config, instantaneous ReLU instead of L1b
PYTHONPATH=. python -m train_eval --task cartpole --instant_relu

# LIF-AD model with K-step spiking-rate hidden units
PYTHONPATH=. python -m train_eval --task cartpole --model_type lif_ad

# AD baseline: instantaneous ReLU hidden units with the AD top-down readout
PYTHONPATH=. python -m train_eval --task cartpole --model_type ad_baseline

# Plot CartPole AD baseline vs LIF-AD return/loss curves after both runs exist
PYTHONPATH=. python plot_cartpole_ad_vs_lif_ad.py

# Greedy evaluation of saved checkpoints
PYTHONPATH=. python -m train_eval --task minatar --game breakout --play --episodes 50
PYTHONPATH=. python -m train_eval --task cartpole --instant_relu --play --episodes 100

# Record an mp4 (written under videos/)
PYTHONPATH=. python -m record --task minatar --game breakout --episodes 3 --max_steps 500 --output minatar_breakout_l1b.mp4
```

Useful overrides: `--max_step`, `--memory_size`, `--batch_size`, `--context_size`,
`--instant_relu`, `--dt_over_tau`, `--model_type {l1b,lif_ad,ad_baseline}`,
`--lif_k`, `--lif_r`, `--lif_dk_over_tau`, `--lif_v_th`, `--lif_v_reset`,
`--learn_start`, `--net_arch 400 200 200`, `--seed`,
`--hidden_norm {rms,layer,none}`, `--optimizer {rmsprop,adam}`,
`--loss_type {huber,mse}`, and `--game {breakout,space_invaders,freeway,seaquest,asterix}`.

---

## 8. Hyperparameters per task

`configure_for_task()` in `train_eval.py` sets these. MinAtar is **aligned with
the paper (Appendix G)**; maze is a tiny sanity task; CartPole follows the paper's
classic-control setup.

| Param | maze (SimpleGrid) | **minatar (paper-aligned)** | cartpole |
|---|---|---|---|
| cell type | legacy | legacy | attention |
| net_arch (cell sizes) | [64, 64] | **[400, 200, 200]** | [128, 96, 96] |
| batch_size | 32 | **512** | 512 |
| memory_size (replay) | 10 000 | **5 000 000** | 4 000 000 |
| max_step | 30 000 | **5 000 000** | 4 000 000 |
| learn_start | 500 | 5 000 | 50 000 |
| optimizer | rmsprop | **adam** | adam |
| loss | huber | **mse** | mse |
| learning_rate | 2.5e-4 | **1e-4 → 3e-5 (decay)** | 2.5e-4 |
| target update | 200 | **1 000** | 1 000 |
| train_frequency | 4 | **4** | 2 |
| ε end / fraction | 0.1 | **0.01 / 0.1** | 0.01 / 0.1 |
| double_q | False | True | True |
| hidden_norm | none | none | layer |
| connections | forward | forward | forward + recurrent + skip |
| dt_over_tau (L1b τ) | 0.5 | 0.5 | 0.5 |
| context_size (window) | 3 | 3 | 10 |

Deviation from paper for MinAtar: the paper uses replay `5e6` and a linear-warmup
→ cosine LR schedule; here the buffer is configurable via `--memory_size` and the
LR uses exponential decay from 1e-4 down to a 3e-5 floor (close approximation).

---

## 9. Training-time estimates

Measured on **Apple M4 CPU** with the paper-size MinAtar config: **~80–90 env-steps/s**.

| steps | CPU (M4) | notes |
|---|---|---|
| 1e6 | ~3.5 h | quick convergence check |
| 2e6 | ~6.5 h | |
| **5e6 (paper)** | **~16 h** | paper used a GPU (~5 h on an RTX 2080) |

On a modern GPU the run is faster, but the nets are small (400/200/200) so the
Python env-stepping loop is often the bottleneck — expect roughly a few hours,
not a 10× speedup. Always benchmark with `--max_step 50000` first.

---

## 10. Checkpoints, logs, resume

- Checkpoints: `checkpoints/<env_name>/batch_<B>_lr_<lr>_ctx_<C>/model-<step>` plus a
  `checkpoint` pointer file. The best (highest avg episode reward) is kept.
- Logs: TensorBoard event files under `logs/<env_name>/...`.
- Env names: `V1-SimpleGrid-fixed-L1b`, `V1-MinAtar-paper-<game>-L1b`,
  `V1-CartPole-Paper-L1b`.
- A prior small-net MinAtar L1b checkpoint exists at
  `V1-MinAtar-fixed-breakout-L1b/...` (128-unit, ~320k steps, eval mean ≈ 5.7
  over 30 eps). The new paper config writes to a **different** dir
  (`V1-MinAtar-paper-breakout-L1b`), so it will train from scratch and not clash.

---

## 11. Implementation notes / fixes applied

- **Checkpoint save is now TF-version-robust.** It saves to an explicit file
  prefix `<dir>/model` (TF 2.15 vs 2.21 interpret a bare directory path
  differently, which previously wrote files to the wrong place → "Load FAILED").
- **TensorBoard log path fixed.** `FileWriter` now uses the absolute `log_dir`
  directly (the old `'./%s' % abs_path` created a stray nested `Users/...` tree).
- **GPU enabled by default** (`AD_FORCE_CPU=1` to opt out).
- `--memory_size` flag added so the replay buffer can be sized per machine.

---

## 12. Status / known results

- Single-seed L1b MinAtar Breakout (old 128-unit config, ~320k steps): greedy eval
  **mean ≈ 5.7 / max 7** over 30 episodes — beats an instant-ReLU control
  (~4.2) but a single seed at small scale is not conclusive vs. the paper.
- The paper-aligned MinAtar config is ready to train (one seed) on a GPU machine.
- Not statistically validated: results should be repeated over 3–5 seeds before
  drawing conclusions.

---

## 13. Roadmap beyond L1b (not in the paper)

Optional future biological-realism stages, in increasing fidelity:
- **L2** — replace gradient descent with a fully local **three-factor Hebbian**
  rule + eligibility traces + an explicit dopamine-neuron population (no BP at all).
- **L3** — cortical-microcircuit constraints: **Dale's law** (separate E/I
  populations), **divisive normalization**, **winner-take-all** action selection,
  synaptic delays.
- Also pending: a **stateful single-step inference** path so that at deployment
  (not just training) the membrane state integrates continuously across a whole
  episode, enabling true `--context_size 1` operation.
