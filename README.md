# Artificial Dopamine: Rate and Spiking Variants


Developed collaboratively by 張添恩, 呂菁菁, 周峻廷, and 范其瑋
as a final project for Advanced Computational Neuroscience at National
Tsing Hua University, this project explores dopamine-inspired reinforcement
learning in biologically inspired neural networks.

This repository studies whether temporal neuron dynamics can be added to
**Artificial Dopamine (AD)** without giving up its distributed temporal-difference
(TD) learning rule. It implements and compares three AD model families:

| Variant | Hidden-unit dynamics | Purpose |
|---|---|---|
| **AD baseline** | Instantaneous ReLU | Matched paper-style reference |
| **L1b** | Persistent leaky firing rate | Tests temporal rate dynamics as memory |
| **LIF-AD** | K-step leaky integrate-and-fire spike rate | Tests a spiking-rate extension |

The shared research question is: **can firing-rate or spiking dynamics preserve
AD performance relative to a matched instantaneous AD baseline?**

AD is based on Guan et al., *Temporal-Difference Learning Using Distributed Error
Signals* (NeurIPS 2024; source PDF is in the repository root). The original
paper contributes the local, per-layer TD errors and the absence of cross-layer
backpropagation. The L1b and LIF dynamics are extensions in this project.

## What is implemented

- A common AD training loop for SimpleGrid, MinAtar, and CartPole-v1.
- Per-layer Q-value heads, local TD losses, target networks, replay, and Double DQN.
- A matched CartPole comparison between L1b, AD baseline, and LIF-AD.
- Greedy checkpoint evaluation, rollout recording, TensorBoard logs, and a
  CartPole AD-baseline-versus-LIF-AD plotting utility.

The implementation still uses gradient descent within each layer. It is not a
fully local Hebbian or biologically complete learning system.

## Quick start

Create the pinned Python environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a short smoke test before launching a full experiment:

```bash
PYTHONPATH=. python -m train_eval --task cartpole --max_step 50000
```

The project expects commands to run from the repository root with `PYTHONPATH=.`.
Use the pinned environment: the system/Conda TensorFlow and NumPy combination may
be incompatible with this TensorFlow 2.15.1 codebase.

## Run an experiment

### CartPole comparison

```bash
# L1b: leaky firing-rate dynamics
PYTHONPATH=. python -m train_eval --task cartpole

# Instantaneous-ReLU control on the L1b architecture
PYTHONPATH=. python -m train_eval --task cartpole --instant_relu

# Matched paper-style AD baseline and LIF-AD comparison models
PYTHONPATH=. python -m train_eval --task cartpole --model_type ad_baseline
PYTHONPATH=. python -m train_eval --task cartpole --model_type lif_ad

# Compare the latter two runs from TensorBoard data
PYTHONPATH=. python plot_cartpole_ad_vs_lif_ad.py
```

### MinAtar and SimpleGrid

```bash
PYTHONPATH=. python -m train_eval --task maze
PYTHONPATH=. python -m train_eval --task minatar --game breakout
```

### Evaluate or record a checkpoint

```bash
PYTHONPATH=. python -m train_eval --task cartpole --model_type lif_ad --play --episodes 100
PYTHONPATH=. python -m record --task minatar --game breakout --episodes 3 --max_steps 500 --output minatar_breakout_l1b.mp4
```

Evaluation writes per-episode CSV and JSON summaries to `v1_result/eval_results`
unless `--eval_output` is supplied.

## Model families

All variants retain AD's per-layer prediction heads and local losses. For layer
`l`, the target and error are:

```text
Y_l = r + gamma * max_a Q_target,l(s_next, a)
delta_l = Y_l - Q_l(s, a)
loss = sum_l loss_fn(delta_l)
```

Layer outputs passed to other layers, and recurrent state passed between sampled
timesteps, use `stop_gradient`. This prevents cross-layer backpropagation and
backpropagation through time (BPTT). Actions use the mean Q-value across layers.

### AD baseline

`--model_type ad_baseline` uses an instantaneous ReLU hidden state and the
top-down AD input form:

```text
u_t[l] = concat(h_t[l-1], h_(t-1)[l+1])
h_t[l] = ReLU(W_in[l] * u_t[l] + b_in[l])
```

It is the direct reference for LIF-AD on CartPole, with `net_arch=[128, 96, 96]`.

### L1b firing-rate model

The default `--model_type l1b` uses leaky-integrator rates:

```text
drive_t = W_in * x_t
f_t     = ReLU(drive_t)
r_t     = r_(t-1) + (dt/tau) * (-r_(t-1) + f_t)
h_t     = norm(r_t)
```

`dt_over_tau` controls the memory timescale (default `0.5`). The `--instant_relu`
flag removes this integration to provide the L1b control.

### LIF-AD

`--model_type lif_ad` integrates a constant input over `K` internal LIF steps,
then exposes the spike count as a rate. Its default CartPole configuration is
`net_arch=[128, 96, 96]`, `K=30`, `R=3`, `dk_over_tau=0.5`, `V_th=1`, and
`V_reset=0`. The forward pass emits hard spikes; training uses a straight-through
sigmoid surrogate at the threshold.

Use `--lif_k`, `--lif_r`, `--lif_dk_over_tau`, `--lif_v_th`, and
`--lif_v_reset` to change these parameters.

## Defaults by task

`configure_for_task()` in `train_eval.py` owns the defaults.

| Parameter | SimpleGrid | MinAtar | CartPole |
|---|---:|---:|---:|
| Network | `[64, 64]` | `[400, 200, 200]` | `[128, 96, 96]` |
| Batch size | 32 | 512 | 512 |
| Replay capacity | 10,000 | 5,000,000 | 4,000,000 |
| Training steps | 30,000 | 5,000,000 | 4,000,000 |
| Optimizer / loss | RMSProp / Huber | Adam / MSE | Adam / MSE |
| Connections | forward | forward | forward + recurrent + skip |
| Context window | 3 | 3 | 10 |

The MinAtar setup follows the paper's scale closely, but its learning-rate
schedule is exponential decay rather than the paper's warm-up plus cosine
schedule. A 5-million-entry replay buffer requires about 8 GB of system RAM;
on smaller machines, start with `--memory_size 1000000`.

## Results so far

These are useful checkpoints, not a statistical claim: each reported result is
from one seed or one checkpoint family.

| Task / variant | Evaluation | Observed result |
|---|---|---:|
| CartPole AD baseline | 100 greedy episodes | mean return **500.00** |
| CartPole LIF-AD | 100 greedy episodes | mean return **499.99** |
| MinAtar Breakout L1b (older 128-unit run) | 30 greedy episodes | mean about **5.7**, max 7 |
| MinAtar Breakout instant-ReLU control (older run) | 30 greedy episodes | mean about **4.2** |

Committed CartPole artefacts include
`v1_result/cartpole_ad_vs_lif_ad_analysis/cartpole_ad_vs_lif_ad_return_loss.png`
and the evaluation summaries under `v1_result/eval_results/`. Repeat each
condition across 3–5 seeds before drawing performance conclusions.

## GPU and runtime

For a full MinAtar run, install the GPU requirements and verify TensorFlow sees a
device:

```bash
pip install -r requirements-gpu.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

GPU is enabled by default; set `AD_FORCE_CPU=1` to force CPU execution. A
paper-size MinAtar run measured about 80–90 environment steps/s on an Apple M4
CPU (roughly 16 hours for 5M steps). Benchmark with `--max_step 50000` before a
long run.

## Repository map

```text
train_eval.py                     Training, evaluation, task configurations
record.py                         Render a checkpoint rollout to MP4/GIF
plot_cartpole_ad_vs_lif_ad.py     Plot CartPole comparison metrics
analyze_checkpoints.py            Checkpoint analysis helper
v1/agent.py                       AD cells, model graph, and training loop
v1/envs.py                        SimpleGrid, MinAtar, and CartPole adapters
v1/history.py                     Observation-window handling
v1/replay_memory.py               Contiguous-sequence replay buffer
tests/                            Environment and model-graph tests
```

Checkpoints live in `checkpoints/`; TensorBoard logs in `logs/`; recordings in
`videos/`. Training resumes from the latest checkpoint for the same configuration.

## Next steps

1. Repeat the CartPole comparison across seeds and report learning speed,
   variance, and final return—not only best checkpoint return.
2. Run the matched variants on MinAtar at a practical scale, then the full
   paper-scale setting where compute permits.
3. Add stateful single-step inference so L1b membrane state can persist through
   a complete deployment episode with `--context_size 1`.
4. Only after that comparison is established, explore more biologically local
   learning (three-factor eligibility rules) and circuit constraints such as
   E/I separation or divisive normalization.

## Important scope note

The paper's core contribution is distributed local TD error, not spiking neurons,
membrane time constants, eligibility traces, or cortical circuit constraints.
Those features are extensions or future work in this repository.
