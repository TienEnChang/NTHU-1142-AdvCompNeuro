# Project Documentation for NTHU-1142-AdvCompNeuro

This guide contains detailed methods, operating instructions, and reproduction notes moved out of the portfolio README. For the three course projects, research descriptions and reported results follow the linked presentation; execution instructions describe the current repository implementation.

[Return to the README](../README.md)

## Methods

Artificial Dopamine (AD) gives each network layer its own action-value prediction and TD error, rather than passing a single TD error backward through the entire network. Each layer receives input from the layer below and feedback from the previous timestep of the layer above. The layer-wise Q-values are averaged to obtain the network's action values.

| Experiment | Hidden activity | Presented architecture |
| --- | --- | --- |
| Firing-rate AD on MinAtar | Leaky integration of a ReLU drive | Three layers: `[400, 200, 200]` |
| Firing-rate AD versus instantaneous-ReLU control on CartPole | Temporal integration versus an instantaneous response | Three layers: `[128, 96, 96]` |
| AD versus LIF-AD on CartPole | Instantaneous activation versus spike rate over internal LIF steps | Two layers: `[64, 64]` |

The firing-rate experiment varies `dt/τ` across **0.3, 0.5, and 0.8** on CartPole to examine the balance between memory and response speed. The presented LIF model uses **30 internal steps**, `dk/τ = 0.1`, threshold 1, and reset 0. Its current includes a bias of 1.15 and gain of 3; the comparison curve identifies this LIF implementation as C++.

The distributed-error approach follows Guan et al. (NeurIPS 2024). The firing-rate and LIF dynamics are project extensions.

## Results

[View the project presentation](https://canva.link/yehvz81wa9u2sfc) — the four comparisons below follow slides 12–16 and 19–20.

### MinAtar Breakout: learning across checkpoints

The firing-rate model's mean reward and episode length increase overall, with fluctuations between checkpoints (slide 13). The highest mean reward among the evaluated checkpoints is **28.70 at 1.58 million training steps**; the last evaluated checkpoint at 1.82 million steps scores **23.97**.

| Training steps | Mean reward | Mean episode length |
| ---: | ---: | ---: |
| 10,000 | 0.53 | 11.47 |
| 1,580,000 | **28.70** | **537.40** |
| 1,820,000 | 23.97 | 486.20 |

Values come from the [checkpoint-evaluation CSV](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/analysis/minatar_breakout_checkpoint_eval.csv) corresponding to the slide's chart, with **30 episodes per checkpoint**. Slide 12 also presents rollout demonstrations at successive training stages.

### CartPole: firing-rate AD versus instantaneous-ReLU control

Both displayed return curves approach the 500-return ceiling by 600,000 training steps (slides 14–15). The instantaneous-ReLU control reaches high returns sooner, while firing-rate AD shows a substantial late-training dip before recovering. Firing-rate AD also has higher TD loss over much of the comparison: temporal integration changes the learning trajectory without a consistent performance advantage in this run.

### CartPole: effect of the integration timescale

Slide 16 relates `dt/τ` to the balance between memory and response speed:

| `dt/τ` | State dynamics | Observed learning behavior |
| ---: | --- | --- |
| 0.3 | Longer memory, slower response | Final return approaches the ceiling, with a pronounced TD-loss spike. |
| 0.5 | Intermediate memory and response | Return drops in the middle-to-late phase, then recovers. |
| 0.8 | Shorter memory, faster response | Return rises more steadily, with lower late-training TD loss. |

### CartPole: AD versus LIF-AD

The separate **two-layer `[64, 64]` experiment** reports these scores upon reaching **80,000 training steps** (slide 19):

| Model | Reported score |
| --- | ---: |
| AD | 388 |
| LIF + AD | 376 |

The training curves on slide 20, labeled **AD (official)** and **LIF-AD (C++)**, add an important distinction: LIF-AD has lower late-training TD loss, but its plotted training returns are generally lower than AD's. Lower loss therefore does not establish better task performance in this comparison. The reported scores above are distinct from the training-return curves.

## Getting Started

Use Python 3.11 and the pinned CPU requirements. Run commands from the repository root:

```bash
git clone https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro.git
cd NTHU-1142-AdvCompNeuro
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Start with a small SimpleGrid training run.
PYTHONPATH=. python -m train_eval --task maze --max_step 5000 --episodes 5
```

For the Python firing-rate comparison on CartPole, train each configuration separately:

```bash
PYTHONPATH=. python -m train_eval --task cartpole
PYTHONPATH=. python -m train_eval --task cartpole --instant_relu
```

CartPole defaults to four million training steps. Use `--dt_over_tau` to vary the firing-rate integration timescale. After a matching checkpoint exists, add `--play --episodes 100` to evaluate it. Checkpoints and TensorBoard events are generated under `checkpoints/` and `logs/`; evaluation CSV and JSON files go to `v1_result/eval_results/`.

**Reproduction scope:** `--model_type lif_ad` runs the repository's Python/TensorFlow LIF variant. Its default three-layer `[128, 96, 96]` network and LIF parameterization differ from the two-layer C++ experiment in the presentation. The C++ implementation is not included in this repository, so the Python command does not reproduce the presented 388-versus-376 comparison.

The repository includes saved evaluation outputs and videos, but not the trained checkpoint weights or raw TensorBoard event files. Recreating checkpoint evaluations and event-based plots therefore requires training first. Use a separate environment with `requirements-gpu.txt` for the alternative CUDA setup.

## Resources

- [Training and task configuration](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/train_eval.py) and [model implementation](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/v1/agent.py)
- [CartPole evaluation records](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/v1_result/eval_results)
- [MinAtar checkpoint sweep](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/analysis/minatar_breakout_checkpoint_eval.csv) and [rollout videos](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/videos)
- [Environment and model-graph tests](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/tests)
- Guan et al., [Temporal-Difference Learning Using Distributed Error Signals](https://papers.nips.cc/paper_files/paper/2024/hash/c4bb407aa5042727317f9856dace001c-Abstract-Conference.html), NeurIPS 2024

Developed collaboratively by 張添恩, 呂菁菁, 周峻廷, and 范其瑋.

## Python Models and Task Defaults

This section describes the current Python implementation. The presentation's two-layer C++ LIF experiment uses different settings.

All variants expose a Q-value head and TD loss at each layer. For Double DQN, each layer selects the next action with its online Q-values and evaluates that action using its target network:

```text
a*_l = argmax_a Q_online,l(s_next, a)
Y_l = reward + (1 - terminal) * gamma * Q_target,l(s_next, a*_l)
delta_l = Y_l - Q_online,l(s, action)
```

Without Double DQN, the target uses the maximum next-state target Q-value. The total loss sums the layer losses. Layer inputs and recurrent state are passed through `stop_gradient`, preventing cross-layer backpropagation and backpropagation through time; optimization still uses gradients within each layer.

- **AD baseline:** instantaneous ReLU activity, with input from the layer below and previous activity from the layer above.
- **L1b:** leaky firing rates follow `r_t = r_prev + (dt/tau) * (-r_prev + ReLU(drive_t))`, with normalization determined by the task. `--dt_over_tau` sets the integration rate (default `0.5`); `--instant_relu` removes the temporal integration.
- **Python LIF-AD:** hidden activity is the spike count divided by `K`, with surrogate gradients for learning. CartPole defaults include `[128, 96, 96]` layers, `K=30`, `R=3`, `dk/tau=0.5`, threshold 1, and reset 0. The `--lif_*` arguments expose the LIF settings.

The following task defaults are defined by `configure_for_task()` in `train_eval.py`:

| Parameter | SimpleGrid | MinAtar | CartPole |
| --- | ---: | ---: | ---: |
| Hidden layers | `[64, 64]` | `[400, 200, 200]` | `[128, 96, 96]` |
| Batch size | 32 | 512 | 512 |
| Replay capacity | 10,000 | 5,000,000 | 4,000,000 |
| Training steps | 30,000 | 5,000,000 | 4,000,000 |
| Learning starts after | 500 | 5,000 | 50,000 |
| Context window | 3 | 3 | 10 |
| Connections | forward | forward | forward + recurrent + skip |
| Optimizer / loss | RMSProp / Huber | Adam / MSE | Adam / MSE |

## Running Experiments

Run from the repository root after installing the requirements. The default model is L1b.

```bash
# Full SimpleGrid and MinAtar training runs
PYTHONPATH=. python -m train_eval --task maze
PYTHONPATH=. python -m train_eval --task minatar --game breakout

# Python CartPole AD baseline and LIF-AD runs
PYTHONPATH=. python -m train_eval --task cartpole --model_type ad_baseline
PYTHONPATH=. python -m train_eval --task cartpole --model_type lif_ad

# Evaluate a matching trained checkpoint
PYTHONPATH=. python -m train_eval --task cartpole --model_type lif_ad --play --episodes 100

# Record a matching MinAtar checkpoint
PYTHONPATH=. python -m record --task minatar --game breakout --episodes 3 --max_steps 500 --output minatar_breakout_l1b.mp4

# Plot the Python AD-baseline and LIF-AD TensorBoard runs
PYTHONPATH=. python plot_cartpole_ad_vs_lif_ad.py
```

Evaluation writes CSV and JSON files under `v1_result/eval_results/`, or the directory supplied through `--eval_output`. Weights are generated under `checkpoints/` and TensorBoard events under `logs/`. Model construction attempts to load the latest matching checkpoint. Use a distinct `--env_name` for experiments that should have separate checkpoint directories, including runs with different seeds or parameter settings.

The repository contains saved evaluation summaries and videos, but not checkpoint weights or raw TensorBoard events. Evaluation, recording, and event-based plotting therefore require the corresponding trained run. The saved Python CartPole evaluations are separate from the 388/376 C++ scores reported in the presentation.

| File or module | Role |
| --- | --- |
| `train_eval.py` | Task configuration, training, and evaluation |
| `record.py` | Rollout recording |
| `plot_cartpole_ad_vs_lif_ad.py` | TensorBoard comparison plots |
| `v1/agent.py` | Cells, model graph, and learning loop |
| `v1/envs.py` | Environment adapters |
| `v1/history.py` and `v1/replay_memory.py` | Observation sequences and replay |
| `v1/base.py` | Checkpoint and log paths |

## Runtime Configuration

For the repository's alternative CUDA setup, use a separate environment and verify that TensorFlow can see the GPU:

```bash
python -m pip install -r requirements-gpu.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Use `AD_FORCE_CPU=1` to force CPU execution. MinAtar defaults to a five-million-entry replay buffer; reduce it with `--memory_size 1000000` when needed. A shorter `--max_step` limits training duration. No hardware-independent training-time estimate is assumed here.
