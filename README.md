# Implementation of Distributed TD-Error Learning in LIF Spiking Neural Networks

## Overview

This Advanced Computational Neuroscience final project at National Tsing Hua University explores reward-based learning in biologically inspired neural networks. It builds on **Artificial Dopamine (AD)**, which assigns a separate temporal-difference error to each network layer, and extends the model with firing-rate and leaky integrate-and-fire (LIF) dynamics.

The experiments examine learning on CartPole and MinAtar Breakout. Firing-rate AD improves across MinAtar checkpoints and approaches the CartPole return ceiling, while its integration timescale affects learning stability. A separate LIF-AD comparison shows lower late-training TD loss alongside generally lower training returns than AD, highlighting the difference between loss and task performance.

## Methods

Each AD layer has its own action-value prediction and TD error. Layers receive input from below and feedback from the previous timestep of the layer above; their Q-values are averaged to obtain the network's action values.

The project studies three experimental settings:

- **Firing-rate AD on MinAtar:** leaky integration with a three-layer `[400, 200, 200]` network.
- **Firing-rate AD on CartPole:** comparison with an instantaneous-ReLU control using `[128, 96, 96]` layers, including `dt/τ` values of 0.3, 0.5, and 0.8.
- **LIF+AD on CartPole:** spike-rate activity over 30 internal steps, compared with AD using two `[64, 64]` layers. The presentation identifies the LIF implementation as C++.

The distributed-error method follows Guan et al. (NeurIPS 2024); firing-rate and LIF dynamics are project extensions.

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

Use Python 3.11 and run commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=. python -m train_eval --task maze --max_step 5000 --episodes 5
```

This starts a small SimpleGrid run with the repository's Python implementation. For CartPole, MinAtar, checkpoint evaluation, and GPU setup, see the [experiment and reproduction guide](docs/project-documentation.md#getting-started). The repository's Python LIF variant differs from the presented C++ experiment and does not reproduce that comparison directly.

## Documentation

- **Model reference:** [Python model definitions and task defaults](docs/project-documentation.md#python-models-and-task-defaults).
- **Experiment guide:** [training, evaluation, recording, and checkpoint handling](docs/project-documentation.md#running-experiments).
- **Runtime setup:** [GPU configuration, CPU mode, and replay-buffer sizing](docs/project-documentation.md#runtime-configuration).
- **Core implementation:** [training and task configuration](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/train_eval.py) and [AD model code](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/v1/agent.py).

## Resources

- **Original research:** Guan et al., [Temporal-Difference Learning Using Distributed Error Signals](https://papers.nips.cc/paper_files/paper/2024/hash/c4bb407aa5042727317f9856dace001c-Abstract-Conference.html), NeurIPS 2024.
- **Python experiment records:** [saved CartPole evaluations](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/v1_result/eval_results) and [MinAtar checkpoint metrics](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/analysis/minatar_breakout_checkpoint_eval.csv).
- **Demonstrations:** [rollout videos](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/videos).

Developed collaboratively by 張添恩, 呂菁菁, 周峻廷, and 范其瑋.
