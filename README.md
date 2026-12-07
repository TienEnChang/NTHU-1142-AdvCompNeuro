# Implementation of Distributed TD-Error Learning in LIF Spiking Neural Networks

## Overview

This Advanced Computational Neuroscience final project at National Tsing Hua University explores reward-based learning in biologically inspired neural networks. It builds on **Artificial Dopamine (AD)**, which assigns a separate temporal-difference error to each network layer, and extends the model with firing-rate and leaky integrate-and-fire (LIF) dynamics.

The experiments examine how these neuron dynamics affect learning on CartPole and MinAtar Breakout. In the presented runs, temporal integration changes the return and TD-loss trajectories; a separate two-layer CartPole experiment reports scores of **388 for AD and 376 for LIF+AD after 80,000 training steps**.

## Methods

Each AD layer has its own action-value prediction and TD error. Layers receive input from below and feedback from the previous timestep of the layer above; their Q-values are averaged to obtain the network's action values.

The project studies three experimental settings:

- **Firing-rate AD on MinAtar:** leaky integration with a three-layer `[400, 200, 200]` network.
- **Firing-rate AD on CartPole:** comparison with an instantaneous-ReLU control using `[128, 96, 96]` layers, including `dt/τ` values of 0.3, 0.5, and 0.8.
- **LIF+AD on CartPole:** spike-rate activity over 30 internal steps, compared with AD using two `[64, 64]` layers. The presentation identifies the LIF implementation as C++.

The distributed-error method follows Guan et al. (NeurIPS 2024); firing-rate and LIF dynamics are project extensions.

## Results

[View the project presentation](https://canva.link/yehvz81wa9u2sfc) — firing-rate experiments on slides 11–16 and LIF experiments on slides 18–20.

The firing-rate CartPole curves show a late-training return dip followed by recovery, with higher TD loss than the instantaneous-ReLU control over much of the comparison. The timescale experiment shows a pronounced loss spike at `dt/τ = 0.3`, a dip and recovery at 0.5, and steadier return growth with lower late-training loss at 0.8 in the displayed run. MinAtar experiments include rollout demonstrations and checkpoint evaluation across training.

The separate **two-layer CartPole experiment at 80,000 steps** reports:

| Model | Reported score |
| --- | ---: |
| AD | 388 |
| LIF + AD | 376 |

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
- **Historical instructions:** [original README](docs/archive/README-original.md).

## Resources

- **Original research:** Guan et al., [Temporal-Difference Learning Using Distributed Error Signals](https://papers.nips.cc/paper_files/paper/2024/hash/c4bb407aa5042727317f9856dace001c-Abstract-Conference.html), NeurIPS 2024.
- **Python experiment records:** [saved CartPole evaluations](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/v1_result/eval_results) and [MinAtar checkpoint metrics](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/blob/main/analysis/minatar_breakout_checkpoint_eval.csv).
- **Demonstrations:** [rollout videos](https://github.com/TienEnChang/NTHU-1142-AdvCompNeuro/tree/main/videos).

Developed collaboratively by 張添恩, 呂菁菁, 周峻廷, and 范其瑋.
