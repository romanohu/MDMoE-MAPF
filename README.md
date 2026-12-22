# Map-Distribution Mixture-of-Experts for Multi-Agent Pathfinding

This is the code repository for the paper "[Map-Distribution Mixture-of-Experts for Multi-Agent Pathfinding](https://arxiv.org/abs/2610.25991)", introducing a map-distribution mixture-of-experts (MoE) framework for multi-agent pathfinding (MAPF).

<p align="center">
  <a href="assets/moe.png"><img src="assets/moe.png" alt="MoE framework" width="49%"></a>
</p>

## Setup

Requires Linux, Python 3.10+, [uv](https://docs.astral.sh/uv/), CMake, and a C++17 compiler.
Run commands from the repository root.

```sh
git clone https://github.com/romanohu/MDMoE-MAPF.git
cd MDMoE-MAPF
./setup.sh
```

The script initializes submodules, installs the locked dependencies, and builds
LaCAM3.
`./setup.sh` downloads missing weights and configuration files from [Hugging Face](https://huggingface.co/Romanohu794/MDMoE-MAPF).

## Model weights

Model weights and their configurations are included under `weights/MAGAT/` and
`weights/ReCAT/`. Each contains `pretrained_small.pt`, `pretrained_large.pt`,
`large_sft_rl.pt`, and `moe.pt`, with matching `_hypra.yaml` files.

## Evaluation

After setup:

```sh
uv run scripts/eval_model.py planner=neural planner.model_type=recat \
  planner.fpath=weights/ReCAT/pretrained_small.pt \
  grid_config=warehouse num_samples=100
```

Use `planner.model_type=magat`, `recat`, or `moe` for the corresponding checkpoint.
Map presets: `empty`, `random`, `maze`, `warehouse`, `room`, `sortation_compact`,
and `horizontal_stripes`. Evaluation uses PIBT collision shielding by default;
outputs are saved under `outputs/`.

## Training

Prepare imitation data with
[`collect_expert_trajectories.py`](scripts/collect_expert_trajectories.py),
[`convert_to_imitation_dataset.py`](scripts/convert_to_imitation_dataset.py), and
[`build_effective_imitation_dataset.py`](scripts/build_effective_imitation_dataset.py).
Train a dense policy or fine-tune it with reference-policy RL:

```sh
uv run scripts/train.py model=recat dataset_dir=/data/imitation
uv run scripts/train_policy_rl.py planner.model_type=recat \
  planner.fpath=weights/ReCAT/pretrained_small.pt grid_config=dense_maze
```

Train an MLP router over four frozen experts:

```sh
uv run scripts/train.py mode=router_comparison model=moe/frozen_expert_moe \
  'dataset_dir=[/data/maze,/data/random,/data/room,/data/warehouse]' \
  'model.expert_model_paths=[/models/maze.pt,/models/random.pt,/models/room.pt,/models/warehouse.pt]' \
  model.expert_model_type=recat model.router_type=mlp model.router_dim_hidden=256 num_epochs=30
```

Use `model=magat` for MAGAT training and `model.expert_model_type=magat` for MAGAT
experts. Append `--cfg job` to inspect a script's Hydra configuration.
