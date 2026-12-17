# Degree-Adaptive Dropout for Graph-Wired Spiking Neural Networks

Undergraduate Project, Department of Electrical Engineering, IIT Kanpur, November 2026

**Author:** Mahir Jain (230618)  
**Supervisors:** Prof. Rajesh M Hegde, Shubham D

---

## 1. Overview

A graph-wired spiking neural network (SNN) builds each network stage as a randomly sampled directed acyclic graph (DAG) of identical spiking convolution nodes. The baseline (Yan et al., *Neural Networks*, 2024) samples the wiring but treats every node the same way. This project asks whether **a node's connectivity should change what the node does**.

| Method | What it changes | Where |
|---|---|---|
| **Baseline** | Sums inputs; optional uniform node dropout | `model_baseline.py` |
| **FNA**, Fan-In Normalized Aggregation | Divides a multi-input sum by √(number of inputs) before the LIF neuron | `model_fna.py` |
| **FDAD**, Fixed Degree-Adaptive Dropout | FNA plus a fixed dropout rate per node, based on its degree | `model_fdad.py` |
| **ATAD**, Automated Topology-Adaptive Dropout | FNA plus a learned, rank-based dropout controller with a graph-derived budget | `model_atad.py` |

All project results are **five-epoch CIFAR-10** runs with TANet-Tiny, T = 4 and Watts–Strogatz (WS) graphs (N = 32, K = 4, P = 0.75).

---

## 2. Folder structure

```
.
├── codes/
│   ├── README.md              Original run instructions
│   ├── requirements.txt       Python dependencies
│   ├── datasets.py            Data loading and augmentation
│   ├── graph.py               Graph generation, DAG conversion, skip links
│   ├── model_baseline.py      Baseline network
│   ├── model_fna.py           FNA network
│   ├── model_fdad.py          FDAD network
│   ├── model_atad.py          ATAD network
│   ├── engine_baseline.py     Train/eval loop for the baseline
│   ├── engine_fna_fdad.py     Train/eval loop for FNA and FDAD
│   ├── engine_atad.py         Train/eval loop for ATAD
│   ├── main_baseline.py       Baseline entry point
│   ├── main_fna.py            FNA entry point
│   ├── main_fdad.py           FDAD entry point
│   ├── main_atad.py           ATAD entry point
│   └── utils.py               Logging and distributed-training helpers
├── ppt/
│   └── ugp-ppt.pptx           12-slide presentation with speaker notes
├── report/
│   └── ugp-report.pdf         19-page project report
└── video/
    └── WhatsApp Video 2026-11-13 at 12.29.09.mp4    4 min 33 s narrated walkthrough
```

---

## 3. Setup and running

### 3.1 Requirements

- Python 3.10 (recommended)
- NVIDIA GPU with CUDA. The scripts use CUDA directly, and the recorded commands use **two GPUs**
- PyTorch 2.3 or newer with a matching torchvision (not listed in `requirements.txt`; install first)
- Remaining packages:

```bash
cd codes
pip install -r requirements.txt
```

| Package | Version | Used for |
|---|---|---|
| spikingjelly | 0.0.0.0.12 | LIF/IF neurons, surrogate gradient, multi-step layers |
| networkx | 3.1 | Random graph generators |
| timm | 1.0.9 | Accuracy metric (baseline, FNA, FDAD) |
| torchtoolbox | 0.1.8.2 | Cutout augmentation |
| numpy | < 2 | Seeding |
| PyYAML | any | Saving and loading graphs |

CIFAR-10 is downloaded automatically into `--data-path` on the first run.

### 3.2 Training commands

Run from `codes/`. Replace `S` with the seed.

```bash
# Baseline (WS reference; batch 96)
torchrun --nproc_per_node=2 main_baseline.py --dataset CIFAR-10 --graph-model WS \
  --data-path ./data --save-path ./outputs/baseline_seed_S \
  --epochs 5 --batch-size 96 --seed S --graph-seed S --random-seed S

# FNA
torchrun --nproc_per_node=2 main_fna.py --dataset CIFAR-10 --graph-model WS \
  --data-path ./data --save-path ./outputs/fna_seed_S \
  --epochs 5 --batch-size 96 --seed S --graph-seed S --random-seed S

# FDAD
torchrun --nproc_per_node=2 main_fdad.py --dataset CIFAR-10 --graph-model WS \
  --data-path ./data --save-path ./outputs/fdad_seed_S \
  --epochs 5 --batch-size 96 --seed S --graph-seed S --random-seed S \
  --every-node-dropout --dropout-rate 0.2 --alpha 1.0

# ATAD
export PYTORCH_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=2 main_atad.py --dataset CIFAR-10 --graph-model WS \
  --data-path ./data --save-path ./outputs/atad_seed_S \
  --epochs 5 --batch-size 64 --seed S --graph-seed S --random-seed S \
  --every-node-dropout
```

### 3.3 Uniform-rate control commands

The FDAD and ATAD controls need **node** dropout, which is off unless `--every-node-dropout` is given. The commands below follow the control description in the report. Check them against the original run logs.

```bash
# Set R to the per-seed rate from Table 7 (FDAD) or Table 8 (ATAD) of the report.
# Set B=96 for FDAD controls and B=64 for ATAD controls.
torchrun --nproc_per_node=2 main_baseline.py --dataset CIFAR-10 --graph-model WS \
  --data-path ./data --save-path ./outputs/control_seed_S \
  --epochs 5 --batch-size B --seed S --graph-seed S --random-seed S \
  --every-node-dropout --dropout-rate R
```

In the baseline, `--dropout-rate` sets both the node dropout and the classifier dropout.

### 3.4 Seeds used

| Experiment | Seeds |
|---|---|
| FNA vs baseline | 15, 42, 100 |
| FDAD α sweep | 42 |
| FDAD vs uniform | 123, 234, 777, 999, 2026 |
| ATAD vs uniform | 111, 123, 777, 888, 975, 999, 2026 |

### 3.5 Outputs

| File (in `--save-path`) | Written by | Content |
|---|---|---|
| `conv3.yaml`, `conv4.yaml` | all four | Sampled graphs |
| `best_checkpoint.pth` | all four | Model, optimizer and epoch at best accuracy (scheduler too, except ATAD) |
| `log.txt` | baseline, FNA, FDAD | One JSON line of metrics per epoch |

ATAD does not write `log.txt`; it prints accuracy, α, β, μ, ceiling and budget each epoch. Redirect the console output to keep it.

---

## 4. Code reference

### 4.1 `datasets.py`

`build_dataset(args)` returns `(train_dataset, val_dataset, num_classes)`.

| Dataset | Training transforms | Test transforms | Classes |
|---|---|---|---|
| CIFAR-10 | RandomCrop(32, padding 4), Cutout, horizontal flip, ToTensor, normalize | ToTensor, normalize | 10 |
| CIFAR-100 | Same, with CIFAR-100 statistics | ToTensor, normalize | 100 |
| IMAGENET | RandomResizedCrop(224), flip, ToTensor, normalize | Resize 256, CenterCrop 224, normalize | 1000 |

ImageNet is read from `<data-path>/train` and `<data-path>/val`. Any other name raises `NotImplementedError`. Only CIFAR-10 is used in the reported results.

### 4.2 `graph.py`

**Core pieces**

- `Node(id, type, inputs)`: type 0 is a stage input, 1 is a stage output, -1 is intermediate.
- `get_graph_info(graph)`: orients each edge from the lower to the higher node label, giving a DAG. A node with no lower neighbour is an input; a node with no higher neighbour is an output.
- `get_skip_graph(...)`: for each intermediate node, picks each predecessor with probability `skip_ratio`. The model adds a one-step-delayed copy of each picked connection.
- `get_spatiotemporal_skip_graph(...)`: deterministic alternative that uses the lowest and highest predecessors. Active only if the graph model name contains `Spatio-Temporal` (not handled by ATAD).
- `save_graph` / `load_graph`: YAML serialization.
- `build_graph(n, args)`: dispatches on `--graph-model`.

**Graph models**

| `--graph-model` | Generator |
|---|---|
| `ER` | Erdős–Rényi |
| `BA` | Barabási–Albert (uses `--M`) |
| `WS`, `Spatio-Temporal-WS` | Connected Watts–Strogatz (**used in all results**) |
| `Combined-Optimized-WS` | WS, with excess incoming edges redirected forward |
| `Decaying-Bounded-WS` | Rewiring that avoids high in-degree targets (cap K+2) |
| `Hub-Preserving-WS` | Allows hubs up to 1.5K, redirects the excess |
| `Connected-Bounded-WS` | In-degree-capped rewiring (K+1), repeated until connected |
| `Twin-Graph-WS` | Alternates rewiring probability 0.2 and 0.9 between successive calls |
| `Greedy-Path-WS` | Rewires to the farthest reachable node |
| anything else | Falls back to connected WS |

The models other than plain WS are exploratory variants and are not part of the reported results.

### 4.3 `model_baseline.py`

| Class | Role |
|---|---|
| `depthwise_separable_conv_3x3` | 3×3 depthwise convolution, then 1×1 pointwise |
| `SCN` | Spiking neuron (LIF or IF) → optional dropout → convolution → batch norm |
| `Node_OP` | Sums incoming tensors and runs the SCN. Input nodes use stride 2 and change the channel count |
| `StageBlock` | Builds one node per graph vertex, runs them in topological order, adds delayed skip copies, averages the output nodes |
| `Tiny` | CIFAR network (TANet-Tiny) |
| `Regular` | ImageNet network (TANet-Regular), not used in the results |

**TANet-Tiny data flow** (C = 96):

| Step | Operation | Channels | Resolution |
|---|---|---|---|
| Stem | 3×3 conv + BN, repeat over T = 4, spiking neuron | 96 | 32×32 |
| Single node | 3×3 conv + BN | 96 | 32×32 |
| `conv3` | 32-node graph stage | 192 | 16×16 |
| `conv4` | 32-node graph stage | 384 | 8×8 |
| Head | neuron → 1×1 conv + BN → neuron → average pool → dropout → linear | 1280 → 10 | 1×1 |

The output has shape `[T, batch, classes]` and is averaged over T in the engine. Convolution weights are drawn from a normal distribution with variance 2 / (kernel area × output channels).

**Regular** starts with a stride-2 separable convolution, has four graph stages (`conv2` with N/2 nodes, then `conv3` to `conv5` with N nodes), and ends in a 1280-channel head.

### 4.4 `model_fna.py`

Same as the baseline except in `Node_OP`: when a node receives more than one tensor, the sum is divided by √l, where l counts graph predecessors and skip copies. A single input passes unchanged.

### 4.5 `model_fdad.py`

Includes FNA's scaling and adds a per-node dropout rate, computed separately in each stage:

```
d_i   = in_degree_i + out_degree_i          (skip links excluded)
d̃_i   = (d_i − min d) / max(max d − min d, 1)
p_i   = dropout_rate × (1 − d̃_i) ^ alpha
```

The least connected node gets the full rate and the most connected gets zero. `alpha = 0` gives a uniform rate; the reported runs use `alpha = 1.0` (the parser default is 0.5). The rates apply only with `--every-node-dropout`. The classifier dropout still uses `--dropout-rate`.

### 4.6 `model_atad.py`

**Ranking.** Each node's in + out degree is converted to a dense rank `r_i` in [0, 1] within its stage.

**Rate rule.**

```
g_i = sigmoid(β (r_i − μ))
p_i = p_max × (1 − g_i) ^ α
```

**Learned scalars**, shared by both stages:

| Scalar | Parameterization | Initial value |
|---|---|---|
| α | exp(raw) | 1 |
| β | abs(raw) | 1e-4 (nearly uniform rates) |
| μ | clipped to [0, 1] | 30-step bisection (using a slope of 10) |
| p_max | clipped to [f_c / 2, f_c] | f_c |

**Graph-derived budget**, from the `conv3` in-degrees:

```
κ        = <k²> / <k>
f_c      = max(0, 1 − 1/(κ − 1))     (0 if κ ≤ 1)
B_target = f_c / 2
```

This is a heuristic inspired by the Molloy–Reed percolation criterion, not a proven failure threshold for this network.

**Gradient throttle.** Controller gradients are multiplied by `min(1, max(0.1, 5 × CV))`, where CV is the coefficient of variation of the `conv3` in-degree.

**Spike mask.** A relaxed Bernoulli keep mask (temperature 0.1) is thresholded in the forward pass and uses a straight-through gradient. It is shared across the four time steps, varies over batch, channel and position, is scaled by 1/(1 − p), and is applied only in training with `--every-node-dropout`.

ATAD has no classifier dropout, supports LIF neurons only and defines only the `Tiny` network.

### 4.7 Engines

Each provides `train_one_epoch` and `evaluate`.

| | `engine_baseline.py` | `engine_fna_fdad.py` | `engine_atad.py` |
|---|---|---|---|
| Mixed precision | yes | yes | yes |
| Gradient clipping (norm 1.0) | no | yes | yes |
| Budget penalty | no | no | `50 × (B − B_target)²` |
| Stops on non-finite loss | no | no | yes |
| Accuracy function | timm | timm | local implementation |

All average the logits over time, reset the neuron states after each batch and report Acc@1 (evaluation also reports Acc@5 and loss).

### 4.8 Entry points

All four set up distributed training, build the data loaders, seed Python, NumPy and PyTorch, convert to SyncBatchNorm, scale the learning rate, train with cosine decay (down to 1% of the initial rate) and save the best checkpoint.

| | `main_baseline` | `main_fna` | `main_fdad` | `main_atad` |
|---|---|---|---|---|
| Label smoothing | 0 | 0.1 | 0.1 | 0.1 |
| Default epochs | 300 | 300 | 300 | 5 |
| Loader workers | 8 | 8 | 8 | 4 |
| Default seeds (seed / graph / random) | 0 / 15 / 15 | 0 / 15 / 15 | 0 / 15 / 15 | 2026 / 2026 / 2026 |
| Default data path | `../data` | `../data` | `../data` | `/kaggle/working/data` |

The optimizer is SGD with momentum 0.9 and weight decay 1e-4. The learning rate is `0.1 × batch_size × world_size / 64`. ATAD puts its four controller scalars in a separate group without weight decay.

**Main arguments** (baseline, FNA, FDAD; ATAD has a subset):

| Argument | Default | Meaning |
|---|---|---|
| `--T` | 4 | Time steps |
| `--channels` | 96 | Base width |
| `--nodes` | 32 | Nodes per graph |
| `--K`, `--P`, `--M` | 4, 0.75, 8 | Graph parameters |
| `--skip-ratio` | 0.25 | Probability of a delayed skip copy |
| `--no-skip` | off | Disables skip copies |
| `--neuron-type`, `--tau` | LIF, 3.0 | Neuron settings |
| `--dropout-rate` | 0.2 | Dropout rate (not in ATAD) |
| `--every-node-dropout` | off | Dropout inside every graph node |
| `--alpha` | 0.5 | FDAD only |
| `--optimizer` | sgd | `sgd` or `adam` (not in ATAD) |

### 4.9 `utils.py`

- **Logging:** `SmoothedValue`, `MetricLogger` (ETA, timing, peak GPU memory).
- **Distributed:** `init_distributed_mode` (torchrun or SLURM variables, NCCL), `get_rank`, `get_world_size`, `is_main_process`, `save_on_master`, and suppression of printing on non-master ranks.
- **Unused helpers:** `progress_bar`, `format_time` (used only by the progress bar), `_load_checkpoint_for_ema`, `ampscaler_get_grad_norm`, `NativeScalerWithGradNormCount`.

### 4.10 `codes/README.md` and `requirements.txt`

The original README gives the environment requirements and the recorded commands. Its second "Baseline" command (batch 64) matches the ATAD batch size; to run it as a uniform-rate control, add the flags in section 3.3.

---

## 5. Report (`report/ugp-report.pdf`, 19 pages)

| Section | Pages | Content |
|---|---|---|
| Title page | 1 | Title, author, supervisors |
| 1. Introduction | 2 | SNNs, topology as a design variable, the research question (Fig. 1) |
| 2. Baseline Methodology | 2–7 | LIF model, STBP with arctangent surrogate, SCN, WS graphs and DAG conversion, delays, TANet-Tiny, dropout, training setup (Eqs. 1–9, Figs. 2–7, Table 1) |
| 3. Connectivity, Input Scale and Dropout | 7–8 | Why uniform treatment is questionable: in-degree varies, summed input variance grows, dropout noise depends on firing rate (Eqs. 10–11, Fig. 8) |
| 4. Related Work | 9 | Fan-in scaling, GCN degree normalisation, dropout, DropEdge; contribution |
| 5.1 Evaluation scope | 9–10 | Protocol and code differences (Tables 2–3) |
| 5.2 FNA | 10–12 | Method, variance argument, results (Eq. 12, Figs. 9–10, Tables 4–5) |
| 5.3 FDAD | 12–14 | Rate rule, α sweep, five-seed results (Eq. 13, Figs. 11–13, Tables 6–7) |
| 5.4 ATAD | 15–18 | Rank response, Molloy–Reed derivation, budget, mask, results (Eqs. 14–16, Figs. 14–15, Table 8) |
| 6. Conclusion | 18 | Summary and scope |
| References | 19 | 18 references |

---

## 6. Presentation (`ppt/ugp-ppt.pptx`, 12 slides)

Every slide has speaker notes.

| Slide | Title | Content |
|---|---|---|
| 1 | Title | Project, author, supervisors, graph motif |
| 2 | Wiring as a design variable | Motivation and the three methods |
| 3 | How topology sampling works | STTS pipeline, spiking node, source and sink |
| 4 | Neuron, training and TANet-Tiny | LIF equations, surrogate gradient, trajectory chart, network table |
| 5 | Connectivity, input scale and dropout noise | Three observations about uniform treatment |
| 6 | Related work and evaluation protocol | Precedents, setup, reference results |
| 7 | FNA | Formula, variance argument, per-seed and per-epoch charts |
| 8 | FDAD | Rate rule, α sweep and five-seed charts |
| 9 | ATAD rank rule and spike mask | Sigmoid controller and straight-through mask |
| 10 | ATAD budget and loss | Molloy–Reed criterion and budget penalty |
| 11 | ATAD results | Seven-seed table and chart, gains of the three methods |
| 12 | Future directions | 300 epochs, more datasets, theory, event-driven tasks |

---

## 7. Video (`video/`, 4 min 33 s, 1920×1200, with narration)

A narrated walkthrough of the presentation by the author. Timestamps are approximate.

| Time | Topic |
|---|---|
| 0:00 | Introduction and supervisors, SNN motivation |
| 0:20 | Wiring as a design variable and the three methods |
| 0:45 | Baseline paper: topology sampling and the spiking node |
| 1:10 | LIF neuron, training and TANet-Tiny |
| 1:35 | Gaps: uniform dropout, growing input sums, firing-rate-dependent noise |
| 1:55 | Related work and evaluation protocol |
| 2:20 | FNA and its results |
| 2:50 | FDAD and its results |
| 3:10 | ATAD controller and mask |
| 3:30 | ATAD dropout budget |
| 3:55 | ATAD results |
| 4:20 | Future work |

---

## 8. Results (as recorded in the report)

No logs or checkpoints are included in this submission. These values are copied from the report.

**Reference points** (different graphs and schedules, so not directly comparable)

| Source | Graph | Epochs | Acc@1 (%) |
|---|---|---|---|
| Baseline paper, TANet-Tiny | BA | 300 | 95.10 ± 0.09 |
| Project WS baseline, seed 15 | WS | 5 | 74.01 |

**FNA vs baseline** (batch 96)

| Seed | Baseline | FNA | Gain (pp) |
|---|---|---|---|
| 15 | 74.01 | 75.67 | +1.66 |
| 42 | 75.33 | 76.87 | +1.54 |
| 100 | 73.88 | 74.54 | +0.66 |
| **Mean** | **74.41** | **75.69** | **+1.29** |

**FDAD α sweep** (seed 42)

| α | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| Acc@1 (%) | 73.49 | 73.67 | 73.92 | 74.22 | 74.33 |

**FDAD vs uniform rate** (batch 96)

| Seed | Rate | Uniform | FDAD | Gain (pp) |
|---|---|---|---|---|
| 123 | 0.13333 | 73.54 | 73.85 | +0.31 |
| 234 | 0.12000 | 73.02 | 73.24 | +0.22 |
| 777 | 0.12000 | 74.13 | 74.47 | +0.34 |
| 999 | 0.13333 | 73.02 | 73.48 | +0.46 |
| 2026 | 0.14286 | 72.85 | 73.40 | +0.55 |
| **Mean** | – | **73.31** | **73.69** | **+0.38** |

**ATAD vs uniform rate** (batch 64)

| Seed | Rate | Uniform | ATAD | Gain (pp) | Final β |
|---|---|---|---|---|---|
| 111 | 0.2698 | 72.07 | 72.80 | +0.73 | 0.0131 |
| 123 | 0.2851 | 71.84 | 72.50 | +0.66 | 2.3540 |
| 777 | 0.2559 | 72.04 | 72.70 | +0.66 | 1.5649 |
| 888 | 0.2480 | 72.53 | 73.42 | +0.89 | 0.0782 |
| 975 | 0.2630 | 72.50 | 73.40 | +0.90 | 0.3164 |
| 999 | 0.2269 | 72.78 | 73.00 | +0.22 | 0.3473 |
| 2026 | 0.3224 | 70.10 | 70.60 | +0.50 | 0.3767 |
| **Mean** | – | **71.98** | **72.63** | **+0.65** | – |

---

## 9. Reading the results, and known limitations

**Scope of the comparisons**

- Each entry is a single five-epoch run. These are not converged accuracies.
- Each gain compares complete configurations. FNA, FDAD and ATAD also use label smoothing and gradient clipping, which their controls do not.
- Compare gains only within a table. Batch size, dropout settings and controls differ between methods.
- The logs record either the best or the final-epoch accuracy, so not every entry is the same statistic.
- The CIFAR-10 test split is used both for evaluation and for choosing the best checkpoint.

**Code behaviour to know about**

- `conv3` and `conv4` use the same `--graph-seed`, so their base graphs are identical. Their skip links are drawn separately.
- `--resume` reloads only the graph YAML files. It does not load model weights or optimizer state.
- `--checkpoint-path`, `--evaluate-energy`, `--evaluate-spike`, `--express-prob`, `--p-inter` and `--input-size` are accepted but unused.
- `main_atad.py` has no `--M` argument, so `--graph-model BA` fails there.
- Energy consumption is not measured.
