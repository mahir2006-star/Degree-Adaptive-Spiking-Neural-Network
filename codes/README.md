# Topology-aware SNN submission

This folder contains the baseline and the three report-named implementations:
Baseline, FNA, FDAD, and ATAD.

## Requirements

- Python 3.10 is recommended.
- An NVIDIA GPU and a CUDA-enabled PyTorch installation are required; the
  scripts explicitly use CUDA.
- Install PyTorch 2.3 or newer and a matching torchvision build, compatible
  with the machine's CUDA setup. The code uses PyTorch's `torch.amp` API.
- Install the remaining Python packages:

  ```powershell
  python -m pip install -r requirements.txt
  ```

The CIFAR-10 dataset is not bundled. The first run downloads it automatically
into the directory passed with `--data-path`, so Internet access is needed
once.

## Run

Run from this folder on Linux with two CUDA GPUs. The commands below use the
recorded arguments, with the renamed entry points and local data/output paths.

**Baseline**
```bash
torchrun --nproc_per_node=2 main_baseline.py --dataset CIFAR-10 --graph-model WS --data-path ./data --save-path ./outputs/baseline_seed_[seed_no] --epochs 5 --batch-size 96 --seed [seed_no] --graph-seed [seed_no] --random-seed [seed_no]
```

**FNA**
```bash
torchrun --nproc_per_node=2 main_fna.py --dataset CIFAR-10 --graph-model WS --data-path ./data --save-path ./outputs/fna_seed_[seed_no] --epochs 5 --batch-size 96 --seed [seed_no] --graph-seed [seed_no] --random-seed [seed_no]
```

**FDAD**
```bash
torchrun --nproc_per_node=2 main_fdad.py --dataset CIFAR-10 --graph-model WS --data-path ./data --save-path ./outputs/fdad_seed_[seed_no] --epochs 5 --batch-size 96 --seed [seed_no] --graph-seed [seed_no] --random-seed [seed_no] --every-node-dropout --dropout-rate 0.2 --alpha 1.0
```

**Baseline**
```bash
torchrun --nproc_per_node=2 main_baseline.py --dataset CIFAR-10 --graph-model WS --data-path ./data --save-path ./outputs/baseline_seed_[seed_no] --epochs 5 --batch-size 64 --seed [seed_no] --graph-seed [seed_no] --random-seed [seed_no]
```

**ATAD**
```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True && torchrun --nproc_per_node=2 main_atad.py --dataset CIFAR-10 --graph-model WS --data-path ./data --save-path ./outputs/atad_seed_[seed_no] --epochs 5 --batch-size 64 --seed [seed_no] --graph-seed [seed_no] --random-seed [seed_no] --every-node-dropout
```
