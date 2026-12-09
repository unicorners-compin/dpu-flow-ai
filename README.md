# TileNIC: A Transparent In-NIC Semantic Proxy for Progressive Visual Decisions

This repository hosts the open-source DPDK data-plane implementation, ARMv8 neural tile scorer kernels, protocol framing (`r_socket`), training/export pipelines, and evaluation/replay scripts for **TileNIC**, a transparent in-NIC semantic proxy that couples lightweight neural tile scoring, preemptive micro-window scheduling (`w16-to-256`), mutable priority egress queues, wire-rate pacing, out-of-order Selective Repeat ARQ (`SR-OOO`), aging-aware push-out (`Priority-pushout-TTL`), and microsecond reverse `STOP` flushing inside programmable NICs (DPUs).

## Repository Layout

- `src/` — C / DPDK 21.11.2 (`event_octeontx2`) data-plane implementation, ARMv8 neural scorer kernels (`FP32`, `INT8`, `BNN`, `DW-INT8`), preemptive/contiguity heap coordinator (`Contig-w256`), `r_socket` v2 wire headers, `SR-OOO`, and `Priority-pushout-TTL`.
- `tests/` — Unit tests and bit-exact x86/ARMv8 parity verification tests.
- `scripts/` — Scorer training (`train_rank_scorers.py`, `train_context_scorer.py`), compact C-weight export (`export_scorer_family.py`), `r_socket` host helpers, trace generators (`prepare_tilenic_traces.py`), model/window selector (`model_selection.py`), DPU hardware harnesses, and seven-family compression/feedback/saliency comparison & plotting scripts (`tmc_phase5_compression_baselines.py`, `tmc_phase5b_extended_baselines.py`, `plot_compression_baselines.py`).
- `configs/` — Experimental specifications and archived seven-family baseline summaries (`compression-baselines.json`, `extended-baselines.json`, `tilenic-design.json`, `two-task-contract.json`).
- `Makefile` — Build targets for x86 verification binaries and Octeon TX2 ARMv8 DPDK binaries.

## Hardware & Software Environment

- **Programmable NIC (DPU)**: Marvell Octeon TX2 running DPDK 21.11.2 with `event_octeontx2` hardware queues.
  - Supports both **host-attached SmartNIC proxy** (PCIe-VF) and **bump-in-the-wire gateway proxy** (host-bypassed 100GbE switch loop) deployments.
  - Constrained dual-core mode: 1 ARMv8 scorer worker + 1 coordinator (1,835–7,084 B per-model exports; 16,643 B total). Multi-core gateway mode scales across 2–16 workers.
- **Receiver / Training Host**: Linux x86_64 with Python 3.10+, PyTorch, Ultralytics (`YOLO11n-cls`), `libjpeg-turbo`, Pillow (with WebP support), NumPy, SciPy, and Matplotlib.

## In-NIC Scorer Families (ARMv8 Octeon TX2)

| Model Family | Export Size (B) | Single-Core Tile Median ($\mu$s) | Saturated 1-Worker Rate (Mbit/s RGB-eq.) |
| :--- | ---: | ---: | ---: |
| `FP32 CNN` | 7,084 | 312.10 | 18.95 |
| `INT8 CNN` (scalar C) | 2,140 | 455.52 | 16.64 |
| `BNN` (9 bit-plane XOR/popcount) | 5,584 | 64.24 | 95.95 |
| `DW-INT8` (depthwise separable) | 1,835 | 96.88 | 67.03 |

## Datasets & Reproducibility Controls

Both benchmarks use public datasets with strict cluster/trajectory deduplication (zero overlap across train/val/test):

1. **Wildfire Monitoring (D-Fire)**: Deduplicated into 508 balanced unique visual source clusters (374 train / 70 val / 64 test) on $256 \times 256$ RGB canvases, paired with frozen `YOLO11n-cls` (`teacher.pt`, SHA-256 `99caaf0b...210f4`).
2. **Corridor Obstacle Detection (PULP-DroNet v3)**: Location-stratified trajectory-hash split (186 train / 60 val / 63 test trajectories; 512 train / 96 val / 62 test clusters) on $256 \times 256$ RGB canvases, paired with frozen `YOLO11n-cls` + `MaskAdapter` (SHA-256 `68470c23...e55c5`).

All training runs use deterministic cuDNN with TF32 disabled and seeds `{2419, 2420, 2421}` (validation-selected Seed 2419).

## Quick Start

```bash
# 1. Build host-side parity & unit checks
make

# 2. Run unit & parity tests
pytest tests/

# 3. Export compact ARMv8 C weights from trained checkpoints
python3 scripts/export_scorer_family.py --help

# 4. Run seven-family codec/feedback/saliency comparison (configure TILENIC_DATA_ROOT)
TILENIC_DATA_ROOT=/path/to/datasets python3 scripts/tmc_phase5_compression_baselines.py --help
python3 scripts/plot_compression_baselines.py
```

## License

Research artifact released for academic reproducibility.
