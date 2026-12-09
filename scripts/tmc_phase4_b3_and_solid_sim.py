#!/usr/bin/env python3
"""IEEE TMC Phase 4: B3 Host Shallow-Buffer Pacing Benchmark + Deep S2/S3/Archive Suite.

Non-destructive host + RTX 4090 D (GPU 1) benchmark & multi-seed evaluation:
  - A1: Physical Archive M3 Wire/Retx Ledger + 5-Fold Cross-Fitted Selector Audit
        (Archived Stage-1/2 + Expanded All-Physical pool including B2 & Phase 3)
  - B3a: Real Linux kernel UDP loopback + pthread 2-core Host Shallow-Buffer
         Pacing Benchmark (spin / sleep / ETF lookahead / bulk) under 0/2/4 CFS
         compute contention vs physical DPU event_octeontx2 (B2 & S4a-HW)
  - B3b: Causal ETF lookahead horizon sweep Delta_ahead in [0..250] ms across
         isolated M1/M2 rates and S3 continuous streams
  - S2-Plus: Multi-seed (10x64) real-GPU cross-layer transport/L2 sweep
             (RLC-UM SR-OOO + Fixed-RTO-20ms, RLC-AM HOL + Adaptive-SRTT,
              RLC-UM SR-OOO + Adaptive-SRTT, RLC-UM SR-OOO + Adaptive-SRTT-NACK)
             across RTT=[5..150] ms, 10%/15% GE loss, and 5G HARQ +24ms jitter
  - S3-Plus: Coupled multi-frame STOP loss (M6-Burst & S3-Stream) across
             Single-STOP / Idempotent-STOP-20ms / Cumulative-Bitmap + low-prevalence
             duty cycle pi in {0.05, 0.10, 0.25}, TTL/T_int sensitivity, and
             Task-2 Obstacle Collision62 continuous streaming on RTX 4090 D.
"""
import argparse
import base64
import collections
import csv
import ctypes
import gzip
import hashlib
import heapq
import io
import json
import math
import os
import random
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('TILENIC_DATA_ROOT', './data'))
PHASE2_JSON = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase2-b2-physical.json'
PHASE3_JSON = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase3-s3-s4-physical.json'
PHASE3_CKPT_DIR = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase3-ckpt'
DEFAULT_OUT = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase4-b3-and-solid-sim.json'

DATA_WIRE_BYTES = 866
DATA_WIRE_BITS = DATA_WIRE_BYTES * 8
CTRL_WIRE_BYTES = 98
ALARM_THRESHOLD = 0.80
HORIZON_MS = 20000.0
HORIZON_NS = 20_000_000_000
BIN_NS = 20_000_000
DRONET_ZIP_SHA256 = 'b6bbae10dbeb7505e90d3368c76fae5869324533f72b475e770f221721db65c5'

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
from tilenic_stage2_wire import (  # noqa: E402
    SUBMIT, DATA, ACK, NACK, STOP, END, END_ACK, EXPIRED, READY,
    encode, decode, header, require,
)
from tilenic_stage2_receiver import Stage2Receiver, checkpoint_predictor  # noqa: E402


# ---------------------------------------------------------------------------
# Basic deterministic helpers & stats
# ---------------------------------------------------------------------------

def log_msg(msg: str):
    print(f'[phase4 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def cluster_key(cluster: str) -> int:
    return hash64(cluster)


def make_w0_order():
    offsets = [
        (1, 1), (3, 3), (1, 3), (3, 1),
        (0, 0), (2, 2), (0, 2), (2, 0),
        (1, 0), (3, 2), (1, 2), (3, 0),
        (0, 1), (2, 3), (0, 3), (2, 1),
    ]
    perm = []
    for k in range(16):
        dy, dx = offsets[k]
        for y in range(4):
            for x in range(4):
                perm.append((4 * y + dy) * 16 + (4 * x + dx))
    return perm


W0_ORDER = make_w0_order()


class GEChannel:
    """Exact 64-bit SplitMix+xorshift GE channel matching tilenic_loss_arq.h and Phase 1."""

    def __init__(self, seed: int, cluster_k: int, percent: int):
        self.percent = int(percent)
        if percent <= 0:
            self.state = 0
            self.bad = 0
            return
        z = (seed ^ cluster_k ^ (percent * 0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        for _ in range(2):
            z = (z + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            z = (z ^ (z >> 31)) & ((1 << 64) - 1)
        self.state = z or 1
        self.bad = 0

    def _next_u32(self) -> int:
        x = self.state
        x ^= (x << 13) & ((1 << 64) - 1)
        x ^= (x >> 17)
        x ^= (x << 5) & ((1 << 64) - 1)
        self.state = x or 1
        return self.state & 0xFFFFFFFF

    def next(self, rank: int = 0, attempt: int = 1) -> int:
        if self.percent <= 0:
            return 0
        if self.percent >= 100:
            return 1
        # Two-state Gilbert-Elliott burst channel (mean burst len = 2 pkts, steady-state loss = percent%)
        p = self.percent / 100.0
        r_gb = 0.5  # bad->good prob
        if p >= 0.5:
            p_bg = r_gb
        else:
            p_bg = p * r_gb / max(1e-9, 1.0 - p)
        thresh_bg = int(round(p_bg * 4294967296.0))
        thresh_gb = int(round(r_gb * 4294967296.0))
        # Seed transition deterministically for (rank, attempt) while maintaining channel Markov state
        _ = (rank, attempt)
        u = self._next_u32()
        if self.bad:
            if u < thresh_gb:
                self.bad = 0
        else:
            if u < thresh_bg:
                self.bad = 1
        if not self.bad:
            return 0
        return 1


def trace_deadline(rates, bin_ns: int, start_ns: int, bits: int, phase_ns: int = 0) -> int:
    """Exact bit-nanosecond integral matching tilenic_trace_service.h."""
    cursor = start_ns + phase_ns
    rem_num = bits * 1_000_000_000
    n_bins = len(rates)
    while rem_num > 0:
        idx = cursor // bin_ns
        if idx >= n_bins:
            idx = n_bins - 1
        r = rates[idx]
        avail_ns = bin_ns - (cursor % bin_ns)
        service = r * avail_ns
        if r > 0 and service >= rem_num:
            dur = (rem_num + r - 1) // r
            return cursor + dur - phase_ns
        rem_num -= service
        cursor += avail_ns
    return cursor - phase_ns


def wilcoxon_exact_or_norm(differences):
    import numpy as np
    vals = np.asarray(differences, dtype=float)
    vals = vals[vals != 0]
    n = len(vals)
    if n == 0:
        return dict(n_nonzero=0, w_min=0.0, p_two_sided=1.0)
    order = np.argsort(np.abs(vals))
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(vals[order[j]]) == abs(vals[order[i]]):
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    w_plus = float(ranks[vals > 0].sum())
    w_minus = float(ranks[vals < 0].sum())
    w_min = min(w_plus, w_minus)
    if n <= 35:
        # Exact integer DP on 2x ranks
        r2 = [int(round(2 * r)) for r in ranks]
        total2 = sum(r2)
        counts = [1] + [0] * total2
        used = 0
        for w in r2:
            for s in range(used, -1, -1):
                counts[s + w] += counts[s]
            used += w
        obs2 = int(round(2 * w_plus))
        lo = sum(counts[:obs2 + 1])
        hi = sum(counts[obs2:])
        p = min(1.0, 2.0 * min(lo, hi) / (1 << n))
        return dict(n_nonzero=n, w_min=w_min, p_two_sided=float(p), method='exact')
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_min - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return dict(n_nonzero=n, w_min=w_min, z=float(z), p_two_sided=float(p), method='normal')


def paired_bootstrap(differences, units, seed: int = 20261114, repetitions: int = 10000):
    import numpy as np
    d = np.asarray(differences, dtype=float)
    groups = [np.flatnonzero(np.asarray(units) == u) for u in sorted(set(units))]
    rng = np.random.default_rng(seed)
    means, medians = [], []
    if all(len(g) == 1 for g in groups):
        for start in range(0, repetitions, 512):
            bs = min(512, repetitions - start)
            sampled = d[rng.integers(0, len(d), (bs, len(d)))]
            means.extend(sampled.mean(1))
            medians.extend(np.median(sampled, axis=1))
    else:
        for _ in range(repetitions):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            s = d[idx]
            means.append(float(s.mean()))
            medians.append(float(np.median(s)))
    return dict(
        mean=float(d.mean()),
        median=float(np.median(d)),
        mean_ci95=[float(x) for x in np.percentile(means, [2.5, 97.5])],
        median_ci95=[float(x) for x in np.percentile(medians, [2.5, 97.5])],
        units=len(groups),
        draws=repetitions,
    )


def summarize_rows(rows, horizon_ms: float = 20000.0):
    import numpy as np
    pos = [r for r in rows if r['label'] == 1]
    neg = [r for r in rows if r['label'] == 0]
    tp = [r['warning_ms'] for r in pos if r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= horizon_ms]
    fp_list = [r for r in neg if r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= horizon_ms]
    j = [min(r['warning_ms'], horizon_ms) if (r['alarm'] and r['warning_ms'] is not None) else horizon_ms for r in pos]
    out = dict(
        frames=len(rows),
        positive=len(pos),
        negative=len(neg),
        tp=len(tp),
        fn=len(pos) - len(tp),
        fp=len(fp_list),
        tn=len(neg) - len(fp_list),
        tpr=float(len(tp) / len(pos)) if pos else None,
        fpr=float(len(fp_list) / len(neg)) if neg else None,
        tp_mean_ms=float(np.mean(tp)) if tp else None,
        tp_median_ms=float(np.median(tp)) if tp else None,
        tp_p90_ms=float(np.percentile(tp, 90)) if tp else None,
        j20_mean_ms=float(np.mean(j)) if j else None,
        j20_median_ms=float(np.median(j)) if j else None,
        j20_p90_ms=float(np.percentile(j, 90)) if j else None,
    )
    if rows:
        for k in ('deliveries', 'tiles', 'transmitted_ranks'):
            if k in rows[0] and rows[0][k] is not None:
                out['pos_tiles_mean'] = float(np.mean([r[k] for r in pos])) if pos else None
                out['all_tiles_mean'] = float(np.mean([r[k] for r in rows]))
                break
        if 'tx_packets' in rows[0]:
            out['tx_packets_mean'] = float(np.mean([r['tx_packets'] for r in rows]))
            out['pos_tx_packets_mean'] = float(np.mean([r['tx_packets'] for r in pos])) if pos else None
        if 'retx_packets' in rows[0]:
            out['retx_packets_mean'] = float(np.mean([r['retx_packets'] for r in rows]))
        if 'bytes_tx' in rows[0]:
            out['bytes_tx_mean'] = float(np.mean([r['bytes_tx'] for r in rows]))
            out['bytes_saved_vs_full_pct'] = float(100.0 * (1.0 - out['bytes_tx_mean'] / (256.0 * DATA_WIRE_BYTES)))
        elif 'tx_packets' in rows[0]:
            bmean = float(np.mean([r['tx_packets'] * DATA_WIRE_BYTES for r in rows]))
            out['bytes_tx_mean'] = bmean
            out['bytes_saved_vs_full_pct'] = float(100.0 * (1.0 - bmean / (256.0 * DATA_WIRE_BYTES)))
        elif 'transmitted_ranks' in rows[0]:
            bmean = float(np.mean([r['transmitted_ranks'] * DATA_WIRE_BYTES for r in rows]))
            out['bytes_tx_mean'] = bmean
            out['bytes_saved_vs_full_pct'] = float(100.0 * (1.0 - bmean / (256.0 * DATA_WIRE_BYTES)))
        if 'excess_tiles' in rows[0]:
            out['excess_tiles_pos_mean'] = float(np.mean([r['excess_tiles'] for r in pos])) if pos else None
        if 'completion_ms' in rows[0]:
            out['completion_ms_mean'] = float(np.mean([r['completion_ms'] for r in rows]))
    return out


# ---------------------------------------------------------------------------
# Environment & Core Topology Discovery
# ---------------------------------------------------------------------------

def discover_disjoint_physical_cores():
    """Select distinct physical cores from sched_getaffinity(0) (zero shared SMT siblings)."""
    avail = sorted(os.sched_getaffinity(0))
    groups = collections.OrderedDict()
    for cpu in avail:
        topo = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        if topo.is_file():
            txt = topo.read_text().strip()
            sibs = []
            for part in txt.split(','):
                if '-' in part:
                    a, b = map(int, part.split('-'))
                    sibs.extend(range(a, b + 1))
                else:
                    sibs.append(int(part))
            key = tuple(sorted(sibs))
        else:
            key = (cpu,)
        groups.setdefault(key, []).append(cpu)

    # Pick one primary CPU per distinct physical core
    phys_cores = [cpus[0] for cpus in groups.values() if cpus]
    require(len(phys_cores) >= 4, f'Need >=4 distinct physical cores, found {len(phys_cores)} ({phys_cores})')
    sender_cores = phys_cores[:2]
    shaper_core = phys_cores[2]
    recv_cores = phys_cores[3:]
    return dict(
        available_logical_cpus=avail,
        distinct_physical_core_count=len(phys_cores),
        physical_core_primaries=phys_cores,
        sender_cores=sender_cores,
        shaper_core=shaper_core,
        receiver_cores=recv_cores,
    )


def setup_environment(work: Path):
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = '1'
    yolo_cfg = work / 'yolo-cfg'
    mpl_cfg = work / 'mpl-cfg'
    yolo_cfg.mkdir(parents=True, exist_ok=True)
    mpl_cfg.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg)
    os.environ['MPLCONFIGDIR'] = str(mpl_cfg)

    require(DATA_ROOT.exists(), f'Missing DATA_ROOT: {DATA_ROOT}')

    apps_gpu1 = ''
    for attempt in range(5):
        apps_gpu1 = subprocess.check_output(
            ['nvidia-smi', '--id=1', '--query-compute-apps=pid', '--format=csv,noheader'],
            text=True,
        ).strip()
        if not apps_gpu1:
            break
        if attempt < 4:
            time.sleep(2)
    require(not apps_gpu1, f'GPU 1 is not exclusive! Active PIDs: {apps_gpu1}')

    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected 1 CUDA device under CUDA_VISIBLE_DEVICES=1')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    core_topo = discover_disjoint_physical_cores()
    clk_res = time.get_clock_info('monotonic').resolution
    loadavg = Path('/proc/loadavg').read_text().strip() if Path('/proc/loadavg').exists() else ''
    uname = subprocess.check_output(['uname', '-srm'], text=True).strip()
    lscpu_txt = subprocess.check_output(['lscpu'], text=True)
    cpu_model = next((ln.split(':', 1)[1].strip() for ln in lscpu_txt.splitlines() if ln.startswith('Model name:')), '')

    return dict(
        gpu_name=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        cpu_model=cpu_model,
        uname=uname,
        loadavg=loadavg,
        monotonic_resolution_s=clk_res,
        core_topology=core_topo,
    )


def find_or_fetch_dronet_zip(work: Path) -> Path:
    tmp_cache = Path('/tmp/Dataset_PULP_Dronet_v3.zip')
    candidates = [
        tmp_cache,
        Path('/dev/shm/compin-obstacle-model-selection-20261021/Dataset_PULP_Dronet_v3.zip'),
        DATA_ROOT / 'results/issue-24/artifacts/obstacle-model-selection-20261021/Dataset_PULP_Dronet_v3.zip',
    ]
    for c in candidates:
        if c.is_file() and sha256_file(c) == DRONET_ZIP_SHA256:
            return c
    for base in (Path('/dev/shm'), Path.home()):
        if not base.exists():
            continue
        for p in base.rglob('Dataset_PULP_Dronet_v3.zip'):
            if p.is_file() and sha256_file(p) == DRONET_ZIP_SHA256:
                return p
    dest = work / 'Dataset_PULP_Dronet_v3.zip'
    subprocess.run(
        ['compin-data', 'minio', 'get',
         'datasets/rzy/dpu-flow-ai/dronet-v3-13348430/Dataset_PULP_Dronet_v3.zip', str(dest)],
        check=True,
    )
    require(dest.is_file() and sha256_file(dest) == DRONET_ZIP_SHA256, 'MinIO DroNet ZIP SHA mismatch')
    return dest


def load_all_data(work: Path):
    import numpy as np
    from PIL import Image, ImageOps

    artifacts = DATA_ROOT / 'results/issue-24/artifacts'
    ms_dir = artifacts / 'model-selection-20261021'
    obs_dir = artifacts / 'obstacle-model-selection-20261021'
    prep_dir = artifacts / 'tilenic-redesign-20261106/stage2-cpu-20261106'
    st1_dir = artifacts / 'tilenic-redesign-20261106/stage1-attempt04'
    s23_dir = artifacts / 'tilenic-redesign-20261106/stage23-archive-20261106'
    s3_sup_dir = artifacts / 'tilenic-redesign-20261106/stage3-supplement-20261108'

    # 1. Fire test (64)
    selection = json.loads((ms_dir / 'selection.json').read_text())
    sel_by_sha = {r['canvas_sha256']: r for r in selection}
    fire_imgs = np.load(st1_dir / 'm1-images.npy')
    require(fire_imgs.shape == (64, 256, 256, 3), f'Unexpected fire_imgs shape {fire_imgs.shape}')
    fire_meta = []
    for i in range(64):
        r = sel_by_sha[sha256_bytes(fire_imgs[i].tobytes())]
        require(r['split'] == 'test', f'fire[{i}] not test split')
        fire_meta.append(dict(img_idx=i, **r))

    # 2. Obstacle test (62)
    obs_freeze = json.loads((prep_dir / 'collision62/freeze.json').read_text())
    obs_meta = []
    obs_list = []
    dronet_zip = find_or_fetch_dronet_zip(work)
    with zipfile.ZipFile(dronet_zip) as zf:
        for i, r in enumerate(obs_freeze['samples']):
            im = np.asarray(ImageOps.pad(
                Image.open(io.BytesIO(zf.read(r['relative_path']))).convert('RGB'),
                (256, 256), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
            require(im.shape == (256, 256, 3) and sha256_bytes(im.tobytes()) == r['canvas_sha256'], f'obs sha {i}')
            obs_list.append(im)
            obs_meta.append(dict(img_idx=i, **r))
    obs_imgs = np.stack(obs_list)

    # 3. Traces
    traces = {}
    trace_paths = {}
    for p in sorted((artifacts / 'tilenic-redesign-20261106').glob('**/traces/*.txt')):
        if p.stem in ('E1-250k', 'E2-1M', 'U1-3GPP-LOS', 'U2-3GPP-Obstructed') and p.stem not in traces:
            tokens = p.read_text().split()
            cnt = int(tokens[1])
            bns = int(tokens[2])
            rates = [int(x) for x in tokens[3:]]
            if len(rates) == cnt:
                traces[p.stem] = dict(bin_ns=bns, rates=rates, path=str(p))
                trace_paths[p.stem] = str(p)
    require('U2-3GPP-Obstructed' in traces, 'U2 trace missing')

    # 4. Canonical models
    models = {
        'fire_dw': ms_dir / 'depthwise_int8-s2419.bin',
        'fire_bnn': ms_dir / 'bnn-s2419.bin',
        'obs_dw': obs_dir / 'depthwise_int8-s2421.bin',
    }
    for k, p in models.items():
        require(p.is_file(), f'Missing model {k}: {p}')

    # 5. Native scorer family.so & coordinator.so -> precompute exact scores
    family_so = work / 'family.so'
    subprocess.run(
        [
            'cc', '-O3', '-std=c11', '-ffp-contract=off', '-fPIC', '-shared',
            '-I', str(REPO_ROOT / 'src'),
            str(REPO_ROOT / 'src/scorer_family.c'),
            str(REPO_ROOT / 'src/scorer_family_api.c'),
            '-o', str(family_so), '-lm',
        ],
        check=True,
    )
    fam = ctypes.CDLL(str(family_so))
    fam.family_open.argtypes = [ctypes.c_char_p]
    fam.family_open.restype = ctypes.c_void_p
    fam.family_close.argtypes = [ctypes.c_void_p]
    fam.family_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]

    def score_imgs(model_path: Path, imgs):
        n = len(imgs)
        tiles_u8 = np.ascontiguousarray(
            imgs.reshape(n, 16, 16, 16, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, 256, 768),
            dtype=np.uint8,
        )
        h = fam.family_open(str(model_path).encode())
        require(bool(h), f'family_open failed: {model_path}')
        ids = (ctypes.c_uint32 * 256)(*range(256))
        buf = (ctypes.c_float * 256)()
        out = np.empty((n, 256), dtype=np.float32)
        t0 = time.monotonic()
        try:
            for i in range(n):
                fam.family_batch(h, tiles_u8[i].ctypes.data_as(ctypes.c_void_p), ids, buf, 256)
                out[i] = np.ctypeslib.as_array(buf)
        finally:
            fam.family_close(h)
        med_ns = int(round((time.monotonic() - t0) * 1e9 / max(1, n)))
        return out, tiles_u8, med_ns

    fire_dw_scores, fire_tiles_u8, fire_x86_ns = score_imgs(models['fire_dw'], fire_imgs)
    obs_dw_scores, obs_tiles_u8, obs_x86_ns = score_imgs(models['obs_dw'], obs_imgs)

    # Precompute Preemptive-w16-to-256 orders for Fire DW-INT8
    w0_slice = W0_ORDER[:16]
    fire_dw_preempt_orders = []
    for i in range(64):
        sc = fire_dw_scores[i]
        first_tile = min(w0_slice, key=lambda t, s=sc: (-float(s[t]), t))
        rest = sorted((t for t in range(256) if t != first_tile), key=lambda t, s=sc: (-float(s[t]), t))
        fire_dw_preempt_orders.append([first_tile] + rest)

    # Phase 2 & Phase 3 physical reference batches
    p2_doc = json.loads(PHASE2_JSON.read_text()) if PHASE2_JSON.is_file() else None
    p3_doc = None
    if PHASE3_JSON.is_file():
        p3_doc = json.loads(PHASE3_JSON.read_text())
    elif PHASE3_CKPT_DIR.is_dir():
        batches = {}
        for cp in sorted(PHASE3_CKPT_DIR.glob('*.json')):
            obj = json.loads(cp.read_text())
            if 'result' in obj and 'batch_id' in obj['result']:
                batches[obj['result']['batch_id']] = obj['result']
        if batches:
            p3_doc = dict(batches=batches)

    return dict(
        artifacts=artifacts,
        s23_dir=s23_dir,
        s3_sup_dir=s3_sup_dir,
        fire_imgs=fire_imgs,
        fire_tiles_u8=fire_tiles_u8,
        fire_meta=fire_meta,
        fire_dw_scores=fire_dw_scores,
        fire_dw_preempt_orders=fire_dw_preempt_orders,
        fire_x86_ns=fire_x86_ns,
        obs_imgs=obs_imgs,
        obs_tiles_u8=obs_tiles_u8,
        obs_meta=obs_meta,
        obs_dw_scores=obs_dw_scores,
        obs_x86_ns=obs_x86_ns,
        traces=traces,
        trace_paths=trace_paths,
        models=models,
        fire_teacher_pt=ms_dir / 'teacher.pt',
        obs_adapter_pt=artifacts / 'obstacle-receiver-repair-20261023/anytime-s2420.pt',
        p2_doc=p2_doc,
        p3_doc=p3_doc,
    )


# ---------------------------------------------------------------------------
# Dual-Task Real RTX 4090 D Evaluator (Task 1 Fire + Task 2 Obstacle)
# ---------------------------------------------------------------------------

class DualTaskGpuEvaluator:
    """Real RTX 4090 D evaluator supporting Task 1 (3ch) & Task 2 (4ch MaskAdapter) with per-batch checks."""

    def __init__(self, fire_pt: Path, obs_pt: Path):
        import inspect
        import numpy as np
        import torch

        self.np = np
        self.torch = torch
        self._raw_predict = {}
        self._models = {}
        for task, path in [(1, fire_pt), (2, obs_pt)]:
            fn = checkpoint_predictor(task, str(path), device='cuda:0')
            orig = inspect.unwrap(fn)
            mod = next(c.cell_contents for c in orig.__closure__ if isinstance(c.cell_contents, torch.nn.Module))
            self._raw_predict[task] = fn
            self._models[task] = mod

        self.cache = {}
        self.uncached_calls = 0
        self.cache_hits = 0
        self._images_gpu = {}
        self._tag_task = {}
        self.batch_audit = {
            1: dict(checked_batches=0, max_abs_error=0.0, single_fallback_batches=0, near_threshold_rechecks=0),
            2: dict(checked_batches=0, max_abs_error=0.0, single_fallback_batches=0, near_threshold_rechecks=0),
        }
        self.gpu_infer_ns = self._warmup_and_time()

    def _warmup_and_time(self) -> int:
        np = self.np
        dummy = np.zeros((3, 256, 256), dtype=np.float32)
        for _ in range(25):
            _ = self._raw_predict[1](dummy, {})
        times = []
        for _ in range(100):
            t0 = time.monotonic_ns()
            _ = self._raw_predict[1](dummy, {})
            t1 = time.monotonic_ns()
            times.append(t1 - t0)
        times.sort()
        self.timing_stats = dict(p10_ms=times[10] / 1e6, median_ms=times[50] / 1e6, p90_ms=times[90] / 1e6)
        return int(times[50])

    def register_images(self, tag: str, task: int, images_u8):
        np = self.np
        arr = np.ascontiguousarray(images_u8.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        self._images_gpu[tag] = self.torch.from_numpy(arr).to('cuda:0')
        self._tag_task[tag] = task

    def eval_masks_batch(self, tag: str, pairs: list, batch_size: int = 256) -> list:
        np = self.np
        torch = self.torch
        task = self._tag_task[tag]
        pending = {}
        for img_idx, mask256 in pairs:
            key = (tag, img_idx, mask256)
            if key in self.cache:
                self.cache_hits += 1
            elif key not in pending:
                pending[key] = (img_idx, mask256)

        items = list(pending.items())
        audit = self.batch_audit[task]
        fn_raw = self._raw_predict[task]
        mod = self._models[task]

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            raw_bytes = b''.join(int(m).to_bytes(32, 'little') for _, (_, m) in chunk)
            bits16 = (
                np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8), bitorder='little')
                .reshape(len(chunk), 1, 16, 16)
                .astype(np.float32)
            )
            with torch.inference_mode():
                idx_t = torch.tensor([i for _, (i, _) in chunk], device='cuda:0', dtype=torch.long)
                mask_gpu = (
                    torch.from_numpy(bits16)
                    .to('cuda:0')
                    .repeat_interleave(16, dim=2)
                    .repeat_interleave(16, dim=3)
                )
                rgb_gpu = self._images_gpu[tag][idx_t] * mask_gpu
                inp_gpu = rgb_gpu if task == 1 else torch.cat((rgb_gpu, mask_gpu), dim=1)
                if len(chunk) == 1:
                    ch0 = inp_gpu[0].cpu().numpy()
                    ref0 = float(fn_raw(ch0, {}))
                    require(math.isfinite(ref0) and 0.0 <= ref0 <= 1.0, 'Invalid single GPU probability')
                    self.cache[chunk[0][0]] = ref0
                    self.uncached_calls += 1
                    continue
                out = mod(inp_gpu)
                out = out[1] if isinstance(out, tuple) else out
                probs = out.softmax(1)[:, 1].cpu().numpy()

            require(np.isfinite(probs).all() and ((probs >= 0.0) & (probs <= 1.0)).all(), 'Invalid GPU probabilities')
            ch0 = inp_gpu[0].cpu().numpy()
            ref0 = float(fn_raw(ch0, {}))
            err = abs(ref0 - float(probs[0]))
            audit['checked_batches'] += 1
            if err > audit['max_abs_error']:
                audit['max_abs_error'] = err
            if err >= 5e-4 or (ref0 > ALARM_THRESHOLD) != (float(probs[0]) > ALARM_THRESHOLD):
                probs = np.asarray([float(fn_raw(inp_gpu[k].cpu().numpy(), {})) for k in range(len(chunk))], dtype=np.float64)
                audit['single_fallback_batches'] += 1
            else:
                probs = probs.astype(np.float64, copy=True)
                probs[0] = ref0
                for k in range(1, len(chunk)):
                    if abs(float(probs[k]) - ALARM_THRESHOLD) < 0.005:
                        probs[k] = float(fn_raw(inp_gpu[k].cpu().numpy(), {}))
                        audit['near_threshold_rechecks'] += 1

            for (key, _), p in zip(chunk, probs):
                self.cache[key] = float(p)
            self.uncached_calls += len(chunk)

        return [self.cache[(tag, img_idx, mask256)] for img_idx, mask256 in pairs]

    def eval_mask(self, tag: str, img_idx: int, mask256: int) -> float:
        key = (tag, img_idx, mask256)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        return self.eval_masks_batch(tag, [(img_idx, mask256)])[0]


def prefetch_single_frame_orders(data, gpu: DualTaskGpuEvaluator):
    """Prefetch cumulative 256-step prefix masks for all single-frame policies across both tasks."""
    log_msg('Prefetching dual-task prefix masks (Fire 64x256 + Obstacle 62x256 across 3 orders) in batch=256...')
    w0_slice = W0_ORDER[:16]
    w0_set = set(w0_slice)
    fifo_order = list(w0_slice) + [t for t in range(256) if t not in w0_set]

    for tag, scores, n_imgs in [
        ('fire_test', data['fire_dw_scores'], len(data['fire_imgs'])),
        ('obs_test', data['obs_dw_scores'], len(data['obs_imgs'])),
    ]:
        pairs_set = set()
        pairs = []
        for i in range(n_imgs):
            sc = scores[i]
            first_tile = min(w0_slice, key=lambda t, s=sc: (-float(s[t]), t))
            rest_pre = sorted((t for t in range(256) if t != first_tile), key=lambda t, s=sc: (-float(s[t]), t))
            pre_order = [first_tile] + rest_pre
            pure_order = sorted(range(256), key=lambda t, s=sc: (-float(s[t]), t))
            for order in (pre_order, fifo_order, pure_order):
                m = 0
                for t in order:
                    m |= (1 << t)
                    key = (i, m)
                    if key not in pairs_set:
                        pairs_set.add(key)
                        pairs.append(key)
        _ = gpu.eval_masks_batch(tag, pairs, batch_size=256)
    log_msg(f'Prefetch complete (cache entries={len(gpu.cache)}, uncached={gpu.uncached_calls}).')


# ---------------------------------------------------------------------------
# Module A1: Physical Archive M3 Ledger & 5-Fold Selector Cross-Validation
# ---------------------------------------------------------------------------

def run_a1_archive_and_selector_audit(data):
    import numpy as np
    log_msg('A1: Auditing archived M3 wire/retx ledger and 5-fold cross-fitted selector...')
    csv_path = data['s23_dir'] / 'analysis/all-frames.csv'
    require(csv_path.is_file(), f'Missing archived CSV: {csv_path}')

    rows_all = list(csv.DictReader(csv_path.open()))
    # 1. M3 physical TX / Retx / Wire-Byte Ledger
    m3_groups = collections.defaultdict(list)
    for r in rows_all:
        if r['module'] != 'M3':
            continue
        m3_groups[(r['service'], int(r['percent']), r['method'])].append(r)

    m3_ledger = []
    for (svc, pct, meth), grp in sorted(m3_groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        parsed = []
        for r in grp:
            alarm = (r['alarm'] == 'True')
            w_ms = float(r['warning_ms']) if alarm and r['warning_ms'] not in ('', 'None', 'null') else None
            ranks = int(r['transmitted_ranks']) if r.get('transmitted_ranks') not in (None, '', 'None') else int(r['tiles'])
            atts = int(r['attempts']) if r.get('attempts') not in (None, '', 'None') else ranks
            deliv = int(r['deliveries']) if r.get('deliveries') not in (None, '', 'None') else ranks
            parsed.append(dict(
                cluster=r['cluster'],
                label=int(r['label']),
                alarm=alarm,
                warning_ms=w_ms,
                completion_ms=float(r['completion_ms']),
                transmitted_ranks=ranks,
                attempts=atts,
                retx=atts - ranks,
                deliveries=deliv,
                bytes_tx=atts * DATA_WIRE_BYTES,
            ))
        st = summarize_rows(parsed)
        pos = [x for x in parsed if x['label'] == 1]
        st['all_ranks_mean'] = float(np.mean([x['transmitted_ranks'] for x in parsed]))
        st['pos_ranks_mean'] = float(np.mean([x['transmitted_ranks'] for x in pos]))
        st['all_attempts_mean'] = float(np.mean([x['attempts'] for x in parsed]))
        st['pos_attempts_mean'] = float(np.mean([x['attempts'] for x in pos]))
        st['all_retx_mean'] = float(np.mean([x['retx'] for x in parsed]))
        st['pos_retx_mean'] = float(np.mean([x['retx'] for x in pos]))
        st['all_deliveries_mean'] = float(np.mean([x['deliveries'] for x in parsed]))
        st['pos_deliveries_mean'] = float(np.mean([x['deliveries'] for x in pos]))
        st['wire_data_bytes_mean'] = float(np.mean([x['bytes_tx'] for x in parsed]))
        st['wire_bytes_saved_vs_full256_pct'] = float(100.0 * (1.0 - st['all_attempts_mean'] / 256.0))
        m3_ledger.append(dict(service=svc, percent=pct, method=meth, **st))

    # 2. Extract Stage-3 task-d.json 5-fold metrics if available
    task_d_path = data['s3_sup_dir'] / 'task-d.json'
    task_d_extract = None
    if task_d_path.is_file():
        td = json.loads(task_d_path.read_text())
        regs = []
        for reg in td.get('regimes', []):
            psm = reg.get('physical_selector_metrics', {})
            eq9 = reg.get('full_cohort_eq9', {})
            regs.append(dict(
                module=reg['module'],
                service=reg['service'],
                candidate_count=len(reg.get('candidate_pool', [])),
                top1_accuracy=psm.get('top1_accuracy'),
                mean_j20s_regret_ms=psm.get('mean_j20s_regret_to_lexicographic_oracle_ms'),
                folds_chosen=[dict(fold=f['fold'], chosen=f.get('chosen'), chosen_physical=f.get('chosen_physical'), oracle=f.get('actual_physical_oracle'), top1=f.get('top1_physical'), regret_ms=f.get('j20s_regret_to_physical_lexicographic_oracle_ms')) for f in reg.get('folds', [])],
                full_cohort_eq9=eq9,
            ))
        task_d_extract = dict(source=str(task_d_path), regimes=regs)

    # 3. Independent 5-fold source-cluster SHA-256 CV over Archived Stage-1/2 AND Expanded All-Physical pool
    archived_pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows_all:
        if r['module'] not in ('M1', 'M2', 'M4') or int(r['percent']) != 0:
            continue
        alarm = (r['alarm'] == 'True')
        w_ms = float(r['warning_ms']) if alarm and r['warning_ms'] not in ('', 'None', 'null') else None
        archived_pool[(r['module'], r['service'])][r['method']].append(dict(
            cluster=r['cluster'],
            label=int(r['label']),
            alarm=alarm,
            warning_ms=w_ms,
        ))

    # Build expanded pool = deep copy of archived_pool + newly executed physical batches from Phase 2 (B2) and Phase 3 (S4a/S4b)
    expanded_pool = collections.defaultdict(dict)
    for ms, mmap in archived_pool.items():
        for meth, rlist in mmap.items():
            expanded_pool[ms][meth] = list(rlist)

    def add_physical_batch(mod: str, svc: str, meth: str, b_rows: list):
        clean = [
            dict(
                cluster=row['cluster'],
                label=int(row['label']),
                alarm=bool(row['alarm']),
                warning_ms=float(row['warning_ms']) if row['alarm'] and row['warning_ms'] is not None else None,
            )
            for row in b_rows
        ]
        expanded_pool[(mod, svc)][meth] = clean

    if data['p2_doc']:
        p2b = data['p2_doc'].get('batches', {})
        map_p2 = [
            ('M1', '500000', 'B2-DW-INT8-Preemptive', 'B2-4-M1-500k-DW-INT8-Preemptive'),
            ('M1', '500000', 'B2-DW-INT8-Contig', 'B2-5-M1-500k-DW-INT8-Contig'),
            ('M2', 'U2-3GPP-Obstructed', 'B2-DW-INT8-Preemptive', 'B2-6-M2-U2-DW-INT8-Preemptive'),
            ('M2', 'U2-3GPP-Obstructed', 'B2-DW-INT8-Contig', 'B2-7-M2-U2-DW-INT8-Contig'),
        ]
        for mod, svc, meth, bid in map_p2:
            if bid in p2b and p2b[bid].get('rows'):
                add_physical_batch(mod, svc, meth, p2b[bid]['rows'])

    if data['p3_doc']:
        p3b = data['p3_doc'].get('batches', {})
        map_p3 = [
            ('M1', '1000000', 'P3-DW-INT8-Preemptive', 'S4a-1M-DW-INT8-Preemptive'),
            ('M1', '1000000', 'P3-DW-INT8-Contig', 'S4a-1M-DW-INT8-Contig'),
            ('M1', '2000000', 'P3-DW-INT8-Preemptive', 'S4a-2M-DW-INT8-Preemptive'),
            ('M1', '2000000', 'P3-DW-INT8-Contig', 'S4a-2M-DW-INT8-Contig'),
            ('M1', '10000000', 'P3-DW-INT8-Preemptive', 'S4a-10M-DW-INT8-Preemptive'),
            ('M1', '10000000', 'P3-DW-INT8-Contig', 'S4a-10M-DW-INT8-Contig'),
            ('M4', '500000', 'P3-DW-INT8-Preemptive', 'M4-500k-DW-INT8-Preemptive'),
            ('M4', '500000', 'P3-DW-INT8-Contig', 'M4-500k-DW-INT8-Contig'),
            ('M4', 'U2-3GPP-Obstructed', 'P3-DW-INT8-Preemptive', 'M4-U2-DW-INT8-Preemptive'),
            ('M4', 'U2-3GPP-Obstructed', 'P3-DW-INT8-Contig', 'M4-U2-DW-INT8-Contig'),
        ]
        for mod, svc, meth, bid in map_p3:
            if bid in p3b and p3b[bid].get('rows'):
                add_physical_batch(mod, svc, meth, p3b[bid]['rows'])

    def eval_5fold_cv(pool_map, name: str, method_filter=None, ceil_test_oracle: bool = False):
        regimes_out = []
        all_top1 = []
        all_regrets = []
        all_held_fpr_ok = []
        for (mod, svc), cand_dict in sorted(pool_map.items()):
            alpha_fp = (3.0 / 31.0) if mod == 'M4' else (1.0 / 32.0)
            methods = sorted(cand_dict.keys())
            if method_filter is not None:
                methods = [m for m in methods if method_filter(m)]
            if not methods:
                continue

            def test_in_budget(m_obj):
                if ceil_test_oracle:
                    return m_obj['fp'] <= int(math.ceil(alpha_fp * max(1, m_obj['negative']) - 1e-9))
                return (m_obj['fp'] / max(1, m_obj['negative'])) <= alpha_fp + 1e-9

            folds = []
            for fold in range(5):
                def is_test(row):
                    return (hash64(row['cluster']) % 5) == fold

                train_scores = []
                for meth in methods:
                    tr = [r for r in cand_dict[meth] if not is_test(r)]
                    m_tr = summarize_rows(tr)
                    require(m_tr['positive'] > 0 and m_tr['negative'] > 0, f'Empty train class {mod} {svc} {fold}')
                    in_budget = (m_tr['fp'] / m_tr['negative']) <= alpha_fp + 1e-9
                    # Lexicographic constrained selector: 1) FPR <= alpha, 2) min J20_mean, 3) method name
                    train_scores.append((0 if in_budget else 1, m_tr['j20_mean_ms'] if in_budget else m_tr['fp'], m_tr['j20_mean_ms'], meth))
                chosen = min(train_scores)[-1]

                test_metrics = {meth: summarize_rows([r for r in cand_dict[meth] if is_test(r)]) for meth in methods}
                oracle = min(
                    methods,
                    key=lambda meth: (
                        0 if test_in_budget(test_metrics[meth]) else 1,
                        test_metrics[meth]['j20_mean_ms'],
                        meth,
                    ),
                )
                ch_m = test_metrics[chosen]
                or_m = test_metrics[oracle]
                regret = float(ch_m['j20_mean_ms'] - or_m['j20_mean_ms'])
                held_fpr_ok = test_in_budget(ch_m)
                top1 = (chosen == oracle)
                folds.append(dict(
                    fold=fold,
                    chosen=chosen,
                    oracle=oracle,
                    top1=top1,
                    chosen_test_j20_ms=ch_m['j20_mean_ms'],
                    oracle_test_j20_ms=or_m['j20_mean_ms'],
                    regret_ms=regret,
                    chosen_test_fpr=ch_m['fpr'],
                    held_fpr_ok=held_fpr_ok,
                ))
                all_top1.append(int(top1))
                all_regrets.append(regret)
                all_held_fpr_ok.append(int(held_fpr_ok))

            regimes_out.append(dict(
                module=mod,
                service=svc,
                candidate_count=len(methods),
                alpha_fp=alpha_fp,
                top1_accuracy=float(sum(f['top1'] for f in folds) / 5.0),
                mean_regret_ms=float(sum(f['regret_ms'] for f in folds) / 5.0),
                max_regret_ms=float(max(f['regret_ms'] for f in folds)),
                held_fpr_compliance=float(sum(f['held_fpr_ok'] for f in folds) / 5.0),
                folds=folds,
            ))

        return dict(
            pool_name=name,
            regime_count=len(regimes_out),
            total_folds=len(all_top1),
            aggregate_top1_accuracy=float(sum(all_top1) / len(all_top1)) if all_top1 else None,
            aggregate_mean_regret_ms=float(sum(all_regrets) / len(all_regrets)) if all_regrets else None,
            aggregate_median_regret_ms=float(statistics.median(all_regrets)) if all_regrets else None,
            aggregate_max_regret_ms=float(max(all_regrets)) if all_regrets else None,
            aggregate_held_fpr_compliance=float(sum(all_held_fpr_ok) / len(all_held_fpr_ok)) if all_held_fpr_ok else None,
            regimes=regimes_out,
        )

    cv_archived = eval_5fold_cv(archived_pool, 'archived_stage12_physical')
    cv_expanded = eval_5fold_cv(expanded_pool, 'expanded_stage12_plus_phase2_phase3_physical')
    cv_neural_expanded = eval_5fold_cv(
        expanded_pool,
        'neural_family_expanded',
        method_filter=lambda m: any(k in m for k in ('FP32', 'INT8', 'BNN', 'DW')),
    )
    cv_ceil_oracle_expanded = eval_5fold_cv(
        expanded_pool,
        'expanded_ceil_test_oracle',
        ceil_test_oracle=True,
    )

    return dict(
        m3_physical_ledger=m3_ledger,
        stage3_task_d_extract=task_d_extract,
        selector_cv_archived=cv_archived,
        selector_cv_expanded=cv_expanded,
        selector_cv_neural_expanded=cv_neural_expanded,
        selector_cv_ceil_oracle_expanded=cv_ceil_oracle_expanded,
        cohort_degrees_of_freedom=dict(fire_unique_clusters=64, obstacle_unique_clusters=62, m6_episodes=16),
    )


# ---------------------------------------------------------------------------
# Module B3: Real Host Shallow-Buffer Pacing Benchmark (C + UDP + RTX 4090 D)
# ---------------------------------------------------------------------------

CFS_HOG_C = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static _Atomic int stop_flag = 0;
static void on_sig(int s) { (void)s; stop_flag = 1; }

struct hog_arg { int cpu; uint64_t seed; };

static void *hog_fn(void *arg) {
    struct hog_arg *ha = (struct hog_arg *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(ha->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);

    float buf[16384];
    for (int i = 0; i < 16384; i++) buf[i] = (float)((i + ha->seed) & 255) * 0.0039f;
    volatile float sink = 0.0f;
    uint32_t idx = 0;
    while (!atomic_load_explicit(&stop_flag, memory_order_relaxed)) {
        float acc = 0.0f;
        for (int k = 0; k < 256; k++) {
            float a = buf[(idx + k) & 16383];
            float b = buf[(idx * 7 + k) & 16383];
            acc += a * b + 0.01f * a;
        }
        buf[idx & 16383] = acc * 0.001f;
        sink = acc;
        idx += 17;
    }
    (void)sink;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);
    int n_threads = atoi(argv[1]);
    int n_cpus = argc - 2;
    pthread_t *th = calloc((size_t)n_threads, sizeof(pthread_t));
    struct hog_arg *args = calloc((size_t)n_threads, sizeof(struct hog_arg));
    for (int i = 0; i < n_threads; i++) {
        args[i].cpu = atoi(argv[2 + (i % n_cpus)]);
        args[i].seed = (uint64_t)(i + 1) * 1337ULL;
        if (pthread_create(&th[i], NULL, hog_fn, &args[i]) != 0) return 2;
    }
    for (int i = 0; i < n_threads; i++) pthread_join(th[i], NULL);
    free(th);
    free(args);
    return 0;
}
"""

WIRE_SHAPER_C = r"""
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "r_socket_wire_v2.h"
#include "tilenic_trace_service.h"

struct __attribute__((packed)) shaper_fwd_hdr {
    uint64_t scheduled_tx_ns;
    uint64_t origin_ns;
    uint64_t phase_ns;
    uint64_t due_slot_ns;
    uint32_t wire_bytes;
};

struct queued_pkt {
    uint64_t seq;
    uint64_t recv_ns;
    uint64_t scheduled_tx_ns;
    uint64_t origin_ns;
    uint64_t phase_ns;
    uint64_t due_slot_ns;
    uint32_t wire_bytes;
    uint32_t pkt_len;
    uint8_t data[TN2_DATAGRAM_MAX];
};

static struct queued_pkt qbuf[4096];
static unsigned qlen = 0;

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static void fail(const char *m) {
    fprintf(stderr, "SHAPER FATAL: %s (errno=%d)\n", m, errno);
    exit(2);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = -1;
    uint16_t recv_port = 0;
    const char *trace_path = NULL;
    uint64_t static_rate = 0;
    const char *out_json = NULL;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--cpu")) cpu = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--recv-port")) recv_port = (uint16_t)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--trace")) trace_path = argv[i + 1];
        else if (!strcmp(argv[i], "--rate")) static_rate = strtoull(argv[i + 1], NULL, 10);
        else if (!strcmp(argv[i], "--out-json")) out_json = argv[i + 1];
    }
    if (!recv_port || (!trace_path && !static_rate) || !out_json) fail("bad args");

    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }

    struct tn_trace trace;
    uint64_t *rates = NULL;
    memset(&trace, 0, sizeof(trace));
    if (trace_path && strcmp(trace_path, "-") != 0) {
        FILE *f = fopen(trace_path, "r");
        if (!f) fail("trace open");
        unsigned n = 0;
        uint64_t bin = 0;
        if (fscanf(f, "TNTRACE2 %u %" SCNu64, &n, &bin) != 2 || !n || !bin) fail("trace hdr");
        rates = calloc(n, sizeof(uint64_t));
        for (unsigned i = 0; i < n; i++) if (fscanf(f, "%" SCNu64, &rates[i]) != 1) fail("trace rate");
        fclose(f);
        trace.bps = rates;
        trace.bins = n;
        trace.bin_ns = bin;
    } else {
        rates = malloc(sizeof(uint64_t));
        *rates = static_rate;
        trace.bps = rates;
        trace.bins = 1;
        trace.bin_ns = 300000000000ULL;
    }

    int fd_sender = socket(AF_INET, SOCK_DGRAM, 0);
    int fd_rx = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_sender < 0 || fd_rx < 0) fail("socket");
    int buf_sz = 8 * 1024 * 1024;
    setsockopt(fd_sender, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd_sender, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd_rx, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd_rx, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));

    struct sockaddr_in sa_sender = {0}, sa_rx = {0}, peer_recv = {0}, peer_sender = {0};
    sa_sender.sin_family = AF_INET;
    sa_sender.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa_sender.sin_port = 0;
    sa_rx.sin_family = AF_INET;
    sa_rx.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa_rx.sin_port = 0;
    if (bind(fd_sender, (struct sockaddr *)&sa_sender, sizeof(sa_sender))) fail("bind sender");
    if (bind(fd_rx, (struct sockaddr *)&sa_rx, sizeof(sa_rx))) fail("bind rx");
    fcntl(fd_sender, F_SETFL, O_NONBLOCK);
    fcntl(fd_rx, F_SETFL, O_NONBLOCK);

    socklen_t slen = sizeof(sa_sender);
    getsockname(fd_sender, (struct sockaddr *)&sa_sender, &slen);
    slen = sizeof(sa_rx);
    getsockname(fd_rx, (struct sockaddr *)&sa_rx, &slen);

    peer_recv.sin_family = AF_INET;
    peer_recv.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    peer_recv.sin_port = htons(recv_port);

    printf("{\"ready\":true,\"sender_port\":%u,\"rx_port\":%u}\n",
           ntohs(sa_sender.sin_port), ntohs(sa_rx.sin_port));

    int has_sender = 0;
    int active_tx = 0;
    struct queued_pkt inflight;
    memset(&inflight, 0, sizeof(inflight));
    uint64_t inflight_end_ns = 0;
    uint64_t wire_free_ns = 0;
    uint64_t seq_ctr = 0;
    uint64_t data_pkts = 0;
    uint64_t ctrl_pkts = 0;
    uint64_t wire_busy_data_ns = 0;
    uint64_t frame_active_span_ns = 0;
    uint32_t cur_frame = UINT32_MAX;
    uint64_t frame_first_start_ns = 0;
    uint64_t frame_last_end_ns = 0;
    int quit = 0;

    while (!quit) {
        /* 1. Drain sender side (new DATA/END or QUIT) */
        for (int b = 0; b < 128; b++) {
            uint8_t raw[sizeof(struct shaper_fwd_hdr) + TN2_DATAGRAM_MAX];
            struct sockaddr_in src;
            socklen_t srclen = sizeof(src);
            ssize_t n = recvfrom(fd_sender, raw, sizeof(raw), 0, (struct sockaddr *)&src, &srclen);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                fail("recvfrom sender");
            }
            if (n == 4 && memcmp(raw, "QUIT", 4) == 0) {
                quit = 1;
                break;
            }
            if (!has_sender) {
                peer_sender = src;
                has_sender = 1;
            }
            if (n == 3 && memcmp(raw, "REG", 3) == 0) {
                peer_sender = src;
                has_sender = 1;
                continue;
            }
            if ((size_t)n <= sizeof(struct shaper_fwd_hdr)) continue;
            if (qlen >= 4096) fail("shaper qbuf overflow");
            struct shaper_fwd_hdr fh;
            memcpy(&fh, raw, sizeof(fh));
            struct queued_pkt *qp = &qbuf[qlen++];
            qp->seq = seq_ctr++;
            qp->recv_ns = mono_ns();
            qp->scheduled_tx_ns = fh.scheduled_tx_ns;
            qp->origin_ns = fh.origin_ns;
            qp->phase_ns = fh.phase_ns;
            qp->due_slot_ns = fh.due_slot_ns;
            qp->wire_bytes = fh.wire_bytes;
            qp->pkt_len = (uint32_t)((size_t)n - sizeof(fh));
            memcpy(qp->data, raw + sizeof(fh), qp->pkt_len);
        }

        /* 2. Forward reverse STOP / END_ACK immediately from receiver to host sender */
        for (int b = 0; b < 64; b++) {
            uint8_t raw[TN2_DATAGRAM_MAX];
            struct sockaddr_in src;
            socklen_t srclen = sizeof(src);
            ssize_t n = recvfrom(fd_rx, raw, sizeof(raw), 0, (struct sockaddr *)&src, &srclen);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                fail("recvfrom rx");
            }
            if (has_sender) {
                if (sendto(fd_sender, raw, (size_t)n, 0, (struct sockaddr *)&peer_sender, sizeof(peer_sender)) != n)
                    fail("fwd reverse");
            }
        }

        /* 3. Emit inflight packet once its wire deadline is reached */
        uint64_t now = mono_ns();
        if (active_tx && now >= inflight_end_ns) {
            if (sendto(fd_rx, inflight.data, inflight.pkt_len, 0, (struct sockaddr *)&peer_recv, sizeof(peer_recv)) != (ssize_t)inflight.pkt_len)
                fail("sendto recv");
            const struct tn2_header *th = (const struct tn2_header *)inflight.data;
            if (th->kind == TN2_DATA) {
                data_pkts++;
                frame_last_end_ns = inflight_end_ns;
            } else {
                ctrl_pkts++;
                if (frame_first_start_ns && frame_last_end_ns > frame_first_start_ns) {
                    frame_active_span_ns += (frame_last_end_ns - frame_first_start_ns);
                }
                frame_first_start_ns = 0;
                frame_last_end_ns = 0;
                cur_frame = UINT32_MAX;
            }
            wire_free_ns = inflight_end_ns;
            active_tx = 0;
        }

        /* 4. Start next queued packet if wire is free */
        if (!active_tx && qlen > 0) {
            /* Pick smallest scheduled_tx_ns (or earliest seq for 0) */
            unsigned best_i = 0;
            uint64_t best_sched = qbuf[0].scheduled_tx_ns;
            for (unsigned i = 1; i < qlen; i++) {
                if (qbuf[i].scheduled_tx_ns < best_sched ||
                    (qbuf[i].scheduled_tx_ns == best_sched && qbuf[i].seq < qbuf[best_i].seq)) {
                    best_i = i;
                    best_sched = qbuf[i].scheduled_tx_ns;
                }
            }
            uint64_t ready_ns = qbuf[best_i].recv_ns;
            if (qbuf[best_i].scheduled_tx_ns > ready_ns) ready_ns = qbuf[best_i].scheduled_tx_ns;
            if (wire_free_ns > ready_ns) ready_ns = wire_free_ns;

            if (now >= ready_ns) {
                inflight = qbuf[best_i];
                for (unsigned i = best_i + 1; i < qlen; i++) qbuf[i - 1] = qbuf[i];
                qlen--;
                uint64_t start_ns = (now > ready_ns) ? now : ready_ns;
                if (inflight.origin_ns > start_ns) inflight.origin_ns = start_ns;
                uint64_t rel_start = start_ns - inflight.origin_ns;
                trace.phase_ns = inflight.phase_ns;
                uint64_t rel_end = 0;
                if (tn_trace_deadline(&trace, rel_start, (uint64_t)inflight.wire_bytes * 8ULL, &rel_end) != 0)
                    fail("trace deadline");
                inflight_end_ns = inflight.origin_ns + rel_end;
                const struct tn2_header *th = (const struct tn2_header *)inflight.data;
                if (th->kind == TN2_DATA) {
                    uint32_t fnum = ntohl(th->frame);
                    if (fnum != cur_frame) {
                        cur_frame = fnum;
                        frame_first_start_ns = start_ns;
                    }
                    wire_busy_data_ns += (inflight_end_ns - start_ns);
                }
                active_tx = 1;
            }
        }

        if (!active_tx && qlen == 0 && !quit) {
            struct timespec req = {0, 20000}; /* 20 us idle poll */
            nanosleep(&req, NULL);
        }
    }

    if (frame_first_start_ns && frame_last_end_ns > frame_first_start_ns) {
        frame_active_span_ns += (frame_last_end_ns - frame_first_start_ns);
    }

    double util = (frame_active_span_ns > 0) ? ((double)wire_busy_data_ns / (double)frame_active_span_ns) : 0.0;
    double goodput_mbps = (frame_active_span_ns > 0)
        ? ((double)data_pkts * 866.0 * 8.0 * 1e3 / (double)frame_active_span_ns) : 0.0;

    FILE *fo = fopen(out_json, "w");
    if (!fo) fail("open out_json");
    fprintf(fo,
        "{\"data_pkts\":%" PRIu64 ",\"ctrl_pkts\":%" PRIu64 ","
        "\"wire_busy_data_ns\":%" PRIu64 ",\"frame_active_span_ns\":%" PRIu64 ","
        "\"wire_utilization\":%.6f,\"effective_goodput_mbps\":%.6f}\n",
        data_pkts, ctrl_pkts, wire_busy_data_ns, frame_active_span_ns, util, goodput_mbps);
    fclose(fo);

    close(fd_sender);
    close(fd_rx);
    free(rates);
    return 0;
}
"""

HOST_SENDER_C = r"""
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "r_socket_wire_v2.h"
#include "scorer_family.h"
#include "tilenic_schedule.h"
#include "tilenic_trace_service.h"

struct __attribute__((packed)) shaper_fwd_hdr {
    uint64_t scheduled_tx_ns;
    uint64_t origin_ns;
    uint64_t phase_ns;
    uint64_t due_slot_ns;
    uint32_t wire_bytes;
};

struct __attribute__((packed)) start_trigger {
    uint32_t frame;
    uint64_t submitted_ns;
};

struct case_spec {
    uint32_t run, session, frame;
    unsigned task, mode, policy, episode;
    uint64_t phase_ns;
};

struct score_job {
    unsigned tile;
    float score;
    uint64_t cpu_ns;
};

static struct family_model g_model;
static uint8_t *g_all_rgb = NULL;
static uint32_t g_n_frames = 0;
static int g_worker_cpu = -1;

/* Single-frame SPSC lock-free ring (cap 256) */
static struct score_job g_jobs[256];
static struct score_job * volatile g_sub_ring[512];
static _Atomic unsigned g_sub_head = 0, g_sub_tail = 0;
static struct score_job * volatile g_done_ring[512];
static _Atomic unsigned g_done_head = 0, g_done_tail = 0;
static const uint8_t * volatile g_cur_rgb = NULL;
static _Atomic int g_stop_worker = 0;
static _Atomic uint64_t g_worker_cpu_total_ns = 0;
static pthread_mutex_t g_w_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_w_cv = PTHREAD_COND_INITIALIZER;

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static uint64_t thread_cpu_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static void fail(const char *m) {
    fprintf(stderr, "SENDER FATAL: %s (errno=%d)\n", m, errno);
    exit(2);
}

static void *worker_fn(void *unused) {
    (void)unused;
    if (g_worker_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(g_worker_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    while (!atomic_load_explicit(&g_stop_worker, memory_order_relaxed)) {
        unsigned t = atomic_load_explicit(&g_sub_tail, memory_order_relaxed);
        unsigned h = atomic_load_explicit(&g_sub_head, memory_order_acquire);
        if (t == h) {
            pthread_mutex_lock(&g_w_mtx);
            while (atomic_load_explicit(&g_sub_tail, memory_order_relaxed) ==
                   atomic_load_explicit(&g_sub_head, memory_order_acquire) &&
                   !atomic_load_explicit(&g_stop_worker, memory_order_relaxed)) {
                pthread_cond_wait(&g_w_cv, &g_w_mtx);
            }
            pthread_mutex_unlock(&g_w_mtx);
            continue;
        }
        struct score_job *j = g_sub_ring[t & 511u];
        atomic_store_explicit(&g_sub_tail, t + 1u, memory_order_release);

        uint64_t c0 = thread_cpu_ns();
        j->score = family_score(&g_model, g_cur_rgb + (size_t)j->tile * 768u, j->tile);
        uint64_t dc = thread_cpu_ns() - c0;
        j->cpu_ns = dc;
        atomic_fetch_add_explicit(&g_worker_cpu_total_ns, dc, memory_order_relaxed);

        unsigned dh = atomic_load_explicit(&g_done_head, memory_order_relaxed);
        g_done_ring[dh & 511u] = j;
        atomic_store_explicit(&g_done_head, dh + 1u, memory_order_release);
    }
    return NULL;
}

static void submit_job(struct score_job *j) {
    unsigned h = atomic_load_explicit(&g_sub_head, memory_order_relaxed);
    g_sub_ring[h & 511u] = j;
    atomic_store_explicit(&g_sub_head, h + 1u, memory_order_release);
}

static struct score_job *take_done(void) {
    unsigned t = atomic_load_explicit(&g_done_tail, memory_order_relaxed);
    unsigned h = atomic_load_explicit(&g_done_head, memory_order_acquire);
    if (t == h) return NULL;
    struct score_job *j = g_done_ring[t & 511u];
    atomic_store_explicit(&g_done_tail, t + 1u, memory_order_release);
    return j;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void send_to_shaper(int fd, const struct sockaddr_in *peer, uint64_t scheduled_tx_ns,
                           uint64_t origin_ns, uint64_t phase_ns, uint64_t due_slot_ns,
                           uint32_t wire_bytes, const void *pkt, uint32_t pkt_len) {
    uint8_t buf[sizeof(struct shaper_fwd_hdr) + TN2_DATAGRAM_MAX];
    struct shaper_fwd_hdr fh;
    fh.scheduled_tx_ns = scheduled_tx_ns;
    fh.origin_ns = origin_ns;
    fh.phase_ns = phase_ns;
    fh.due_slot_ns = due_slot_ns;
    fh.wire_bytes = wire_bytes;
    memcpy(buf, &fh, sizeof(fh));
    memcpy(buf + sizeof(fh), pkt, pkt_len);
    size_t tot = sizeof(fh) + pkt_len;
    if (sendto(fd, buf, tot, 0, (const struct sockaddr *)peer, sizeof(*peer)) != (ssize_t)tot)
        fail("sendto shaper");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *frames_bin = NULL, *cases_txt = NULL, *model_path = NULL;
    const char *trace_path = NULL, *mode_str = NULL, *out_json = NULL;
    uint64_t static_rate = 0, lookahead_ns = 0;
    uint16_t shaper_port = 0;
    int coord_cpu = -1, worker_cpu = -1;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--frames-bin")) frames_bin = argv[i + 1];
        else if (!strcmp(argv[i], "--cases-txt")) cases_txt = argv[i + 1];
        else if (!strcmp(argv[i], "--model")) model_path = argv[i + 1];
        else if (!strcmp(argv[i], "--trace")) trace_path = argv[i + 1];
        else if (!strcmp(argv[i], "--rate")) static_rate = strtoull(argv[i + 1], NULL, 10);
        else if (!strcmp(argv[i], "--shaper-port")) shaper_port = (uint16_t)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--mode")) mode_str = argv[i + 1];
        else if (!strcmp(argv[i], "--lookahead-ns")) lookahead_ns = strtoull(argv[i + 1], NULL, 10);
        else if (!strcmp(argv[i], "--coord-cpu")) coord_cpu = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--worker-cpu")) worker_cpu = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--out-json")) out_json = argv[i + 1];
    }
    if (!frames_bin || !cases_txt || !model_path || !shaper_port || !mode_str || !out_json)
        fail("bad sender args");

    if (coord_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(coord_cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
    g_worker_cpu = worker_cpu;

    int mode_code = -1;
    if (!strcmp(mode_str, "spin")) mode_code = 0;
    else if (!strcmp(mode_str, "sleep")) mode_code = 1;
    else if (!strcmp(mode_str, "etf")) mode_code = 2;
    else if (!strcmp(mode_str, "bulk")) mode_code = 3;
    else fail("unknown mode");

    if (family_load(&g_model, model_path) != 0) fail("family_load");

    struct case_spec specs[64];
    FILE *fc = fopen(cases_txt, "r");
    if (!fc) fail("open cases_txt");
    char line[256];
    while (fgets(line, sizeof(line), fc)) {
        if (g_n_frames >= 64) fail("too many cases");
        struct case_spec *c = &specs[g_n_frames];
        if (sscanf(line, "%u %u %u %u %u %u %u %" SCNu64,
                   &c->run, &c->session, &c->frame, &c->task,
                   &c->mode, &c->policy, &c->episode, &c->phase_ns) != 8) fail("parse case");
        g_n_frames++;
    }
    fclose(fc);

    size_t rgb_bytes = (size_t)g_n_frames * 256u * 768u;
    g_all_rgb = malloc(rgb_bytes);
    if (!g_all_rgb) fail("malloc rgb");
    FILE *fr = fopen(frames_bin, "rb");
    if (!fr || fread(g_all_rgb, 1, rgb_bytes, fr) != rgb_bytes) fail("read frames.bin");
    fclose(fr);

    struct tn_trace trace;
    uint64_t *rates = NULL;
    memset(&trace, 0, sizeof(trace));
    if (trace_path && strcmp(trace_path, "-") != 0) {
        FILE *ft = fopen(trace_path, "r");
        if (!ft) fail("open trace");
        unsigned n = 0;
        uint64_t bin = 0;
        if (fscanf(ft, "TNTRACE2 %u %" SCNu64, &n, &bin) != 2 || !n || !bin) fail("trace hdr");
        rates = calloc(n, sizeof(uint64_t));
        for (unsigned i = 0; i < n; i++) if (fscanf(ft, "%" SCNu64, &rates[i]) != 1) fail("trace r");
        fclose(ft);
        trace.bps = rates;
        trace.bins = n;
        trace.bin_ns = bin;
    } else {
        rates = malloc(sizeof(uint64_t));
        *rates = static_rate;
        trace.bps = rates;
        trace.bins = 1;
        trace.bin_ns = 300000000000ULL;
    }

    int fd_ctrl = socket(AF_INET, SOCK_DGRAM, 0);
    int fd_net = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ctrl < 0 || fd_net < 0) fail("socket");
    int buf_sz = 8 * 1024 * 1024;
    setsockopt(fd_net, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd_net, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));

    struct sockaddr_in sa_ctrl = {0}, sa_net = {0}, shaper_addr = {0};
    sa_ctrl.sin_family = AF_INET;
    sa_ctrl.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa_net.sin_family = AF_INET;
    sa_net.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(fd_ctrl, (struct sockaddr *)&sa_ctrl, sizeof(sa_ctrl))) fail("bind ctrl");
    if (bind(fd_net, (struct sockaddr *)&sa_net, sizeof(sa_net))) fail("bind net");
    fcntl(fd_net, F_SETFL, O_NONBLOCK);

    socklen_t sl = sizeof(sa_ctrl);
    getsockname(fd_ctrl, (struct sockaddr *)&sa_ctrl, &sl);
    shaper_addr.sin_family = AF_INET;
    shaper_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    shaper_addr.sin_port = htons(shaper_port);
    sendto(fd_net, "REG", 3, 0, (struct sockaddr *)&shaper_addr, sizeof(shaper_addr));

    pthread_t wth;
    if (pthread_create(&wth, NULL, worker_fn, NULL) != 0) fail("pthread_create");

    size_t max_jitter = (size_t)g_n_frames * 512u;
    uint64_t *jitter_samples = malloc(max_jitter * sizeof(uint64_t));
    size_t n_jitter = 0;
    uint64_t *w0_samples = malloc((size_t)g_n_frames * sizeof(uint64_t));
    uint64_t syscalls_sleep = 0;

    printf("{\"ready\":true,\"ctrl_port\":%u}\n", ntohs(sa_ctrl.sin_port));

    /* Begin clean usage window after model/image load */
    struct rusage ru_start, ru_end;
    getrusage(RUSAGE_SELF, &ru_start);
    uint64_t wcpu_start = atomic_load(&g_worker_cpu_total_ns);
    uint64_t coord_active_cpu_ns = 0;
    uint64_t wall_start = mono_ns();

    for (uint32_t fi = 0; fi < g_n_frames; fi++) {
        struct start_trigger trig;
        struct sockaddr_in ctrl_peer;
        socklen_t cplen = sizeof(ctrl_peer);
        ssize_t rn = recvfrom(fd_ctrl, &trig, sizeof(trig), 0, (struct sockaddr *)&ctrl_peer, &cplen);
        if (rn != (ssize_t)sizeof(trig) || trig.frame != specs[fi].frame) fail("trigger mismatch");

        uint64_t c_f0 = thread_cpu_ns();
        uint64_t origin_ns = trig.submitted_ns;
        const struct case_spec *sp = &specs[fi];
        trace.phase_ns = sp->phase_ns;
        g_cur_rgb = g_all_rgb + (size_t)fi * 256u * 768u;

        struct tn_schedule sched;
        if (tn_init(&sched, sp->policy, 1u) != 0) fail("tn_init");
        for (unsigned t = 0; t < 256; t++) g_jobs[t] = (struct score_job){t, 0.0f, 0ULL};

        uint8_t transmitted[32];
        memset(transmitted, 0, sizeof(transmitted));
        unsigned submitted = 0, completed = 0, stop_flag = 0, end_acked = 0;
        uint64_t w0_ready = 0;

        /* Enqueue initial scoring wave */
        while (submitted < 256) {
            submit_job(&g_jobs[sched.permutation[submitted++]]);
        }
        pthread_mutex_lock(&g_w_mtx);
        pthread_cond_signal(&g_w_cv);
        pthread_mutex_unlock(&g_w_mtx);
        /* Wait until w0 (first 16 tiles) scored so causal sending can begin */
        for (;;) {
            struct score_job *dj;
            while ((dj = take_done())) {
                if (tn_complete(&sched, dj->tile, dj->score) != 0) fail("tn_complete");
                completed++;
            }
            if (tn_choose(&sched) >= 0) break;
            sched_yield();
        }
        w0_ready = mono_ns() - origin_ns;
        w0_samples[fi] = w0_ready;

        /* In bulk mode: finish all 256 scores upfront (~0.8 ms) and burst all 256 packets */
        uint64_t next_slot_abs = origin_ns + w0_ready;

        if (mode_code == 3) { /* BULK */
            while (completed < 256) {
                struct score_job *dj;
                while ((dj = take_done())) {
                    tn_complete(&sched, dj->tile, dj->score);
                    completed++;
                }
                if (completed < 256) sched_yield();
            }
            for (unsigned rank = 0; rank < 256; rank++) {
                int tile = tn_choose(&sched);
                if (tile < 0) fail("bulk choose");
                if (tn_commit(&sched, (unsigned)tile) != 0) fail("bulk commit");
                transmitted[(unsigned)tile / 8u] |= (uint8_t)(1u << ((unsigned)tile % 8u));
                uint8_t pkt[TN2_DATAGRAM_MAX];
                struct tn2_header h = tn2_make(TN2_DATA, (uint8_t)sp->mode, (uint8_t)sp->task,
                                               sp->run, sp->session, sp->frame, (unsigned)tile,
                                               rank, 1u, sp->episode, 768u);
                memcpy(pkt, &h, 32);
                memcpy(pkt + 32, g_cur_rgb + (size_t)tile * 768u, 768u);
                send_to_shaper(fd_net, &shaper_addr, 0ULL, origin_ns, sp->phase_ns,
                               origin_ns, 866u, pkt, 800u);
            }
            /* Drain any already arrived STOP without changing sent count */
            struct tn2_end eb;
            memcpy(eb.transmitted, transmitted, 32);
            eb.data_attempts = htonl(256u);
            eb.ranks = htons(256u);
            eb.reason = htons(0u);
            uint8_t epkt[72];
            struct tn2_header eh = tn2_make(TN2_END, (uint8_t)sp->mode, (uint8_t)sp->task,
                                            sp->run, sp->session, sp->frame, 0u, 256u, 1u, sp->episode, 40u);
            memcpy(epkt, &eh, 32);
            memcpy(epkt + 32, &eb, 40);
            send_to_shaper(fd_net, &shaper_addr, 0ULL, origin_ns, sp->phase_ns,
                           origin_ns, 138u, epkt, 72u);
        } else if (mode_code == 2) { /* ETF LOOKAHEAD */
            uint64_t next_slot_rel = w0_ready;
            unsigned ref_ranks = 0;
            while (!stop_flag && ref_ranks < 256) {
                /* Drain feedback socket */
                for (;;) {
                    uint8_t fb[TN2_DATAGRAM_MAX];
                    ssize_t fn = recvfrom(fd_net, fb, sizeof(fb), 0, NULL, NULL);
                    if (fn < 0) break;
                    if (fn >= 32) {
                        const struct tn2_header *fh = (const struct tn2_header *)fb;
                        if (ntohl(fh->frame) == sp->frame && fh->kind == TN2_STOP) stop_flag = 1;
                    }
                }
                if (stop_flag) break;
                uint64_t now = mono_ns();
                uint64_t horizon_abs = now + lookahead_ns;
                while (ref_ranks < 256 && (origin_ns + next_slot_rel) <= horizon_abs) {
                    struct score_job *dj;
                    while ((dj = take_done())) {
                        tn_complete(&sched, dj->tile, dj->score);
                        completed++;
                    }
                    int tile = tn_choose(&sched);
                    if (tile < 0) break;
                    if (tn_commit(&sched, (unsigned)tile) != 0) fail("etf commit");
                    transmitted[(unsigned)tile / 8u] |= (uint8_t)(1u << ((unsigned)tile % 8u));
                    uint64_t tx_abs = origin_ns + next_slot_rel;
                    uint64_t end_rel = 0;
                    if (tn_trace_deadline(&trace, next_slot_rel, 866ULL * 8ULL, &end_rel) != 0) fail("etf dl");
                    uint8_t pkt[TN2_DATAGRAM_MAX];
                    struct tn2_header h = tn2_make(TN2_DATA, (uint8_t)sp->mode, (uint8_t)sp->task,
                                                   sp->run, sp->session, sp->frame, (unsigned)tile,
                                                   ref_ranks, 1u, sp->episode, 768u);
                    memcpy(pkt, &h, 32);
                    memcpy(pkt + 32, g_cur_rgb + (size_t)tile * 768u, 768u);
                    send_to_shaper(fd_net, &shaper_addr, tx_abs, origin_ns, sp->phase_ns,
                                   tx_abs, 866u, pkt, 800u);
                    next_slot_rel = end_rel;
                    ref_ranks++;
                }
                if (ref_ranks >= 256 || stop_flag) break;
                now = mono_ns();
                uint64_t wake_abs = (origin_ns + next_slot_rel > lookahead_ns / 2)
                    ? (origin_ns + next_slot_rel - lookahead_ns / 2) : now;
                if (completed < 256 && wake_abs > now + 300000ULL) wake_abs = now + 300000ULL;
                if (wake_abs > now) {
                    struct timespec ts;
                    ts.tv_sec = (time_t)(wake_abs / 1000000000ULL);
                    ts.tv_nsec = (long)(wake_abs % 1000000000ULL);
                    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                    syscalls_sleep++;
                    uint64_t aw = mono_ns();
                    if (n_jitter < max_jitter)
                        jitter_samples[n_jitter++] = (aw > wake_abs) ? (aw - wake_abs) : 0ULL;
                }
            }
            while (completed < 256) {
                struct score_job *dj;
                while ((dj = take_done())) { tn_complete(&sched, dj->tile, dj->score); completed++; }
                if (completed < 256) sched_yield();
            }
            uint64_t end_tx_abs = origin_ns + next_slot_rel;
            struct tn2_end eb;
            memcpy(eb.transmitted, transmitted, 32);
            eb.data_attempts = htonl(ref_ranks);
            eb.ranks = htons((uint16_t)ref_ranks);
            eb.reason = htons(stop_flag ? 1u : 0u);
            uint8_t epkt[72];
            struct tn2_header eh = tn2_make(TN2_END, (uint8_t)sp->mode, (uint8_t)sp->task,
                                            sp->run, sp->session, sp->frame, 0u, ref_ranks, 1u, sp->episode, 40u);
            memcpy(epkt, &eh, 32);
            memcpy(epkt + 32, &eb, 40);
            send_to_shaper(fd_net, &shaper_addr, end_tx_abs, origin_ns, sp->phase_ns,
                           end_tx_abs, 138u, epkt, 72u);
        } else { /* SPIN (0) or SLEEP (1) SHALLOW 1-PKT-IN-FLIGHT */
            unsigned rank = 0;
            next_slot_abs = mono_ns();
            while (rank < 256 && !stop_flag) {
                struct score_job *dj;
                while ((dj = take_done())) {
                    tn_complete(&sched, dj->tile, dj->score);
                    completed++;
                }
                for (;;) {
                    uint8_t fb[TN2_DATAGRAM_MAX];
                    ssize_t fn = recvfrom(fd_net, fb, sizeof(fb), 0, NULL, NULL);
                    if (fn < 0) break;
                    if (fn >= 32) {
                        const struct tn2_header *fh = (const struct tn2_header *)fb;
                        if (ntohl(fh->frame) == sp->frame && fh->kind == TN2_STOP) stop_flag = 1;
                    }
                }
                if (stop_flag) break;

                uint64_t now = mono_ns();
                if (now < next_slot_abs) {
                    if (mode_code == 1) { /* SLEEP */
                        struct timespec ts;
                        ts.tv_sec = (time_t)(next_slot_abs / 1000000000ULL);
                        ts.tv_nsec = (long)(next_slot_abs % 1000000000ULL);
                        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                        syscalls_sleep++;
                    } else { /* SPIN */
                        while ((now = mono_ns()) < next_slot_abs) {
                            uint8_t fb[TN2_DATAGRAM_MAX];
                            ssize_t fn = recvfrom(fd_net, fb, sizeof(fb), 0, NULL, NULL);
                            if (fn >= 32) {
                                const struct tn2_header *fh = (const struct tn2_header *)fb;
                                if (ntohl(fh->frame) == sp->frame && fh->kind == TN2_STOP) { stop_flag = 1; break; }
                            }
                            if ((dj = take_done())) {
                                tn_complete(&sched, dj->tile, dj->score);
                                completed++;
                            }
#if defined(__x86_64__)
                            __builtin_ia32_pause();
#endif
                        }
                    }
                    if (stop_flag) break;
                }
                /* Re-drain any completed scores and STOP feedback before committing */
                while ((dj = take_done())) {
                    tn_complete(&sched, dj->tile, dj->score);
                    completed++;
                }
                for (;;) {
                    uint8_t fb[TN2_DATAGRAM_MAX];
                    ssize_t fn = recvfrom(fd_net, fb, sizeof(fb), 0, NULL, NULL);
                    if (fn < 0) break;
                    if (fn >= 32) {
                        const struct tn2_header *fh = (const struct tn2_header *)fb;
                        if (ntohl(fh->frame) == sp->frame && fh->kind == TN2_STOP) stop_flag = 1;
                    }
                }
                if (stop_flag) break;

                now = mono_ns();
                if (rank > 0 && n_jitter < max_jitter) {
                    jitter_samples[n_jitter++] = (now > next_slot_abs) ? (now - next_slot_abs) : 0ULL;
                }
                int tile = tn_choose(&sched);
                if (tile < 0) {
                    sched_yield();
                    continue;
                }
                if (tn_commit(&sched, (unsigned)tile) != 0) fail("shallow commit");
                transmitted[(unsigned)tile / 8u] |= (uint8_t)(1u << ((unsigned)tile % 8u));

                uint8_t pkt[TN2_DATAGRAM_MAX];
                struct tn2_header h = tn2_make(TN2_DATA, (uint8_t)sp->mode, (uint8_t)sp->task,
                                               sp->run, sp->session, sp->frame, (unsigned)tile,
                                               rank, 1u, sp->episode, 768u);
                memcpy(pkt, &h, 32);
                memcpy(pkt + 32, g_cur_rgb + (size_t)tile * 768u, 768u);
                send_to_shaper(fd_net, &shaper_addr, 0ULL, origin_ns, sp->phase_ns,
                               next_slot_abs, 866u, pkt, 800u);

                uint64_t rel_start = (now > origin_ns) ? (now - origin_ns) : 0ULL;
                uint64_t rel_end = 0;
                if (tn_trace_deadline(&trace, rel_start, 866ULL * 8ULL, &rel_end) != 0) fail("shallow dl");
                next_slot_abs = origin_ns + rel_end;
                rank++;
            }
            while (completed < 256) {
                struct score_job *dj;
                while ((dj = take_done())) { tn_complete(&sched, dj->tile, dj->score); completed++; }
                if (completed < 256) sched_yield();
            }
            struct tn2_end eb;
            memcpy(eb.transmitted, transmitted, 32);
            eb.data_attempts = htonl(rank);
            eb.ranks = htons((uint16_t)rank);
            eb.reason = htons(stop_flag ? 1u : 0u);
            uint8_t epkt[72];
            struct tn2_header eh = tn2_make(TN2_END, (uint8_t)sp->mode, (uint8_t)sp->task,
                                            sp->run, sp->session, sp->frame, 0u, rank, 1u, sp->episode, 40u);
            memcpy(epkt, &eh, 32);
            memcpy(epkt + 32, &eb, 40);
            send_to_shaper(fd_net, &shaper_addr, next_slot_abs, origin_ns, sp->phase_ns,
                           next_slot_abs, 138u, epkt, 72u);
        }

        /* Wait for END_ACK from Stage2Receiver via shaper */
        uint64_t wait_dead = mono_ns() + 60000000000ULL;
        while (!end_acked) {
            uint8_t fb[TN2_DATAGRAM_MAX];
            ssize_t fn = recvfrom(fd_net, fb, sizeof(fb), 0, NULL, NULL);
            if (fn >= 32) {
                const struct tn2_header *fh = (const struct tn2_header *)fb;
                if (ntohl(fh->frame) == sp->frame && fh->kind == TN2_END_ACK) {
                    end_acked = 1;
                    break;
                }
                continue;
            }
            if (mono_ns() > wait_dead) fail("timeout waiting END_ACK");
            struct timespec req = {0, 100000};
            nanosleep(&req, NULL);
        }

        coord_active_cpu_ns += (thread_cpu_ns() - c_f0);
        uint32_t done_f = sp->frame;
        if (sendto(fd_ctrl, &done_f, sizeof(done_f), 0, (struct sockaddr *)&ctrl_peer, cplen) != sizeof(done_f))
            fail("reply done");
    }

    getrusage(RUSAGE_SELF, &ru_end);
    uint64_t wcpu_end = atomic_load(&g_worker_cpu_total_ns);
    uint64_t wall_end = mono_ns();

    pthread_mutex_lock(&g_w_mtx);
    atomic_store(&g_stop_worker, 1);
    pthread_cond_broadcast(&g_w_cv);
    pthread_mutex_unlock(&g_w_mtx);
    pthread_join(wth, NULL);

    double user_ms = (ru_end.ru_utime.tv_sec - ru_start.ru_utime.tv_sec) * 1e3 +
                     (ru_end.ru_utime.tv_usec - ru_start.ru_utime.tv_usec) * 1e-3;
    double sys_ms = (ru_end.ru_stime.tv_sec - ru_start.ru_stime.tv_sec) * 1e3 +
                    (ru_end.ru_stime.tv_usec - ru_start.ru_stime.tv_usec) * 1e-3;
    long nvcsw = ru_end.ru_nvcsw - ru_start.ru_nvcsw;
    long nivcsw = ru_end.ru_nivcsw - ru_start.ru_nivcsw;
    double worker_ms = (double)(wcpu_end - wcpu_start) / 1e6;
    double coord_pacer_ms = (double)coord_active_cpu_ns / 1e6;
    double wall_ms = (double)(wall_end - wall_start) / 1e6;

    double j_p50 = 0, j_p95 = 0, j_p99 = 0, j_max = 0, j_mean = 0;
    if (n_jitter > 0) {
        qsort(jitter_samples, n_jitter, sizeof(uint64_t), cmp_u64);
        double sum = 0.0;
        for (size_t i = 0; i < n_jitter; i++) sum += (double)jitter_samples[i];
        j_mean = sum / (double)n_jitter / 1e3;
        j_p50 = (double)jitter_samples[n_jitter / 2] / 1e3;
        j_p95 = (double)jitter_samples[(n_jitter * 95) / 100] / 1e3;
        j_p99 = (double)jitter_samples[(n_jitter * 99) / 100] / 1e3;
        j_max = (double)jitter_samples[n_jitter - 1] / 1e3;
    }
    qsort(w0_samples, g_n_frames, sizeof(uint64_t), cmp_u64);
    double w0_med_ms = (double)w0_samples[g_n_frames / 2] / 1e6;

    FILE *fo = fopen(out_json, "w");
    if (!fo) fail("open sender out");
    fprintf(fo,
        "{\"frames\":%u,\"wall_ms\":%.3f,\"user_cpu_ms\":%.3f,\"sys_cpu_ms\":%.3f,"
        "\"total_host_cpu_ms\":%.3f,\"worker_score_cpu_ms\":%.3f,"
        "\"pacer_and_sys_cpu_ms\":%.3f,\"coord_pacer_cpu_ms\":%.3f,\"nvcsw\":%ld,\"nivcsw\":%ld,"
        "\"sleep_syscalls\":%" PRIu64 ",\"w0_ready_med_ms\":%.4f,"
        "\"jitter_samples\":%zu,\"jitter_us\":{\"mean\":%.2f,\"p50\":%.2f,\"p95\":%.2f,\"p99\":%.2f,\"max\":%.2f}}\n",
        g_n_frames, wall_ms, user_ms, sys_ms, user_ms + sys_ms, worker_ms,
        (user_ms + sys_ms) - worker_ms, coord_pacer_ms, nvcsw, nivcsw, syscalls_sleep, w0_med_ms,
        n_jitter, j_mean, j_p50, j_p95, j_p99, j_max);
    fclose(fo);

    close(fd_ctrl);
    close(fd_net);
    free(jitter_samples);
    free(w0_samples);
    free(g_all_rgb);
    free(rates);
    family_free(&g_model);
    return 0;
}
"""


def compile_b3_binaries(work: Path):
    hog_c = work / 'tmc_cfs_hog.c'
    shaper_c = work / 'tmc_wire_shaper.c'
    sender_c = work / 'tmc_host_sender.c'
    hog_c.write_text(CFS_HOG_C)
    shaper_c.write_text(WIRE_SHAPER_C)
    sender_c.write_text(HOST_SENDER_C)

    hog_bin = work / 'tmc_cfs_hog'
    shaper_bin = work / 'tmc_wire_shaper'
    sender_bin = work / 'tmc_host_sender'

    flags = ['-O2', '-std=c11', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror', '-Wno-misleading-indentation']
    subprocess.run(['cc', *flags, str(hog_c), '-pthread', '-o', str(hog_bin)], check=True)
    subprocess.run(['cc', *flags, '-I', str(REPO_ROOT / 'src'), str(shaper_c), '-lm', '-o', str(shaper_bin)], check=True)
    subprocess.run(
        ['cc', *flags, '-I', str(REPO_ROOT / 'src'), str(sender_c), str(REPO_ROOT / 'src/scorer_family.c'), '-pthread', '-lm', '-o', str(sender_bin)],
        check=True,
    )
    return hog_bin, shaper_bin, sender_bin


def run_b3a_host_pacer_bench(data, gpu: DualTaskGpuEvaluator, topo: dict, work: Path, smoke_only: bool):
    import numpy as np
    log_msg('B3a: Compiling C host pacer / wire shaper / CFS hog & running real-socket closed loop...')
    hog_bin, shaper_bin, sender_bin = compile_b3_binaries(work)

    sender_cores = topo['sender_cores']
    shaper_core = topo['shaper_core']
    fire_imgs = data['fire_imgs']
    fire_tiles_u8 = data['fire_tiles_u8']
    fire_meta = data['fire_meta']
    predict1 = gpu._raw_predict[1]

    # Build batch specs
    all64_idx = list(range(64))
    pos_idx = [m['img_idx'] for m in fire_meta if m['label'] == 1]
    neg_idx = [m['img_idx'] for m in fire_meta if m['label'] == 0]
    # Balanced stratified 32 frames (16 pos + 16 neg interleaved) for slow 500 kbps
    strat32_idx = []
    for k in range(16):
        strat32_idx.append(pos_idx[k])
        strat32_idx.append(neg_idx[k])
    smoke8_idx = [pos_idx[0], neg_idx[0], pos_idx[1], neg_idx[1], pos_idx[2], neg_idx[2], pos_idx[3], neg_idx[3]]

    if smoke_only:
        batch_defs = [
            ('B3-smoke-10M-sleep-cfs0', '10000000', 'sleep', 0, 0, smoke8_idx),
            ('B3-smoke-10M-sleep-cfs4', '10000000', 'sleep', 0, 4, smoke8_idx),
        ]
    else:
        batch_defs = [
            # 10 Mbps (all 64 frames)
            ('B3-10M-spin-cfs0', '10000000', 'spin', 0, 0, all64_idx),
            ('B3-10M-sleep-cfs0', '10000000', 'sleep', 0, 0, all64_idx),
            ('B3-10M-sleep-cfs2', '10000000', 'sleep', 0, 2, all64_idx),
            ('B3-10M-sleep-cfs4', '10000000', 'sleep', 0, 4, all64_idx),
            ('B3-10M-etf25ms-cfs0', '10000000', 'etf', 25_000_000, 0, all64_idx),
            ('B3-10M-etf50ms-cfs0', '10000000', 'etf', 50_000_000, 0, all64_idx),
            ('B3-10M-bulk-cfs0', '10000000', 'bulk', 0, 0, all64_idx),
            # 2 Mbps (all 64 frames)
            ('B3-2M-spin-cfs0', '2000000', 'spin', 0, 0, all64_idx),
            ('B3-2M-sleep-cfs0', '2000000', 'sleep', 0, 0, all64_idx),
            ('B3-2M-sleep-cfs2', '2000000', 'sleep', 0, 2, all64_idx),
            ('B3-2M-sleep-cfs4', '2000000', 'sleep', 0, 4, all64_idx),
            ('B3-2M-etf50ms-cfs0', '2000000', 'etf', 50_000_000, 0, all64_idx),
            ('B3-2M-bulk-cfs0', '2000000', 'bulk', 0, 0, all64_idx),
            # U2-3GPP-Obstructed (all 64 frames)
            ('B3-U2-spin-cfs0', 'U2-3GPP-Obstructed', 'spin', 0, 0, all64_idx),
            ('B3-U2-sleep-cfs0', 'U2-3GPP-Obstructed', 'sleep', 0, 0, all64_idx),
            ('B3-U2-sleep-cfs4', 'U2-3GPP-Obstructed', 'sleep', 0, 4, all64_idx),
            ('B3-U2-etf50ms-cfs0', 'U2-3GPP-Obstructed', 'etf', 50_000_000, 0, all64_idx),
            ('B3-U2-bulk-cfs0', 'U2-3GPP-Obstructed', 'bulk', 0, 0, all64_idx),
            # 500 kbps (stratified 32 frames)
            ('B3-500k-spin-cfs0', '500000', 'spin', 0, 0, strat32_idx),
            ('B3-500k-sleep-cfs0', '500000', 'sleep', 0, 0, strat32_idx),
            ('B3-500k-sleep-cfs4', '500000', 'sleep', 0, 4, strat32_idx),
            ('B3-500k-bulk-cfs0', '500000', 'bulk', 0, 0, strat32_idx),
        ]

    # Pre-run index to DPU reference rows from Phase 2 & Phase 3
    dpu_ref_batches = {}
    if data['p2_doc']:
        for bid in ('B2-4-M1-500k-DW-INT8-Preemptive', 'B2-6-M2-U2-DW-INT8-Preemptive'):
            if bid in data['p2_doc'].get('batches', {}):
                dpu_ref_batches[bid] = data['p2_doc']['batches'][bid]
    if data['p3_doc']:
        for bid in ('S4a-2M-DW-INT8-Preemptive', 'S4a-10M-DW-INT8-Preemptive'):
            if bid in data['p3_doc'].get('batches', {}):
                dpu_ref_batches[bid] = data['p3_doc']['batches'][bid]

    svc_to_dpu_bid = {
        '500000': 'B2-4-M1-500k-DW-INT8-Preemptive',
        'U2-3GPP-Obstructed': 'B2-6-M2-U2-DW-INT8-Preemptive',
        '2000000': 'S4a-2M-DW-INT8-Preemptive',
        '10000000': 'S4a-10M-DW-INT8-Preemptive',
    }

    batch_results = []
    for bid, svc, mode, look_ns, cfs_n, img_indices in batch_defs:
        log_msg(f'  running {bid} (svc={svc}, mode={mode}, cfs={cfs_n}, frames={len(img_indices)})...')
        bdir = work / bid
        bdir.mkdir(parents=True, exist_ok=True)
        is_static = svc.isdigit()
        trace_arg = '-' if is_static else data['trace_paths'][svc]
        rate_arg = svc if is_static else '0'
        run_id = (hash64(bid) & 0xFFFFFFFF) or 1
        sess_id = (hash64(f'{bid}:sess') & 0xFFFFFFFF) or 1

        cases = []
        case_lines = []
        batch_tiles = np.ascontiguousarray(fire_tiles_u8[img_indices], dtype=np.uint8)
        (bdir / 'frames.bin').write_bytes(batch_tiles.tobytes())

        for f_idx, img_i in enumerate(img_indices):
            m = fire_meta[img_i]
            phase_ns = 0 if is_static else (hash64(f'{svc}\0{m["cluster"]}') % 2901) * BIN_NS
            cases.append(dict(
                run=run_id, session=sess_id, frame=f_idx, task=1, mode=0,
                policy=5, episode=f_idx, image=img_i, cluster=m['cluster'], label=m['label'], host=0,
            ))
            case_lines.append(f'{run_id} {sess_id} {f_idx} 1 0 5 {f_idx} {phase_ns}')
        (bdir / 'cases.txt').write_text('\n'.join(case_lines) + '\n')

        shaper_json = bdir / 'shaper.json'
        sender_json = bdir / 'sender.json'

        rx = Stage2Receiver(cases, fire_imgs, predict1, ('127.0.0.1', 0), ('127.0.0.1', 0))
        recv_port = rx.sock.getsockname()[1]

        p_hog = None
        p_shaper = None
        p_sender = None
        ctrl_sock = None
        submitted_map = {}

        try:
            shaper_cmd = [
                str(shaper_bin), '--cpu', str(shaper_core), '--recv-port', str(recv_port),
                '--trace', trace_arg, '--rate', rate_arg, '--out-json', str(shaper_json),
            ]
            p_shaper = subprocess.Popen(shaper_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            ready_line = p_shaper.stdout.readline().strip()
            if not ready_line:
                raise RuntimeError(f'{bid} shaper failed to start: {p_shaper.stderr.read()}')
            sh_info = json.loads(ready_line)
            rx.relay = ('127.0.0.1', int(sh_info['rx_port']))
            rx.start()

            sender_cmd = [
                str(sender_bin),
                '--frames-bin', str(bdir / 'frames.bin'),
                '--cases-txt', str(bdir / 'cases.txt'),
                '--model', str(data['models']['fire_dw']),
                '--trace', trace_arg, '--rate', rate_arg,
                '--shaper-port', str(sh_info['sender_port']),
                '--mode', mode,
                '--lookahead-ns', str(look_ns),
                '--coord-cpu', str(sender_cores[0]),
                '--worker-cpu', str(sender_cores[1]),
                '--out-json', str(sender_json),
            ]
            p_sender = subprocess.Popen(sender_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            s_ready_line = p_sender.stdout.readline().strip()
            if not s_ready_line:
                raise RuntimeError(f'{bid} sender failed to start: {p_sender.stderr.read()}')
            ctrl_port = int(json.loads(s_ready_line)['ctrl_port'])

            if cfs_n > 0:
                p_hog = subprocess.Popen(
                    [str(hog_bin), str(cfs_n), str(sender_cores[0]), str(sender_cores[1])],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                time.sleep(0.05)

            ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            ctrl_sock.settimeout(60.0)
            ctrl_sock.bind(('127.0.0.1', 0))

            for f_idx in range(len(cases)):
                sub_ns = time.monotonic_ns()
                submitted_map[f_idx] = sub_ns
                msg = struct.pack('<IQ', f_idx, sub_ns)
                ctrl_sock.sendto(msg, ('127.0.0.1', ctrl_port))
                rep, _ = ctrl_sock.recvfrom(64)
                done_f = struct.unpack('<I', rep)[0]
                require(done_f == f_idx, f'{bid} out-of-sync reply {done_f} != {f_idx}')

            if p_sender.wait(timeout=30) != 0:
                raise RuntimeError(f'{bid} sender rc != 0: {p_sender.stderr.read()}')
            ctrl_sock.sendto(b'QUIT', ('127.0.0.1', int(sh_info['sender_port'])))
            if p_shaper.wait(timeout=30) != 0:
                raise RuntimeError(f'{bid} shaper rc != 0: {p_shaper.stderr.read()}')
        finally:
            if p_hog is not None:
                try:
                    p_hog.terminate()
                    p_hog.wait(timeout=5)
                except Exception:
                    p_hog.kill()
            if p_sender is not None and p_sender.poll() is None:
                p_sender.kill()
                p_sender.wait()
            if p_shaper is not None and p_shaper.poll() is None:
                p_shaper.kill()
                p_shaper.wait()
            if ctrl_sock is not None:
                ctrl_sock.close()
            recv_states = rx.close()

        sh_stats = json.loads(shaper_json.read_text())
        se_stats = json.loads(sender_json.read_text())

        rows = []
        for s in recv_states:
            c = s['case']
            f = c['frame']
            sub_ns = submitted_map[f]
            first = next((h for h in s['history'] if h['probability'] > ALARM_THRESHOLD), None)
            alarm_tiles = len(first['tile_ids']) if first else None
            tx_ranks = s['transmitted_ranks']
            rows.append(dict(
                frame=f,
                img_idx=c['image'],
                cluster=c['cluster'],
                label=c['label'],
                alarm=bool(first),
                warning_ms=(first['finished_ns'] - sub_ns) / 1e6 if first else None,
                completion_ms=(s['end_ack_ns'] - sub_ns) / 1e6,
                transmitted_ranks=tx_ranks,
                tiles_at_alarm=alarm_tiles,
                excess_tiles=max(0, tx_ranks - alarm_tiles) if alarm_tiles is not None else 0,
            ))

        st = summarize_rows(rows)
        n_f = len(rows)
        st['host_total_cpu_ms_per_frame'] = se_stats['total_host_cpu_ms'] / n_f
        st['host_score_cpu_ms_per_frame'] = se_stats['worker_score_cpu_ms'] / n_f
        st['host_pacer_cpu_ms_per_frame'] = se_stats['pacer_and_sys_cpu_ms'] / n_f
        st['host_coord_pacer_cpu_ms_per_frame'] = se_stats['coord_pacer_cpu_ms'] / n_f
        st['nvcsw_per_frame'] = se_stats['nvcsw'] / n_f
        st['nivcsw_per_frame'] = se_stats['nivcsw'] / n_f
        st['sleep_syscalls_per_frame'] = se_stats['sleep_syscalls'] / n_f
        st['w0_ready_med_ms'] = se_stats['w0_ready_med_ms']
        st['wakeup_jitter_us'] = se_stats['jitter_us']
        st['wire_utilization'] = sh_stats['wire_utilization']
        st['effective_goodput_mbps'] = sh_stats['effective_goodput_mbps']

        # Paired comparison against matched physical DPU batch on identical cluster subset
        dpu_comp = None
        dpu_bid = svc_to_dpu_bid.get(svc)
        if dpu_bid and dpu_bid in dpu_ref_batches and dpu_ref_batches[dpu_bid].get('rows'):
            dpu_by_cl = {r['cluster']: r for r in dpu_ref_batches[dpu_bid]['rows']}
            matched_pos = [r for r in rows if r['label'] == 1 and r['cluster'] in dpu_by_cl]
            if matched_pos:
                j20_h = [min(r['warning_ms'], 20000.0) if (r['alarm'] and r['warning_ms'] is not None) else 20000.0 for r in matched_pos]
                j20_d = [min(dpu_by_cl[r['cluster']]['warning_ms'], 20000.0) if (dpu_by_cl[r['cluster']]['alarm'] and dpu_by_cl[r['cluster']]['warning_ms'] is not None) else 20000.0 for r in matched_pos]
                diffs = [h - d for h, d in zip(j20_h, j20_d)]
                tile_diffs = [r['transmitted_ranks'] - dpu_by_cl[r['cluster']]['transmitted_ranks'] for r in matched_pos]
                boot_j = paired_bootstrap(diffs, [r['cluster'] for r in matched_pos], seed=hash64(bid) & 0xFFFFFFFF)
                wil_j = wilcoxon_exact_or_norm(diffs)
                boot_t = paired_bootstrap(tile_diffs, [r['cluster'] for r in matched_pos], seed=(hash64(bid) ^ 1) & 0xFFFFFFFF)
                dpu_comp = dict(
                    dpu_ref_batch=dpu_bid,
                    n_pos=len(matched_pos),
                    host_j20_mean_ms=float(np.mean(j20_h)),
                    dpu_j20_mean_ms=float(np.mean(j20_d)),
                    host_minus_dpu_j20_ms=boot_j,
                    wilcoxon_j20=wil_j,
                    host_minus_dpu_pos_tiles=boot_t,
                )

        batch_results.append(dict(
            batch_id=bid,
            service=svc,
            mode=mode,
            lookahead_ms=look_ns / 1e6,
            cfs_hog_threads=cfs_n,
            frames=n_f,
            summary=st,
            dpu_paired_comparison=dpu_comp,
        ))
        log_msg(
            f'    done {bid}: j20={st["j20_mean_ms"]:.1f}ms, pos_tiles={st["pos_tiles_mean"]:.1f}, '
            f'host_cpu={st["host_total_cpu_ms_per_frame"]:.2f}ms/f, nivcsw={st["nivcsw_per_frame"]:.1f}/f, '
            f'jit_p99={st["wakeup_jitter_us"]["p99"]:.1f}us, util={st["wire_utilization"]:.3f}'
        )

    return dict(
        description='Real Linux kernel UDP + pthread (pinned 2 disjoint physical cores) + RTX 4090 D Stage2Receiver benchmark',
        sender_cores=sender_cores,
        shaper_core=shaper_core,
        batches=batch_results,
    )


def run_b3b_etf_lookahead_sweep(data, gpu: DualTaskGpuEvaluator):
    """Causal ETF lookahead horizon sweep Delta_ahead in [0..250] ms across M1/M2 & S3 stream."""
    log_msg('B3b: Running ETF lookahead horizon sweep [0, 5, 10, 25, 50, 100, 250] ms...')
    fire_meta = data['fire_meta']
    orders = data['fire_dw_preempt_orders']
    dw_scores = data['fire_dw_scores']
    traces = data['traces']
    frame_ns = int(data['fire_x86_ns'])
    w0_ns = max(1, frame_ns // 16)

    # Prefetch prefix probabilities for DW-INT8-Preemptive
    pairs = []
    masks_by_i = []
    for i in range(64):
        m = 0
        row = []
        for t in orders[i]:
            m |= (1 << t)
            row.append(m)
            pairs.append((i, m))
        masks_by_i.append(row)
    _ = gpu.eval_masks_batch('fire_test', pairs)
    probs = [[gpu.cache[('fire_test', i, m)] for m in masks_by_i[i]] for i in range(64)]

    svcs = [
        ('500000', [500_000], 300_000_000_000, False),
        ('2000000', [2_000_000], 300_000_000_000, False),
        ('10000000', [10_000_000], 300_000_000_000, False),
        ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns'], True),
    ]
    deltas_ms = [0, 5, 10, 25, 50, 100, 250]

    # 1. Single-frame M1/M2 ETF lookahead sweep
    single_panels = []
    for svc, rates, bns, use_phase in svcs:
        for d_ms in deltas_ms:
            d_ns = d_ms * 1_000_000
            rows = []
            for m in fire_meta:
                i = m['img_idx']
                phase = ((hash64(f'{svc}\0{m["cluster"]}') % 2901) * bns) if use_phase else 0
                t_wire = w0_ns
                gpu_free = 0
                alarm_ns = None
                tiles_at_alarm = None
                committed_end = []
                # Any packet already committed into [0, alarm_ns + d_ns] when STOP arrives at alarm_ns leaks
                stop_cutoff = None
                for r in range(256):
                    due = trace_deadline(rates, bns, t_wire, DATA_WIRE_BITS, phase)
                    committed_end.append((t_wire, due))
                    ev_s = max(due, gpu_free)
                    ev_e = ev_s + gpu.gpu_infer_ns
                    gpu_free = ev_e
                    if alarm_ns is None and probs[i][r] > ALARM_THRESHOLD:
                        alarm_ns = ev_e
                        tiles_at_alarm = r + 1
                        stop_cutoff = alarm_ns + d_ns
                    t_wire = due
                if alarm_ns is not None:
                    # Wait: packet starts before stop_cutoff if t_wire_start < stop_cutoff
                    tx_ranks = sum(1 for ts, _ in committed_end if ts < stop_cutoff)
                    tx_ranks = max(tiles_at_alarm or 1, min(256, tx_ranks))
                else:
                    tx_ranks = 256
                rows.append(dict(
                    frame=i, cluster=m['cluster'], label=m['label'],
                    alarm=alarm_ns is not None,
                    warning_ms=(alarm_ns / 1e6) if alarm_ns is not None else None,
                    transmitted_ranks=tx_ranks,
                    excess_tiles=max(0, tx_ranks - tiles_at_alarm) if alarm_ns is not None else 0,
                ))
            st = summarize_rows(rows)
            single_panels.append(dict(service=svc, delta_ahead_ms=d_ms, **st))

    # 2. Continuous S3 stream (4 x [12 neg + 4 pos], 1500ms, cap=256, Priority-pushout-TTL=3000ms) with ETF TX-ring
    neg_pool = [m for m in fire_meta if m['label'] == 0]
    pos_pool = [m for m in fire_meta if m['label'] == 1]
    stream = []
    nc = pc = 0
    for _ in range(4):
        for _ in range(12):
            stream.append(neg_pool[nc % len(neg_pool)]); nc += 1
        for _ in range(4):
            stream.append(pos_pool[pc % len(pos_pool)]); pc += 1

    stream_panels = []
    stream_meta = []
    stream_coros = []
    for svc, rates, bns, _ in [('500000', [500_000], 300_000_000_000, False),
                               ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns'], True)]:
        for d_ms in deltas_ms:
            stream_meta.append((svc, d_ms))
            stream_coros.append(simulate_stream_episode_gen(
                stream=stream, dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                gpu=gpu, gpu_tag='fire_test',
                rates=rates, bin_ns=bns, capacity=256, qpolicy='Priority-pushout-TTL',
                interval_ns=1_500_000_000, ttl_ns=3_000_000_000,
                rev_delay_ns=10_000_000, fwd_delay_ns=10_000_000,
                etf_lookahead_ns=d_ms * 1_000_000,
            ))
    stream_res = run_stream_episodes_batched(stream_coros, gpu, batch_size=256)
    for (svc, d_ms), res in zip(stream_meta, stream_res):
        stream_panels.append(dict(service=svc, delta_ahead_ms=d_ms, **res))

    return dict(single_frame_panels=single_panels, continuous_stream_panels=stream_panels)


# ---------------------------------------------------------------------------
# Module S3-Plus Shared Continuous-Stream / Burst Simulator
# ---------------------------------------------------------------------------

def simulate_stream_episode_gen(
    stream,
    dw_scores,
    dpu_frame_ns: int,
    gpu: DualTaskGpuEvaluator,
    gpu_tag: str,
    rates,
    bin_ns: int,
    capacity: int,
    qpolicy: str,
    interval_ns: int = 1_500_000_000,
    ttl_ns: int = 3_000_000_000,
    rev_delay_ns: int = 10_000_000,
    fwd_delay_ns: int = 10_000_000,
    p_rev: int = 0,
    stop_policy: str = 'Idempotent-STOP-20ms',
    rev_seed: int = 0x5333504C,
    etf_lookahead_ns: int = 0,
    phase_ns: int = 0,
):
    """Causal multi-frame stream simulator coroutine yielding `(gpu_tag, img_idx, mask)` on GPU cache misses."""
    import numpy as np

    use_ttl = ('TTL' in qpolicy) and (ttl_ns is not None) and (ttl_ns < 10**13)
    use_fifo = (qpolicy == 'FIFO')
    use_pushout = ('pushout' in qpolicy)

    q = []  # entries: dict(seq, img_idx, tile, score, serial, ready_ns)
    serial_ctr = 0
    counts = dict(offered=0, admitted=0, tail_drops=0, pushout_evicts=0,
                  cancelled_stop=0, expired_ttl=0, committed=0, stop_pkts_sent=0)
    committed_ages_ns = []

    frame_state = [
        dict(
            seq=s_idx,
            meta=m,
            arrive_ns=s_idx * interval_ns,
            ready_ns=s_idx * interval_ns + dpu_frame_ns,
            mask=0,
            deliveries=0,
            committed=0,
            excess_committed=0,
            tiles_at_alarm=None,
            alarm=False,
            alarm_ns=None,
            first_stop_rx_ns=None,
            next_stop_try_ns=None,
            stop_attempts=0,
            stop_acked_by_sender=False,
            last_tx_end_ns=s_idx * interval_ns,
        )
        for s_idx, m in enumerate(stream)
    ]

    w0_set = set(W0_ORDER[:16])
    tile_seq = list(W0_ORDER[:16]) + [t for t in range(256) if t not in w0_set]

    def expire_and_cancel(now_t: int):
        nonlocal q
        kept = []
        for ent in q:
            fs = frame_state[ent['seq']]
            if fs['stop_acked_by_sender']:
                counts['cancelled_stop'] += 1
                continue
            if use_ttl and (now_t - ent['ready_ns'] > ttl_ns):
                counts['expired_ttl'] += 1
                continue
            kept.append(ent)
        q = kept

    def admit_frame(fs):
        nonlocal serial_ctr, q
        now_t = fs['ready_ns']
        expire_and_cancel(now_t)
        img_idx = fs['meta']['img_idx']
        sc = dw_scores[img_idx]
        for t in tile_seq:
            counts['offered'] += 1
            s_val = float(sc[t])
            ent = dict(seq=fs['seq'], img_idx=img_idx, tile=t, score=s_val,
                       serial=serial_ctr, ready_ns=now_t)
            serial_ctr += 1
            if len(q) < capacity:
                q.append(ent)
                counts['admitted'] += 1
            elif use_pushout:
                w_i = min(range(len(q)), key=lambda idx: (q[idx]['score'], -q[idx]['serial']))
                if s_val > q[w_i]['score']:
                    q[w_i] = ent
                    counts['pushout_evicts'] += 1
                    counts['admitted'] += 1
                else:
                    counts['tail_drops'] += 1
            else:
                counts['tail_drops'] += 1

    # ETF in-flight wire ring: list of (start_ns, end_ns, seq, tile) already committed to NIC TX ring
    etf_ring = collections.deque()
    etf_free_ns = 0

    next_admit = 0
    wire_free_ns = 0
    gpu_free_ns = 0
    rx_deliveries = []   # min-heap of (rx_ns, seq, tile)
    stop_events = []     # min-heap of (ev_ns, kind, seq, attempt, bitmap_seqs)
    rev_ge = GEChannel(rev_seed, hash64(f'{len(stream)}:{capacity}:{qpolicy}'), p_rev)
    alarmed_recent = []  # recent alarmed frame seqs for Cumulative-Bitmap

    def schedule_stop_tx(fs, send_t: int):
        nonlocal alarmed_recent
        if fs['stop_acked_by_sender']:
            return
        if stop_policy == 'Single-STOP' and fs['stop_attempts'] >= 1:
            return
        fs['stop_attempts'] += 1
        counts['stop_pkts_sent'] += 1
        att = fs['stop_attempts']
        lost = rev_ge.next(fs['seq'], att)
        bmap = tuple(alarmed_recent[-32:]) if stop_policy == 'Idempotent-STOP-20ms+Bitmap' else (fs['seq'],)
        if not lost:
            arr_t = send_t + rev_delay_ns
            heapq.heappush(stop_events, (arr_t, 'ARRIVE', fs['seq'], att, bmap))
        if stop_policy != 'Single-STOP' and att < 200:
            retry_t = send_t + 20_000_000
            fs['next_stop_try_ns'] = retry_t
            heapq.heappush(stop_events, (retry_t, 'RETRY', fs['seq'], att + 1, bmap))

    def process_rx_and_stops(until_t: int):
        nonlocal gpu_free_ns
        while True:
            next_rx = rx_deliveries[0][0] if rx_deliveries else math.inf
            next_st = stop_events[0][0] if stop_events else math.inf
            t_ev = min(next_rx, next_st)
            if t_ev > until_t:
                break
            if next_rx <= next_st:
                rx_t, fseq, tile = heapq.heappop(rx_deliveries)
                fs = frame_state[fseq]
                if fs['alarm']:
                    continue
                fs['mask'] |= (1 << tile)
                fs['deliveries'] += 1
                # Coalesce any other packets for same frame that arrive before GPU becomes free
                snap_t = max(rx_t, gpu_free_ns)
                deferred_rx = []
                while rx_deliveries and rx_deliveries[0][0] <= snap_t:
                    rx2_t, f2, t2 = heapq.heappop(rx_deliveries)
                    if f2 == fseq:
                        if not fs['alarm']:
                            fs['mask'] |= (1 << t2)
                            fs['deliveries'] += 1
                    else:
                        deferred_rx.append((rx2_t, f2, t2))
                for item in deferred_rx:
                    heapq.heappush(rx_deliveries, item)
                ev_s = snap_t
                ev_e = ev_s + gpu.gpu_infer_ns
                gpu_free_ns = ev_e
                key = (gpu_tag, fs['meta']['img_idx'], fs['mask'])
                p = gpu.cache.get(key)
                if p is not None:
                    gpu.cache_hits += 1
                else:
                    p = yield key
                if p > ALARM_THRESHOLD:
                    fs['alarm'] = True
                    fs['alarm_ns'] = ev_e
                    fs['tiles_at_alarm'] = fs['deliveries']
                    alarmed_recent.append(fseq)
                    schedule_stop_tx(fs, ev_e)
            else:
                st_t, kind, fseq, _att, bmap = heapq.heappop(stop_events)
                fs = frame_state[fseq]
                if kind == 'RETRY':
                    # Stop retrying once STOP already arrived at sender OR frame horizon exceeded
                    if (not fs['stop_acked_by_sender']) and (st_t <= fs['arrive_ns'] + HORIZON_NS):
                        schedule_stop_tx(fs, st_t)
                else:  # ARRIVE at sender
                    for bseq in bmap:
                        bfs = frame_state[bseq]
                        if not bfs['stop_acked_by_sender']:
                            bfs['stop_acked_by_sender'] = True
                            if bfs['first_stop_rx_ns'] is None:
                                bfs['first_stop_rx_ns'] = st_t
                    expire_and_cancel(st_t)

    # Batched GPU prefetch: we also let process_rx_and_stops run normally (cache grows organically)
    t_now = 0
    stream_end_ns = (len(stream) - 1) * interval_ns + HORIZON_NS + 5_000_000_000

    while t_now <= stream_end_ns:
        while next_admit < len(frame_state) and frame_state[next_admit]['ready_ns'] <= t_now:
            yield from process_rx_and_stops(frame_state[next_admit]['ready_ns'])
            admit_frame(frame_state[next_admit])
            next_admit += 1

        # Retire ETF ring packets whose wire transmission ended <= t_now (or release up to lookahead)
        while etf_ring and etf_ring[0][1] <= t_now:
            etf_ring.popleft()

        yield from process_rx_and_stops(t_now)
        expire_and_cancel(t_now)

        # In etf_lookahead_ns > 0 mode: can commit ahead into NIC ETF ring while etf_free_ns <= t_now + etf_lookahead_ns
        can_fill_etf = (etf_lookahead_ns > 0 and max(t_now, etf_free_ns) <= t_now + etf_lookahead_ns)
        can_send_now = (etf_lookahead_ns == 0 and t_now >= wire_free_ns)

        if q and (can_send_now or can_fill_etf):
            while q:
                cur_tx_start = max(t_now, etf_free_ns) if etf_lookahead_ns > 0 else max(t_now, wire_free_ns)
                if etf_lookahead_ns > 0 and cur_tx_start > t_now + etf_lookahead_ns:
                    break
                if use_fifo:
                    best_i = min(range(len(q)), key=lambda idx: q[idx]['serial'])
                else:
                    best_i = max(range(len(q)), key=lambda idx: (q[idx]['score'], -q[idx]['serial']))
                ent = q.pop(best_i)
                emit_ns = trace_deadline(rates, bin_ns, cur_tx_start, DATA_WIRE_BITS, phase_ns)
                counts['committed'] += 1
                committed_ages_ns.append(cur_tx_start - ent['ready_ns'])
                fs = frame_state[ent['seq']]
                fs['committed'] += 1
                if fs['alarm']:
                    fs['excess_committed'] += 1
                fs['last_tx_end_ns'] = max(fs['last_tx_end_ns'], emit_ns)
                heapq.heappush(rx_deliveries, (emit_ns + fwd_delay_ns, ent['seq'], ent['tile']))
                if etf_lookahead_ns > 0:
                    etf_free_ns = emit_ns
                    wire_free_ns = emit_ns
                    etf_ring.append((cur_tx_start, emit_ns, ent['seq'], ent['tile']))
                else:
                    wire_free_ns = emit_ns
                    t_now = emit_ns
                    break
            continue

        # Advance clock to earliest next event
        cands = []
        if next_admit < len(frame_state):
            cands.append(frame_state[next_admit]['ready_ns'])
        if rx_deliveries:
            cands.append(rx_deliveries[0][0])
        if stop_events:
            cands.append(stop_events[0][0])
        if q and etf_lookahead_ns > 0 and etf_free_ns > t_now + etf_lookahead_ns:
            cands.append(etf_free_ns - etf_lookahead_ns)
        elif q and etf_lookahead_ns == 0 and wire_free_ns > t_now:
            cands.append(wire_free_ns)
        if not cands:
            break
        nxt = min(cands)
        t_now = nxt if nxt > t_now else (t_now + 1)

    while rx_deliveries or stop_events:
        next_rx = rx_deliveries[0][0] if rx_deliveries else math.inf
        next_st = stop_events[0][0] if stop_events else math.inf
        nxt = min(next_rx, next_st)
        if nxt > stream_end_ns + 60_000_000_000:
            break
        yield from process_rx_and_stops(nxt)

    rows = []
    for fs in frame_state:
        w_rel = ((fs['alarm_ns'] - fs['arrive_ns']) / 1e6) if fs['alarm'] else None
        rows.append(dict(
            frame=fs['seq'],
            cluster=fs['meta']['cluster'],
            label=fs['meta']['label'],
            alarm=fs['alarm'],
            warning_ms=w_rel,
            completion_ms=max(0.0, (fs['last_tx_end_ns'] - fs['arrive_ns']) / 1e6),
            deliveries=fs['deliveries'],
            committed=fs['committed'],
            excess_tiles=fs['excess_committed'],
        ))
    st = summarize_rows(rows)
    pos_rows = [r for r in rows if r['label'] == 1]
    st['queue_counts'] = counts
    st['excess_committed_pos_mean'] = float(np.mean([r['excess_tiles'] for r in pos_rows])) if pos_rows else 0.0
    st['stop_ctrl_bytes_pct_of_data'] = float(
        100.0 * (counts['stop_pkts_sent'] * CTRL_WIRE_BYTES) / max(1, counts['committed'] * DATA_WIRE_BYTES)
    )
    if committed_ages_ns:
        ages_ms = np.asarray(committed_ages_ns, dtype=float) / 1e6
        st['queue_age_mean_ms'] = float(ages_ms.mean())
        st['queue_age_p95_ms'] = float(np.percentile(ages_ms, 95))
    else:
        st['queue_age_mean_ms'] = 0.0
        st['queue_age_p95_ms'] = 0.0
    return st


def run_stream_episodes_batched(coros: list, gpu: DualTaskGpuEvaluator, batch_size: int = 256) -> list:
    """Run multiple simulate_stream_episode_gen coroutines concurrently with Frontier Batched GPU queries."""
    results = [None] * len(coros)
    active = []
    for idx, gen in enumerate(coros):
        try:
            q = next(gen)
            while q in gpu.cache:
                gpu.cache_hits += 1
                q = gen.send(gpu.cache[q])
            active.append((idx, gen, q))
        except StopIteration as stop:
            results[idx] = stop.value

    while active:
        by_tag = collections.defaultdict(list)
        for _, _, (tag, img_idx, mask) in active:
            by_tag[tag].append((img_idx, mask))
        for tag, pairs in by_tag.items():
            gpu.eval_masks_batch(tag, pairs, batch_size=batch_size)

        next_active = []
        for idx, gen, (tag, img_idx, mask) in active:
            prob = gpu.cache[(tag, img_idx, mask)]
            try:
                while True:
                    q = gen.send(prob)
                    cached = gpu.cache.get(q)
                    if cached is not None:
                        gpu.cache_hits += 1
                        prob = cached
                        continue
                    next_active.append((idx, gen, q))
                    break
            except StopIteration as stop:
                results[idx] = stop.value
        active = next_active
    return results


def _run_stream_sequential(gen, gpu: DualTaskGpuEvaluator):
    """Single-episode synchronous runner using eval_mask() for exactness self-testing."""
    try:
        q = next(gen)
        while True:
            p = gpu.eval_mask(q[0], q[1], q[2])
            q = gen.send(p)
    except StopIteration as stop:
        return stop.value


def simulate_stream_episode(
    stream,
    dw_scores,
    dpu_frame_ns: int,
    gpu: DualTaskGpuEvaluator,
    gpu_tag: str,
    rates,
    bin_ns: int,
    capacity: int,
    qpolicy: str,
    interval_ns: int = 1_500_000_000,
    ttl_ns: int = 3_000_000_000,
    rev_delay_ns: int = 10_000_000,
    fwd_delay_ns: int = 10_000_000,
    p_rev: int = 0,
    stop_policy: str = 'Idempotent-STOP-20ms',
    rev_seed: int = 0x5333504C,
    etf_lookahead_ns: int = 0,
    phase_ns: int = 0,
):
    return run_stream_episodes_batched(
        [simulate_stream_episode_gen(
            stream, dw_scores, dpu_frame_ns, gpu, gpu_tag, rates, bin_ns, capacity, qpolicy,
            interval_ns=interval_ns, ttl_ns=ttl_ns, rev_delay_ns=rev_delay_ns, fwd_delay_ns=fwd_delay_ns,
            p_rev=p_rev, stop_policy=stop_policy, rev_seed=rev_seed,
            etf_lookahead_ns=etf_lookahead_ns, phase_ns=phase_ns,
        )],
        gpu,
    )[0]


# ---------------------------------------------------------------------------
# Module S2-Plus: Frontier-Batched & Exactness-Verified Cross-Layer ARQ Sweep
# ---------------------------------------------------------------------------

class S2FrameSim:
    """Single-frame discrete-event state machine with step-to-GPU-query pause/resume for batched RTX 4090 D."""

    def __init__(self, img_idx: int, label: int, cluster: str, order, rates, bin_ns: int, phase: int,
                 fwd_ge: GEChannel, jit_rng: random.Random, harq_rng: random.Random,
                 rtt_true_ns: int, policy: str, dpu_ready_ns: int, gpu_infer_ns: int,
                 credit_window: int = 32, harq_prob: float = 0.0, harq_extra_ns: int = 24_000_000):
        self.img_idx = img_idx
        self.label = label
        self.cluster = cluster
        self.order = order
        self.rates = rates
        self.bin_ns = bin_ns
        self.phase = phase
        self.fwd_ge = fwd_ge
        self.jit_rng = jit_rng
        self.harq_rng = harq_rng
        self.rtt_true_ns = rtt_true_ns
        self.policy = policy
        self.gpu_infer_ns = gpu_infer_ns
        self.credit_window = credit_window
        self.harq_prob = harq_prob
        self.harq_extra_ns = harq_extra_ns

        self.is_hol = ('RLC-AM' in policy)
        self.is_fixed = ('Fixed-RTO-20ms' in policy)
        self.use_nack = ('NACK' in policy)

        self.rto_base_ns = 20_000_000 if self.is_fixed else 500_000_000
        self.srtt_ns = None
        self.rttvar_ns = None
        self.g_ns = 1_000_000
        self.rto_min_ns = 5_000_000
        self.rto_max_ns = 2_000_000_000

        self.attempts = [0] * 256
        self.ambiguous = [False] * 256
        self.last_emit = [0] * 256
        self.due_ns = [0] * 256
        self.rto_rank = [self.rto_base_ns] * 256
        self.acked_by_sender = [False] * 256
        self.nack_ready_ns = [0] * 256
        self.ack_events = []  # (t, kind, rank, att, sample_emit_ns) kind: 3=ACK, 4=NACK
        self.rx_events = []   # (t, rank, att)

        self.received_by_rx = [False] * 256
        self.rx_max_rank = -1
        self.rx_nacked_att = [-1] * 256
        self.hol_base = 0
        self.deliveries_cnt = 0
        self.cur_mask = 0
        self.gpu_free = 0
        self.alarm_ns = None
        self.stop_arrives_ns = None

        self.now_ns = dpu_ready_ns
        self.wire_free_ns = dpu_ready_ns
        self.tx_packets = 0
        self.spurious_retx = 0
        self.next_untransmitted = 0

        self.done = False
        self.waiting_eval_end = None
        self.waiting_mask = 0
        self.limit_ns = 0
        self.resume_limit = False
        self.steps = 0
        self.draining = False

    def _sample_oneway(self, is_fwd: bool):
        j = self.jit_rng.uniform(-0.15, 0.15)
        half = max(100_000, int(round((self.rtt_true_ns * 0.5) * (1.0 + j))))
        if is_fwd and self.harq_prob > 0.0 and self.harq_rng.random() < self.harq_prob:
            half += self.harq_extra_ns
        return half

    def _emit_gap_nacks(self, rx_t: int):
        if not self.use_nack or self.rx_max_rank < 3:
            return
        # QUIC RFC 9002 packet threshold = 3: NACK any missing earlier rank m <= rx_max_rank - 3 once per round
        rev_d = self._sample_oneway(False)
        for m in range(self.rx_max_rank - 2):
            if not self.received_by_rx[m] and self.rx_nacked_att[m] < 0:
                self.rx_nacked_att[m] = 1
                heapq.heappush(self.ack_events, (rx_t + rev_d, 4, m, self.attempts[m], 0))

    def _process_until_limit(self):
        """Process rx/ack events chronologically up to self.limit_ns. Returns True if paused on GPU query."""
        while True:
            next_rx = self.rx_events[0][0] if self.rx_events else math.inf
            next_ack = self.ack_events[0][0] if self.ack_events else math.inf
            t_ev = min(next_rx, next_ack)
            if t_ev > self.limit_ns:
                return False
            if next_rx <= next_ack:
                rx_t, rank, _att = heapq.heappop(self.rx_events)
                if not self.received_by_rx[rank]:
                    self.received_by_rx[rank] = True
                    if rank > self.rx_max_rank:
                        self.rx_max_rank = rank
                    old_hol = self.hol_base
                    released = False
                    if self.is_hol:
                        if self.hol_base == rank:
                            while self.hol_base < 256 and self.received_by_rx[self.hol_base]:
                                self.cur_mask |= (1 << self.order[self.hol_base])
                                self.hol_base += 1
                                self.deliveries_cnt += 1
                            released = (self.hol_base > old_hol)
                    else:
                        self.cur_mask |= (1 << self.order[rank])
                        self.deliveries_cnt += 1
                        released = True

                    self._emit_gap_nacks(rx_t)

                    if released and self.alarm_ns is None:
                        snap_t = max(rx_t, self.gpu_free)
                        # Coalesce simultaneous arrivals already in rx_events <= snap_t
                        while self.rx_events and self.rx_events[0][0] <= snap_t:
                            r2_t, r2, _ = heapq.heappop(self.rx_events)
                            if not self.received_by_rx[r2]:
                                self.received_by_rx[r2] = True
                                if r2 > self.rx_max_rank:
                                    self.rx_max_rank = r2
                                if self.is_hol:
                                    if self.hol_base == r2:
                                        while self.hol_base < 256 and self.received_by_rx[self.hol_base]:
                                            self.cur_mask |= (1 << self.order[self.hol_base])
                                            self.hol_base += 1
                                            self.deliveries_cnt += 1
                                else:
                                    self.cur_mask |= (1 << self.order[r2])
                                    self.deliveries_cnt += 1
                                self._emit_gap_nacks(r2_t)
                        ev_e = snap_t + self.gpu_infer_ns
                        self.gpu_free = ev_e
                        if snap_t <= HORIZON_NS:
                            self.waiting_eval_end = ev_e
                            self.waiting_mask = self.cur_mask
                            self.resume_limit = True
                            return True
            else:
                ack_t, kind, rank, att, sample_emit = heapq.heappop(self.ack_events)
                if kind == 3:
                    if not self.acked_by_sender[rank]:
                        self.acked_by_sender[rank] = True
                        if (not self.is_fixed) and att == 1 and not self.ambiguous[rank]:
                            r_sample = ack_t - sample_emit
                            first_sample = (self.srtt_ns is None)
                            if first_sample:
                                self.srtt_ns = float(r_sample)
                                self.rttvar_ns = r_sample * 0.5
                            else:
                                self.rttvar_ns = 0.75 * self.rttvar_ns + 0.25 * abs(self.srtt_ns - r_sample)
                                self.srtt_ns = 0.875 * self.srtt_ns + 0.125 * r_sample
                            self.rto_base_ns = int(max(self.rto_min_ns, min(self.rto_max_ns, self.srtt_ns + max(self.g_ns, 4.0 * self.rttvar_ns))))
                            if first_sample:
                                for r_u in range(self.next_untransmitted):
                                    if (not self.acked_by_sender[r_u]) and self.attempts[r_u] == 1:
                                        self.rto_rank[r_u] = self.rto_base_ns
                                        self.due_ns[r_u] = max(ack_t, self.last_emit[r_u] + self.rto_base_ns)
                elif kind == 4:  # Receiver NACK
                    if not self.acked_by_sender[rank] and self.attempts[rank] == att:
                        srtt = self.srtt_ns if self.srtt_ns is not None else float(self.rto_base_ns)
                        guard = self.last_emit[rank] + int(0.85 * srtt)
                        self.nack_ready_ns[rank] = max(ack_t, guard)

    def advance(self, prob_res=None):
        """Advance state machine until done or next GPU query `(tag_idx=self.img_idx, mask)`."""
        if prob_res is not None:
            ev_e = self.waiting_eval_end
            self.waiting_eval_end = None
            if self.alarm_ns is None and prob_res > ALARM_THRESHOLD and ev_e <= HORIZON_NS:
                self.alarm_ns = ev_e
                self.stop_arrives_ns = ev_e + self._sample_oneway(False)

        while not self.done:
            if self.resume_limit:
                self.resume_limit = False
                if self._process_until_limit():
                    return (self.img_idx, self.waiting_mask)
                if self.draining:
                    continue

            if self.draining:
                if not self.rx_events:
                    self.done = True
                    return None
                rx_t = self.rx_events[0][0]
                if (rx_t > max(self.now_ns, self.wire_free_ns) + self.rtt_true_ns * 3 and self.alarm_ns is not None) or rx_t > HORIZON_NS + 1_000_000_000:
                    self.done = True
                    return None
                self.limit_ns = rx_t
                if self._process_until_limit():
                    return (self.img_idx, self.waiting_mask)
                continue

            if (self.stop_arrives_ns is not None and self.now_ns >= self.stop_arrives_ns) or all(self.acked_by_sender) or self.now_ns > HORIZON_NS + 2_000_000_000 or self.steps >= 20000:
                self.draining = True
                continue

            inflight = 0
            retry_rank = -1
            earliest_due = math.inf
            for r in range(self.next_untransmitted):
                if not self.acked_by_sender[r]:
                    inflight += 1
                    elig_t = self.due_ns[r]
                    if self.nack_ready_ns[r] > 0 and self.nack_ready_ns[r] < elig_t:
                        elig_t = self.nack_ready_ns[r]
                    if elig_t <= self.now_ns and elig_t < earliest_due:
                        earliest_due = elig_t
                        retry_rank = r

            chosen = -1
            via_nack = False
            if retry_rank >= 0:
                chosen = retry_rank
                via_nack = (self.nack_ready_ns[chosen] > 0 and self.nack_ready_ns[chosen] <= self.now_ns and self.due_ns[chosen] > self.now_ns)
            elif inflight < self.credit_window and self.next_untransmitted < 256:
                chosen = self.next_untransmitted

            if chosen < 0:
                future = []
                for r in range(self.next_untransmitted):
                    if not self.acked_by_sender[r]:
                        t_r = self.due_ns[r]
                        if self.nack_ready_ns[r] > 0 and self.nack_ready_ns[r] < t_r:
                            t_r = self.nack_ready_ns[r]
                        if t_r > self.now_ns:
                            future.append(t_r)
                if self.ack_events:
                    future.append(self.ack_events[0][0])
                if self.rx_events:
                    future.append(self.rx_events[0][0])
                if self.stop_arrives_ns is not None and self.stop_arrives_ns > self.now_ns:
                    future.append(self.stop_arrives_ns)
                if not future:
                    self.draining = True
                    continue
                self.now_ns = min(future)
                self.limit_ns = self.now_ns
                self.steps += 1
                if self._process_until_limit():
                    return (self.img_idx, self.waiting_mask)
                continue

            tx_start = max(self.now_ns, self.wire_free_ns)
            if self.stop_arrives_ns is not None and tx_start >= self.stop_arrives_ns:
                self.now_ns = self.stop_arrives_ns
                self.draining = True
                continue
            emit_ns = trace_deadline(self.rates, self.bin_ns, tx_start, DATA_WIRE_BITS, self.phase)
            self.wire_free_ns = emit_ns
            self.now_ns = emit_ns
            self.steps += 1

            if chosen == self.next_untransmitted:
                self.next_untransmitted += 1
            self.attempts[chosen] += 1
            att = self.attempts[chosen]
            self.tx_packets += 1
            self.nack_ready_ns[chosen] = 0

            if att == 1:
                self.rto_rank[chosen] = 20_000_000 if self.is_fixed else self.rto_base_ns
            else:
                self.ambiguous[chosen] = True
                if not self.is_fixed:
                    if via_nack:
                        self.rto_rank[chosen] = max(self.rto_base_ns, int(self.rto_rank[chosen]))
                    else:
                        self.rto_rank[chosen] = min(self.rto_max_ns, self.rto_rank[chosen] * 2)
                if self.received_by_rx[chosen] or any(r == chosen for _, r, _ in self.rx_events):
                    self.spurious_retx += 1

            self.last_emit[chosen] = emit_ns
            self.due_ns[chosen] = emit_ns + self.rto_rank[chosen]

            if self.fwd_ge.next(chosen, att) == 0:
                fwd_d = self._sample_oneway(True)
                rev_d = self._sample_oneway(False)
                rx_t = emit_ns + fwd_d
                ack_t = rx_t + rev_d
                heapq.heappush(self.rx_events, (rx_t, chosen, att))
                heapq.heappush(self.ack_events, (ack_t, 3, chosen, att, emit_ns))

            self.limit_ns = self.now_ns
            if self._process_until_limit():
                return (self.img_idx, self.waiting_mask)
        return None

    def result(self):
        comp_ns = max(self.wire_free_ns, self.now_ns)
        return dict(
            frame=self.img_idx,
            cluster=self.cluster,
            label=self.label,
            alarm=self.alarm_ns is not None and self.alarm_ns <= HORIZON_NS,
            warning_ms=(self.alarm_ns / 1e6) if (self.alarm_ns is not None and self.alarm_ns <= HORIZON_NS) else None,
            completion_ms=comp_ns / 1e6,
            deliveries=self.deliveries_cnt,
            tx_packets=self.tx_packets,
            retx_packets=max(0, self.tx_packets - self.next_untransmitted),
            spurious_retx=self.spurious_retx,
            bytes_tx=self.tx_packets * DATA_WIRE_BYTES + (CTRL_WIRE_BYTES if self.alarm_ns is not None else 0),
        )


def run_s2_sims_batched(sim_list, gpu: DualTaskGpuEvaluator, tag: str = 'fire_test', batch_size: int = 256):
    """Execute S2FrameSim cohort with Frontier Batched RTX 4090 D queries."""
    pending = []
    for sim in sim_list:
        q = sim.advance(None)
        while q is not None and (tag, q[0], q[1]) in gpu.cache:
            gpu.cache_hits += 1
            q = sim.advance(gpu.cache[(tag, q[0], q[1])])
        if q is not None:
            pending.append((sim, q))

    while pending:
        gpu.eval_masks_batch(tag, [q for _, q in pending], batch_size=batch_size)
        next_pending = []
        for sim, (img_idx, mask) in pending:
            prob = gpu.cache[(tag, img_idx, mask)]
            q = sim.advance(prob)
            while q is not None and (tag, q[0], q[1]) in gpu.cache:
                gpu.cache_hits += 1
                q = sim.advance(gpu.cache[(tag, q[0], q[1])])
            if q is not None:
                next_pending.append((sim, q))
        pending = next_pending
    return [sim.result() for sim in sim_list]


def run_s2_plus_sweep(data, gpu: DualTaskGpuEvaluator, smoke_only: bool):
    import numpy as np
    log_msg('S2-Plus: Running exactness self-test (16f) + multi-seed cross-layer transport/L2 sweep...')

    fire_meta = data['fire_meta']
    orders = data['fire_dw_preempt_orders']
    traces = data['traces']
    dpu_ready_ns = max(1, int(data['fire_x86_ns']) // 16) + 2500

    # 1. Exactness unit self-test (16 frames: online sequential GPU vs Frontier Batched DES)
    pos8 = [m for m in fire_meta if m['label'] == 1][:8]
    neg8 = [m for m in fire_meta if m['label'] == 0][:8]
    sub16 = pos8 + neg8

    def make_sim(m, seed_idx, svc_name, rates, bns, use_phase, rtt_ms, pol, p_fwd, harq_p):
        i = m['img_idx']
        ck = cluster_key(m['cluster'])
        phase = ((hash64(f'{svc_name}\0{m["cluster"]}') % 2901) * bns) if use_phase else 0
        fwd_ge = GEChannel(0x5332504C ^ (seed_idx * 0x9E3779B1), ck ^ i, p_fwd)
        jit_rng = random.Random(0x4A4954 ^ ck ^ (seed_idx * 1009) ^ i)
        harq_rng = random.Random(0x48415251 ^ ck ^ (seed_idx * 2029) ^ i)
        return S2FrameSim(
            img_idx=i, label=m['label'], cluster=m['cluster'], order=orders[i],
            rates=rates, bin_ns=bns, phase=phase, fwd_ge=fwd_ge,
            jit_rng=jit_rng, harq_rng=harq_rng,
            rtt_true_ns=rtt_ms * 1_000_000, policy=pol,
            dpu_ready_ns=dpu_ready_ns, gpu_infer_ns=gpu.gpu_infer_ns,
            credit_window=32, harq_prob=harq_p,
        )

    # Online sequential
    seq_res = []
    for m in sub16:
        s = make_sim(m, 0, '500000', [500_000], 300_000_000_000, False, 60, 'RLC-UM+SR-OOO+Adaptive-SRTT-NACK', 10, 0.0)
        q = s.advance(None)
        while q is not None:
            p = gpu.eval_mask('fire_test', q[0], q[1])
            q = s.advance(p)
        seq_res.append(s.result())

    # Batched frontier
    bat_sims = [make_sim(m, 0, '500000', [500_000], 300_000_000_000, False, 60, 'RLC-UM+SR-OOO+Adaptive-SRTT-NACK', 10, 0.0) for m in sub16]
    bat_res = run_s2_sims_batched(bat_sims, gpu, 'fire_test')
    for a, b in zip(seq_res, bat_res):
        for fld in ('alarm', 'warning_ms', 'tx_packets', 'spurious_retx', 'deliveries'):
            require(a[fld] == b[fld], f'S2-Plus exactness mismatch on {fld}: {a} vs {b}')
    log_msg('  S2-Plus 16-frame sequential vs batched-DES exactness self-test PASSED (0 discrepancies).')

    policies = [
        'RLC-UM+SR-OOO+Fixed-RTO-20ms',
        'RLC-AM-HOL+Adaptive-SRTT',
        'RLC-UM+SR-OOO+Adaptive-SRTT',
        'RLC-UM+SR-OOO+Adaptive-SRTT-NACK',
    ]
    svcs = [
        ('500000', [500_000], 300_000_000_000, False),
        ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns'], True),
    ]
    n_seeds = 2 if smoke_only else 10
    rtts_primary = [20, 60, 100] if smoke_only else [5, 10, 20, 40, 60, 100, 150]
    rtts_extra = [60] if smoke_only else [20, 60, 100]

    experiments = []
    # Regimes: (regime_name, rtts, p_fwd, harq_p)
    regime_specs = [
        ('GE10_Jitter15', rtts_primary, 10, 0.0),
        ('GE15_Jitter15', rtts_extra, 15, 0.0),
        ('GE10_HARQ24ms_p20', rtts_extra, 10, 0.20),
    ]

    for reg_name, rtts, p_fwd, harq_p in regime_specs:
        # Regime-wide Frontier Batching across all services x RTTs x policies x seeds x 64 frames
        all_sims = []
        cell_specs = []
        for svc_name, rates, bns, use_phase in svcs:
            for rtt_ms in rtts:
                pol_offsets = {}
                for pol in policies:
                    off = len(all_sims)
                    sims = [
                        make_sim(m, s_idx, svc_name, rates, bns, use_phase, rtt_ms, pol, p_fwd, harq_p)
                        for s_idx in range(n_seeds)
                        for m in fire_meta
                    ]
                    all_sims.extend(sims)
                    pol_offsets[pol] = (off, len(sims))
                cell_specs.append((svc_name, rtt_ms, pol_offsets))

        all_rows = run_s2_sims_batched(all_sims, gpu, 'fire_test', batch_size=256)

        for svc_name, rtt_ms, pol_offsets in cell_specs:
            rows_by_pol = {}
            for pol in policies:
                off, cnt = pol_offsets[pol]
                rows = all_rows[off:off + cnt]
                rows_by_pol[pol] = rows
                st = summarize_rows(rows)
                st['spurious_retx_mean'] = float(np.mean([r['spurious_retx'] for r in rows]))
                experiments.append(dict(
                    regime=reg_name, service=svc_name, rtt_true_ms=rtt_ms,
                    p_fwd=p_fwd, harq_prob=harq_p, seeds=n_seeds, policy=pol, **st,
                ))

            # Paired CI: SR-OOO+Adaptive-SRTT-NACK vs Fixed-RTO-20ms AND vs RLC-AM-HOL+Adaptive-SRTT
            r_nack = [r for r in rows_by_pol['RLC-UM+SR-OOO+Adaptive-SRTT-NACK'] if r['label'] == 1]
            for cmp_pol in ('RLC-UM+SR-OOO+Fixed-RTO-20ms', 'RLC-AM-HOL+Adaptive-SRTT'):
                r_cmp = [r for r in rows_by_pol[cmp_pol] if r['label'] == 1]
                j_n = [min(r['warning_ms'], 20000.0) if r['alarm'] else 20000.0 for r in r_nack]
                j_c = [min(r['warning_ms'], 20000.0) if r['alarm'] else 20000.0 for r in r_cmp]
                boot = paired_bootstrap([a - b for a, b in zip(j_n, j_c)], [r['cluster'] for r in r_nack], seed=hash64(f'{reg_name}:{svc_name}:{rtt_ms}:{cmp_pol}') & 0xFFFFFFFF)
                experiments[-1].setdefault('paired_nack_minus_comparator_j20', {})[cmp_pol] = dict(
                    mean_ms=boot['mean'], mean_ci95=boot['mean_ci95'], median_ms=boot['median'],
                )
        log_msg(f'  S2-Plus regime {reg_name} finished (gpu uncached={gpu.uncached_calls}, hits={gpu.cache_hits}).')

    return dict(
        exactness_self_test='PASSED (16 frames, 0 discrepancies across alarm/warning_ms/tx_packets/spurious_retx/deliveries)',
        seeds_per_cell=n_seeds,
        panels=experiments,
    )


# ---------------------------------------------------------------------------
# Module S3-Plus: Coupled STOP Loss & Low-Prevalence / TTL / Obstacle Stream
# ---------------------------------------------------------------------------

def run_s3_plus_suite(data, gpu: DualTaskGpuEvaluator, smoke_only: bool):
    log_msg('S3-Plus: Running coupled multi-frame STOP loss & low-prevalence pi / TTL / Obstacle stream...')
    fire_meta = data['fire_meta']
    dw_scores = data['fire_dw_scores']
    obs_meta = data['obs_meta']
    obs_scores = data['obs_dw_scores']
    traces = data['traces']
    frame_ns = int(data['fire_x86_ns'])
    obs_frame_ns = int(data['obs_x86_ns'])

    neg_fire = [m for m in fire_meta if m['label'] == 0]
    pos_fire = [m for m in fire_meta if m['label'] == 1]

    # --- S3-Plus-a: Coupled Multi-Frame STOP Loss (M6-Burst-250ms & S3-Stream-1500ms) ---
    n_stop_seeds = 2 if smoke_only else 10
    p_revs = [0, 20] if smoke_only else [0, 10, 20, 30]
    stop_policies = ['Single-STOP', 'Idempotent-STOP-20ms', 'Idempotent-STOP-20ms+Bitmap']
    svcs_s3 = [
        ('500000', [500_000], 300_000_000_000),
        ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns']),
    ]

    # M6 episodes: 16 four-frame episodes ([pos, neg, pos, neg] staggered 250ms inside episode)
    m6_episodes = []
    p_sorted = sorted(pos_fire, key=lambda r: hash64(r['cluster']))
    n_sorted = sorted(neg_fire, key=lambda r: hash64(r['cluster']))
    for e in range(16):
        m6_episodes.append([p_sorted[2 * e], n_sorted[2 * e], p_sorted[2 * e + 1], n_sorted[2 * e + 1]])

    # Standard S3 64-frame stream (4 x [12 neg + 4 pos], 1500ms)
    s3_stream = []
    nc = pc = 0
    for _ in range(4):
        for _ in range(12):
            s3_stream.append(neg_fire[nc % len(neg_fire)]); nc += 1
        for _ in range(4):
            s3_stream.append(pos_fire[pc % len(pos_fire)]); pc += 1

    stop_loss_panels = []
    caps_s3a = [256] if smoke_only else [64, 256]

    # Exactness unit self-test for S3 coroutine batching vs synchronous eval_mask (4 M6 episodes, cap=64, p_rev=20)
    st_eps = m6_episodes[:4]
    seq_s3 = [
        _run_stream_sequential(
            simulate_stream_episode_gen(
                stream=ep_frames, dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                gpu=gpu, gpu_tag='fire_test',
                rates=[500_000], bin_ns=300_000_000_000, capacity=64, qpolicy='Priority-pushout-TTL',
                interval_ns=250_000_000, ttl_ns=3_000_000_000,
                rev_delay_ns=10_000_000, fwd_delay_ns=10_000_000,
                p_rev=20, stop_policy='Idempotent-STOP-20ms',
                rev_seed=0x4D36 ^ ep_i, phase_ns=0,
            ),
            gpu,
        )
        for ep_i, ep_frames in enumerate(st_eps)
    ]
    bat_s3 = run_stream_episodes_batched(
        [
            simulate_stream_episode_gen(
                stream=ep_frames, dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                gpu=gpu, gpu_tag='fire_test',
                rates=[500_000], bin_ns=300_000_000_000, capacity=64, qpolicy='Priority-pushout-TTL',
                interval_ns=250_000_000, ttl_ns=3_000_000_000,
                rev_delay_ns=10_000_000, fwd_delay_ns=10_000_000,
                p_rev=20, stop_policy='Idempotent-STOP-20ms',
                rev_seed=0x4D36 ^ ep_i, phase_ns=0,
            )
            for ep_i, ep_frames in enumerate(st_eps)
        ],
        gpu, batch_size=256,
    )
    for a, b in zip(seq_s3, bat_s3):
        for fld in ('tpr', 'fpr', 'j20_mean_ms', 'pos_tiles_mean', 'queue_counts'):
            require(a[fld] == b[fld], f'S3-Plus exactness mismatch on {fld}: {a} vs {b}')
    log_msg('  S3-Plus 4-episode sequential vs batched exactness self-test PASSED (0 discrepancies).')

    # Frontier-batched S3-Plus-a across all (svc, cap, p_rev, stop_policy) M6 & S3 coroutines
    s3a_coros = []
    s3a_cells = []
    for svc_name, rates, bns in svcs_s3:
        for cap in caps_s3a:
            for p_rev in p_revs:
                for sp_pol in stop_policies:
                    m6_off = len(s3a_coros)
                    for s_idx in range(n_stop_seeds):
                        for ep_i, ep_frames in enumerate(m6_episodes):
                            ph = 0 if svc_name.isdigit() else (hash64(f'{svc_name}\0{ep_i}') % 2901) * bns
                            s3a_coros.append(simulate_stream_episode_gen(
                                stream=ep_frames, dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                                gpu=gpu, gpu_tag='fire_test',
                                rates=rates, bin_ns=bns, capacity=cap, qpolicy='Priority-pushout-TTL',
                                interval_ns=250_000_000, ttl_ns=3_000_000_000,
                                rev_delay_ns=10_000_000, fwd_delay_ns=10_000_000,
                                p_rev=p_rev, stop_policy=sp_pol,
                                rev_seed=0x4D36 ^ (s_idx * 0x9E3779B1) ^ ep_i,
                                phase_ns=ph,
                            ))
                    m6_n = len(s3a_coros) - m6_off

                    s3_off = len(s3a_coros)
                    for s_idx in range(n_stop_seeds):
                        s3a_coros.append(simulate_stream_episode_gen(
                            stream=s3_stream, dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                            gpu=gpu, gpu_tag='fire_test',
                            rates=rates, bin_ns=bns, capacity=cap, qpolicy='Priority-pushout-TTL',
                            interval_ns=1_500_000_000, ttl_ns=3_000_000_000,
                            rev_delay_ns=10_000_000, fwd_delay_ns=10_000_000,
                            p_rev=p_rev, stop_policy=sp_pol,
                            rev_seed=0x533353 ^ (s_idx * 0x9E3779B1),
                        ))
                    s3_n = len(s3a_coros) - s3_off
                    s3a_cells.append((svc_name, cap, p_rev, sp_pol, m6_off, m6_n, s3_off, s3_n))

    s3a_res = run_stream_episodes_batched(s3a_coros, gpu, batch_size=256)
    for svc_name, cap, p_rev, sp_pol, m6_off, m6_n, s3_off, s3_n in s3a_cells:
        ep_stats = s3a_res[m6_off:m6_off + m6_n]
        tot_pos = sum(x['positive'] for x in ep_stats)
        tot_tp = sum(x['tp'] for x in ep_stats)
        tot_fp = sum(x['fp'] for x in ep_stats)
        tot_neg = sum(x['negative'] for x in ep_stats)
        stop_loss_panels.append(dict(
            workload='M6-Burst-250ms', service=svc_name, capacity=cap,
            p_rev=p_rev, stop_policy=sp_pol, seeds=n_stop_seeds,
            tpr=tot_tp / tot_pos, fpr=tot_fp / tot_neg,
            j20_mean_ms=float(statistics.mean(x['j20_mean_ms'] for x in ep_stats)),
            pos_tiles_mean=float(statistics.mean(x['pos_tiles_mean'] for x in ep_stats)),
            excess_committed_pos_mean=float(statistics.mean(x['excess_committed_pos_mean'] for x in ep_stats)),
            cancelled_stop_mean=float(statistics.mean(x['queue_counts']['cancelled_stop'] for x in ep_stats)),
            stop_ctrl_bytes_pct=float(statistics.mean(x['stop_ctrl_bytes_pct_of_data'] for x in ep_stats)),
        ))

        s3_st = s3a_res[s3_off:s3_off + s3_n]
        stop_loss_panels.append(dict(
            workload='S3-Stream-1500ms', service=svc_name, capacity=cap,
            p_rev=p_rev, stop_policy=sp_pol, seeds=n_stop_seeds,
            tpr=float(statistics.mean(x['tpr'] for x in s3_st)),
            fpr=float(statistics.mean(x['fpr'] for x in s3_st)),
            j20_mean_ms=float(statistics.mean(x['j20_mean_ms'] for x in s3_st)),
            pos_tiles_mean=float(statistics.mean(x['pos_tiles_mean'] for x in s3_st)),
            excess_committed_pos_mean=float(statistics.mean(x['excess_committed_pos_mean'] for x in s3_st)),
            cancelled_stop_mean=float(statistics.mean(x['queue_counts']['cancelled_stop'] for x in s3_st)),
            stop_ctrl_bytes_pct=float(statistics.mean(x['stop_ctrl_bytes_pct_of_data'] for x in s3_st)),
        ))

    log_msg(f'  S3-Plus-a STOP loss panels done ({len(s3a_coros)} episodes batched); running S3-Plus-b prevalence / TTL / Obstacle sweep...')

    # --- S3-Plus-b (i): Low-prevalence duty cycle pi in {0.05, 0.10, 0.25} ---
    def build_stream(pi: float, seed: int):
        rng = random.Random(0x504900 ^ seed ^ int(round(pi * 100)))
        np_shuf = list(neg_fire); rng.shuffle(np_shuf)
        pp_shuf = list(pos_fire); rng.shuffle(pp_shuf)
        seq = []
        ni = pi_i = 0
        if pi == 0.05:
            cycles, n_blk, p_blk = 8, 19, 1
        elif pi == 0.10:
            cycles, n_blk, p_blk = 10, 9, 1
        else:
            cycles, n_blk, p_blk = 4, 12, 4
        for _ in range(cycles):
            for _ in range(n_blk):
                seq.append(np_shuf[ni % len(np_shuf)]); ni += 1
            for _ in range(p_blk):
                seq.append(pp_shuf[pi_i % len(pp_shuf)]); pi_i += 1
        return seq

    qpolicies = ['FIFO', 'Priority-tail', 'Priority-pushout', 'Priority-pushout-TTL']
    n_pi_seeds = 1 if smoke_only else 5
    prevalence_panels = []
    pi_coros = []
    pi_cells = []
    for pi_val in ([0.05, 0.25] if smoke_only else [0.05, 0.10, 0.25]):
        for svc_name, rates, bns in svcs_s3:
            for cap in ([64, 256] if not smoke_only else [256]):
                for qp in qpolicies:
                    off = len(pi_coros)
                    for sd in range(n_pi_seeds):
                        pi_coros.append(simulate_stream_episode_gen(
                            stream=build_stream(pi_val, sd), dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                            gpu=gpu, gpu_tag='fire_test',
                            rates=rates, bin_ns=bns, capacity=cap, qpolicy=qp,
                            interval_ns=1_500_000_000, ttl_ns=3_000_000_000,
                        ))
                    pi_cells.append((pi_val, svc_name, cap, qp, off, n_pi_seeds))

    pi_res = run_stream_episodes_batched(pi_coros, gpu, batch_size=256)
    for pi_val, svc_name, cap, qp, off, n_sd in pi_cells:
        runs = pi_res[off:off + n_sd]
        prevalence_panels.append(dict(
            pi=pi_val, service=svc_name, capacity=cap, policy=qp, seeds=n_sd,
            frames_per_run=len(build_stream(pi_val, 0)),
            tpr=float(statistics.mean(r['tpr'] for r in runs)),
            fpr=float(statistics.mean(r['fpr'] for r in runs)),
            tp_mean_ms=float(statistics.mean(r['tp_mean_ms'] for r in runs if r['tp_mean_ms'] is not None)) if any(r['tp_mean_ms'] is not None for r in runs) else None,
            j20_mean_ms=float(statistics.mean(r['j20_mean_ms'] for r in runs)),
            j20_median_ms=float(statistics.mean(r['j20_median_ms'] for r in runs)),
            pos_tiles_mean=float(statistics.mean(r['pos_tiles_mean'] for r in runs)),
            expired_ttl_mean=float(statistics.mean(r['queue_counts']['expired_ttl'] for r in runs)),
            pushout_mean=float(statistics.mean(r['queue_counts']['pushout_evicts'] for r in runs)),
        ))

    # --- S3-Plus-b (ii): TTL & T_int sensitivity at pi = 0.10, 500 kbps ---
    n_ttl_seeds = 1 if smoke_only else 3
    ttl_panels = []
    tint_panels = []
    sens_coros = []
    ttl_cells = []
    tint_cells = []
    ttl_list_ms = [1500, 3000, None] if smoke_only else [750, 1500, 3000, 5000, 10000, None]
    for cap in ([256] if smoke_only else [64, 256]):
        for ttl_ms in ttl_list_ms:
            off = len(sens_coros)
            for sd in range(n_ttl_seeds):
                sens_coros.append(simulate_stream_episode_gen(
                    stream=build_stream(0.10, sd), dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                    gpu=gpu, gpu_tag='fire_test',
                    rates=[500_000], bin_ns=300_000_000_000, capacity=cap,
                    qpolicy='Priority-pushout' if ttl_ms is None else 'Priority-pushout-TTL',
                    interval_ns=1_500_000_000, ttl_ns=(ttl_ms * 1_000_000 if ttl_ms is not None else 10**14),
                ))
            ttl_cells.append((cap, ttl_ms, off, n_ttl_seeds))

    for cap in ([256] if smoke_only else [64, 256]):
        for tint_ms in ([1000, 1500] if smoke_only else [1000, 1500, 2000]):
            for use_ttl in (False, True):
                ttl_val_ns = 2 * tint_ms * 1_000_000 if use_ttl else 10**14
                off = len(sens_coros)
                for sd in range(n_ttl_seeds):
                    sens_coros.append(simulate_stream_episode_gen(
                        stream=build_stream(0.10, sd), dw_scores=dw_scores, dpu_frame_ns=frame_ns,
                        gpu=gpu, gpu_tag='fire_test',
                        rates=[500_000], bin_ns=300_000_000_000, capacity=cap,
                        qpolicy='Priority-pushout-TTL' if use_ttl else 'Priority-pushout',
                        interval_ns=tint_ms * 1_000_000, ttl_ns=ttl_val_ns,
                    ))
                tint_cells.append((cap, tint_ms, use_ttl, off, n_ttl_seeds))

    sens_res = run_stream_episodes_batched(sens_coros, gpu, batch_size=256)
    for cap, ttl_ms, off, n_sd in ttl_cells:
        runs = sens_res[off:off + n_sd]
        ttl_panels.append(dict(
            sweep='TTL_at_Tint1500ms', pi=0.10, capacity=cap, interval_ms=1500, ttl_ms=ttl_ms, seeds=n_sd,
            tpr=float(statistics.mean(r['tpr'] for r in runs)),
            j20_mean_ms=float(statistics.mean(r['j20_mean_ms'] for r in runs)),
            expired_ttl_mean=float(statistics.mean(r['queue_counts']['expired_ttl'] for r in runs)),
            queue_age_mean_ms=float(statistics.mean(r['queue_age_mean_ms'] for r in runs)),
        ))

    for cap, tint_ms, use_ttl, off, n_sd in tint_cells:
        runs = sens_res[off:off + n_sd]
        tint_panels.append(dict(
            sweep='Tint_with_or_without_TTL', pi=0.10, capacity=cap, interval_ms=tint_ms,
            ttl_ms=(2 * tint_ms if use_ttl else None), seeds=n_sd,
            policy='Priority-pushout-TTL' if use_ttl else 'Priority-pushout',
            tpr=float(statistics.mean(r['tpr'] for r in runs)),
            j20_mean_ms=float(statistics.mean(r['j20_mean_ms'] for r in runs)),
        ))

    # --- S3-Plus-b (iii): Second-Task Obstacle (Collision62, Task 2 MaskAdapter) Continuous Stream ---
    obs_neg = [m for m in obs_meta if m['label'] == 0]
    obs_pos = [m for m in obs_meta if m['label'] == 1]

    def build_obs_stream_exact(seed: int):
        rng = random.Random(0x4F4253 ^ seed)
        ns = list(obs_neg); rng.shuffle(ns)
        ps = list(obs_pos); rng.shuffle(ps)
        seq = []
        ni = pi_i = 0
        for _ in range(3):
            for _ in range(15):
                seq.append(ns[ni % len(ns)]); ni += 1
            for _ in range(5):
                seq.append(ps[pi_i % len(ps)]); pi_i += 1
        seq.append(ns[ni % len(ns)])
        seq.append(ps[pi_i % len(ps)])
        return seq

    n_obs_seeds = 1 if smoke_only else 3
    obs_regimes = [
        ('500000', [500_000], 300_000_000_000, 3000, 6000),
        ('2000000', [2_000_000], 300_000_000_000, 1500, 3000),
        ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns'], 1500, 3000),
        ('500000', [500_000], 300_000_000_000, 1500, 3000),
    ]
    if smoke_only:
        obs_regimes = obs_regimes[1:3]

    obs_panels = []
    obs_coros = []
    obs_cells = []
    for svc_name, rates, bns, tint_ms, ttl_ms in obs_regimes:
        for cap in ([256] if smoke_only else [64, 256]):
            for qp in qpolicies:
                off = len(obs_coros)
                for sd in range(n_obs_seeds):
                    obs_coros.append(simulate_stream_episode_gen(
                        stream=build_obs_stream_exact(sd), dw_scores=obs_scores, dpu_frame_ns=obs_frame_ns,
                        gpu=gpu, gpu_tag='obs_test',
                        rates=rates, bin_ns=bns, capacity=cap, qpolicy=qp,
                        interval_ns=tint_ms * 1_000_000, ttl_ns=ttl_ms * 1_000_000,
                    ))
                obs_cells.append((svc_name, tint_ms, ttl_ms, cap, qp, off, n_obs_seeds))

    obs_res = run_stream_episodes_batched(obs_coros, gpu, batch_size=256)
    for svc_name, tint_ms, ttl_ms, cap, qp, off, n_sd in obs_cells:
        runs = obs_res[off:off + n_sd]
        obs_panels.append(dict(
            task='M4-Obstacle-Collision62', service=svc_name, interval_ms=tint_ms, ttl_ms=ttl_ms,
            capacity=cap, policy=qp, seeds=n_sd,
            tpr=float(statistics.mean(r['tpr'] for r in runs)),
            fpr=float(statistics.mean(r['fpr'] for r in runs)),
            j20_mean_ms=float(statistics.mean(r['j20_mean_ms'] for r in runs)),
            j20_median_ms=float(statistics.mean(r['j20_median_ms'] for r in runs)),
            pos_tiles_mean=float(statistics.mean(r['pos_tiles_mean'] for r in runs)),
            expired_ttl_mean=float(statistics.mean(r['queue_counts']['expired_ttl'] for r in runs)),
        ))

    return dict(
        exactness_self_test='PASSED (4 M6 episodes, sequential vs batched-coroutine GPU: 0 discrepancies)',
        s3_plus_a_stop_loss=stop_loss_panels,
        s3_plus_b_prevalence_sweep=prevalence_panels,
        s3_plus_b_ttl_sensitivity=ttl_panels,
        s3_plus_b_interval_sensitivity=tint_panels,
        s3_plus_b_obstacle_stream=obs_panels,
    )


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--smoke-only', action='store_true')
    args = ap.parse_args()

    t_start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='tmc-p4-') as work_str:
        work = Path(work_str)
        log_msg(f'Starting Phase 4 (smoke_only={args.smoke_only})...')
        env_info = setup_environment(work)
        data = load_all_data(work)

        log_msg('Initializing DualTaskGpuEvaluator on RTX 4090 D (Fire + Obstacle)...')
        gpu = DualTaskGpuEvaluator(data['fire_teacher_pt'], data['obs_adapter_pt'])
        gpu.register_images('fire_test', 1, data['fire_imgs'])
        gpu.register_images('obs_test', 2, data['obs_imgs'])
        _ = gpu.eval_masks_batch('fire_test', [(0, 1), (0, (1 << 256) - 1)])
        _ = gpu.eval_masks_batch('obs_test', [(0, 1), (0, (1 << 256) - 1)])
        log_msg(f'GPU ready: median_infer={gpu.timing_stats["median_ms"]:.3f} ms')
        prefetch_single_frame_orders(data, gpu)

        t0 = time.monotonic()
        a1 = run_a1_archive_and_selector_audit(data)
        t_a1 = time.monotonic() - t0

        t0 = time.monotonic()
        b3a = run_b3a_host_pacer_bench(data, gpu, env_info['core_topology'], work, args.smoke_only)
        t_b3a = time.monotonic() - t0

        t0 = time.monotonic()
        b3b = run_b3b_etf_lookahead_sweep(data, gpu)
        t_b3b = time.monotonic() - t0

        t0 = time.monotonic()
        s2_plus = run_s2_plus_sweep(data, gpu, args.smoke_only)
        t_s2 = time.monotonic() - t0

        t0 = time.monotonic()
        s3_plus = run_s3_plus_suite(data, gpu, args.smoke_only)
        t_s3 = time.monotonic() - t0

        payload = dict(
            generated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            smoke_only=args.smoke_only,
            elapsed_seconds=round(time.monotonic() - t_start, 2),
            stage_timings_seconds=dict(
                A1=round(t_a1, 2), B3a=round(t_b3a, 2), B3b=round(t_b3b, 2),
                S2_Plus=round(t_s2, 2), S3_Plus=round(t_s3, 2),
            ),
            environment=env_info,
            gpu_evaluator=dict(
                timing_ms=gpu.timing_stats,
                uncached_calls=gpu.uncached_calls,
                cache_hits=gpu.cache_hits,
                batch_audit=gpu.batch_audit,
            ),
            A1=a1,
            B3=dict(B3a_real_host_pacer=b3a, B3b_etf_lookahead=b3b),
            S2_Plus=s2_plus,
            S3_Plus=s3_plus,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')

        raw_bytes = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        b64_payload = base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode('ascii')
        print('===TMC_PHASE4_GZIP_B64_BEGIN===', flush=True)
        for off in range(0, len(b64_payload), 120):
            print(b64_payload[off:off + 120], flush=True)
        print('===TMC_PHASE4_GZIP_B64_END===', flush=True)


if __name__ == '__main__':
    main()
