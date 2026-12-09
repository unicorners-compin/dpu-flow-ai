#!/usr/bin/env python3
"""IEEE TMC Phase 1 experimental & simulation suite on node02 + dual Octeon TX2 DPUs.

Runs strictly without modifying $TILENIC_DATA_ROOT or hardware VFIO/netdev state:
  B1: User-space Marvell Octeon TX2 ARMv8 microbenchmarks on DPU2 (.53) & DPU1 (.52).
  S1: Reverse STOP loss sweep (Single-STOP vs Idempotent-STOP-20ms) on M1 & M2 (+ joint loss check).
  S2: Wireless RTT mismatch sweep (Fixed-RTO-20ms vs RFC6298+Karn Adaptive-SRTT) on 500k & U2.
  S3: Continuous 64-frame low-duty-cycle stream with bounded overflow queues + TTL aging + STOP cancel.
  S4: Same-GPU RTX 4090 D Task A verification + val-calibrated & test-oracle Matched-FPR Full baselines.
"""
import argparse
import ast
import collections
import csv
import ctypes
import glob
import hashlib
import heapq
import json
import math
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('TILENIC_DATA_ROOT', './data'))
DEFAULT_OUT = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase1-full.json'
OFFSETS = ((1, 1), (3, 3), (1, 3), (3, 1), (0, 0), (2, 2), (0, 2), (2, 0),
           (1, 0), (3, 2), (1, 2), (3, 0), (0, 1), (2, 3), (0, 3), (2, 1))
W0_ORDER = [(4 * y + a) * 16 + 4 * x + b for a, b in OFFSETS for y in range(4) for x in range(4)]
HORIZON_NS = 20_000_000_000
BIN_NS = 20_000_000
DATA_WIRE_BYTES = 866
DATA_WIRE_BITS = DATA_WIRE_BYTES * 8  # 6928 bits
CTRL_WIRE_BYTES = 98
ALARM_THRESHOLD = 0.80


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def cluster_key(cluster: str) -> int:
    return int.from_bytes(hashlib.sha256(cluster.encode()).digest()[:8], 'big')


class GEChannel:
    """Exact TilNIC Gilbert-Elliott Markov channel supporting percent in [0, 100)."""

    def __init__(self, seed: int, key: int, percent: int):
        if not (0 <= percent < 100):
            raise ValueError(f'invalid GE percent: {percent}')
        self.seed = seed & 0xFFFFFFFFFFFFFFFF
        self.key = key & 0xFFFFFFFFFFFFFFFF
        self.percent = int(percent)
        if self.percent == 0:
            self.bad = 0
        else:
            init_draw = mix64(self.seed ^ self.key ^ 0x4745494E4954)
            self.bad = int(init_draw * 100 < self.percent * (1 << 64))

    def next(self, rank: int, attempt: int) -> int:
        if self.percent == 0:
            return 0
        lost = self.bad
        u = mix64(self.seed ^ self.key ^ mix64(rank) ^ mix64(attempt << 32) ^ 0x47455452414E)
        if self.bad:
            if u * 4 < (1 << 64):
                self.bad = 0
        elif u * (4 * (100 - self.percent)) < self.percent * (1 << 64):
            self.bad = 1
        return lost


def trace_deadline(rates, bin_ns: int, start_ns: int, bits: int, phase_ns: int = 0) -> int:
    """Exact integral deadline over piecewise-constant rate bins."""
    n = len(rates)
    if n == 1:
        r = rates[0]
        if r <= 0:
            raise ValueError('zero constant rate')
        return start_ns + (bits * 1_000_000_000 + r - 1) // r
    total_ns = n * bin_ns
    t = start_ns
    rem_num = bits * 1_000_000_000
    guard = 0
    while rem_num > 0:
        guard += 1
        if guard > n * 16:
            raise ValueError('trace stalled with insufficient nonzero capacity')
        pos = (phase_ns + t) % total_ns
        idx = pos // bin_ns
        in_bin_rem = bin_ns - (pos % bin_ns)
        r = rates[idx]
        if r <= 0:
            t += in_bin_rem
            continue
        can_send = r * in_bin_rem
        if can_send >= rem_num:
            dt = (rem_num + r - 1) // r
            return t + dt
        rem_num -= can_send
        t += in_bin_rem
    return t


def wilcoxon_exact(differences):
    import numpy as np
    vals = np.asarray(differences, dtype=float)
    vals = vals[vals != 0]
    if len(vals) == 0:
        return dict(n_nonzero=0, w_min=0.0, p_two_sided=1.0)
    order = np.argsort(np.abs(vals))
    ranks = np.empty(len(vals), int)
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and abs(vals[order[j]]) == abs(vals[order[i]]):
            j += 1
        ranks[order[i:j]] = i + 1 + j
        i = j
    counts = [1] + [0] * int(ranks.sum())
    used = 0
    for w in ranks:
        wi = int(w)
        for total in range(used, -1, -1):
            counts[total + wi] += counts[total]
        used += wi
    obs = int(ranks[vals > 0].sum())
    lo = sum(counts[:obs + 1])
    hi = sum(counts[obs:])
    p = min(1.0, 2.0 * min(lo, hi) / (1 << len(vals)))
    return dict(n_nonzero=int(len(vals)), w_min=float(min(obs, used - obs) / 2.0), p_two_sided=float(p))


def mcnemar_exact(a, b):
    n01 = sum((not x) and bool(y) for x, y in zip(a, b))
    n10 = sum(bool(x) and (not y) for x, y in zip(a, b))
    n = n01 + n10
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / (1 << n)) if n else 1.0
    return dict(n01=n01, n10=n10, p_two_sided=float(p))


def paired_bootstrap(differences, units, seed: int, repetitions: int = 10000):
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
    tp = [r['warning_ms'] for r in pos if r['alarm']]
    j = [min(r['warning_ms'], horizon_ms) if r['alarm'] else horizon_ms for r in pos]
    tiles_key = 'deliveries' if 'deliveries' in rows[0] else ('tiles' if 'tiles' in rows[0] else None)
    out = dict(
        frames=len(rows),
        positive=len(pos),
        negative=len(neg),
        tp=len(tp),
        fn=len(pos) - len(tp),
        fp=sum(1 for r in neg if r['alarm']),
        tn=sum(1 for r in neg if not r['alarm']),
        tpr=float(len(tp) / len(pos)) if pos else None,
        fpr=float(sum(1 for r in neg if r['alarm']) / len(neg)) if neg else None,
        tp_mean_ms=float(np.mean(tp)) if tp else None,
        tp_median_ms=float(np.median(tp)) if tp else None,
        tp_p90_ms=float(np.percentile(tp, 90)) if tp else None,
        j20_mean_ms=float(np.mean(j)) if j else None,
        j20_median_ms=float(np.median(j)) if j else None,
    )
    if tiles_key:
        out['pos_tiles_mean'] = float(np.mean([r[tiles_key] for r in pos])) if pos else None
        out['tp_tiles_mean'] = float(np.mean([r[tiles_key] for r in pos if r['alarm']])) if tp else None
    if 'tx_packets' in rows[0]:
        out['tx_packets_mean'] = float(np.mean([r['tx_packets'] for r in rows]))
    if 'bytes_tx' in rows[0]:
        out['bytes_tx_mean'] = float(np.mean([r['bytes_tx'] for r in rows]))
        full_frame_bytes = 256 * DATA_WIRE_BYTES
        out['bytes_saved_vs_full_pct'] = float(100.0 * (1.0 - out['bytes_tx_mean'] / full_frame_bytes))
    if 'completion_ms' in rows[0]:
        comp = [r['completion_ms'] for r in rows]
        out['completion_ms_mean'] = float(np.mean(comp))
        out['completion_ms_p90'] = float(np.percentile(comp, 90))
    return out


def setup_environment(work: Path):
    """Assert GPU 1 exclusivity, SSH secret/paramiko availability, and isolated config dirs."""
    if not os.environ.get('DPU_SSH_PASSWORD'):
        raise RuntimeError('DPU_SSH_PASSWORD environment variable is required')

    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    yolo_cfg = work / 'yolo-cfg'
    mpl_cfg = work / 'mpl-cfg'
    yolo_cfg.mkdir(parents=True, exist_ok=True)
    mpl_cfg.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg)
    os.environ['MPLCONFIGDIR'] = str(mpl_cfg)
    os.environ['OMP_NUM_THREADS'] = '1'

    if not DATA_ROOT.exists():
        raise RuntimeError(f'Missing DATA_ROOT: {DATA_ROOT}')

    try:
        import paramiko  # noqa: F401
        paramiko_mode = 'in_process'
    except ImportError:
        sys_py = os.environ.get('TMC_SYSTEM_PYTHON', '/usr/bin/python3')
        chk = subprocess.run([sys_py, '-c', 'import paramiko'], capture_output=True, text=True)
        if chk.returncode != 0:
            raise RuntimeError(f'paramiko unavailable in-process and in {sys_py}: {chk.stderr.strip()}')
        paramiko_mode = f'subprocess:{sys_py}'

    smi_all = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,name,memory.used', '--format=csv,noheader'],
        text=True,
    ).strip()
    apps_gpu1 = ''
    for attempt in range(6):
        apps_gpu1 = subprocess.check_output(
            ['nvidia-smi', '--id=1', '--query-compute-apps=pid', '--format=csv,noheader'],
            text=True,
        ).strip()
        if not apps_gpu1:
            break
        if attempt < 5:
            time.sleep(2)
    if apps_gpu1:
        raise RuntimeError(f'GPU 1 is not exclusive! Active compute PIDs: {apps_gpu1}')

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Unexpected CUDA view under CUDA_VISIBLE_DEVICES=1: avail={torch.cuda.is_available()}, count={torch.cuda.device_count()}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    gpu_name = torch.cuda.get_device_name(0)
    raw_links = json.loads(subprocess.check_output(['ip', '-j', 'link'], text=True))
    skip_prefixes = ('br-', 'docker', 'veth', 'virbr', 'onebr')
    host_nonbridge_links = [
        dict(
            ifname=item.get('ifname'),
            operstate=item.get('operstate'),
            flags=item.get('flags'),
            address=item.get('address'),
            mtu=item.get('mtu'),
            link_type=item.get('link_type'),
        )
        for item in raw_links
        if not any((item.get('ifname') or '').startswith(p) for p in skip_prefixes)
    ]
    return dict(
        python_executable=sys.executable,
        paramiko_mode=paramiko_mode,
        nvidia_smi_all=smi_all.splitlines(),
        gpu1_compute_pids=apps_gpu1,
        cuda_visible_device_name=gpu_name,
        torch_version=torch.__version__,
        host_nonbridge_links=host_nonbridge_links,
    )


def extract_coordinator_c() -> str:
    src = (REPO_ROOT / 'scripts/run_tilenic_stage3_supplement.py').read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == 'COORDINATOR':
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str):
                        return val
    raise RuntimeError('COORDINATOR string literal not found in run_tilenic_stage3_supplement.py')


def build_local_libs(work: Path):
    """Compile local x86_64 family.so and coordinator.so."""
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
    coord_c = work / 'coordinator.c'
    coord_code = extract_coordinator_c()
    coord_c.write_text('#define _POSIX_C_SOURCE 200809L\n' + coord_code + '\n')
    coord_so = work / 'coordinator.so'
    subprocess.run(
        ['cc', '-O3', '-std=c11', '-ffp-contract=off', '-fPIC', '-shared', str(coord_c), '-o', str(coord_so), '-lm'],
        check=True,
    )

    fam = ctypes.CDLL(str(family_so))
    fam.family_open.argtypes = [ctypes.c_char_p]
    fam.family_open.restype = ctypes.c_void_p
    fam.family_close.argtypes = [ctypes.c_void_p]
    fam.family_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]

    coord = ctypes.CDLL(str(coord_so))
    coord.contig.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    coord.bench_init.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_uint]
    coord.bench_init.restype = ctypes.c_uint64
    coord.bench.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_uint]
    coord.bench.restype = ctypes.c_uint64
    return fam, coord, coord_c


def _is_scorev01(path: Path) -> bool:
    with path.open('rb') as f:
        return f.read(8) == b'SCOREV01'


def _pick_canonical(directory: Path, arch: str, preferred_stem: str) -> Path:
    pref = directory / f'{preferred_stem}.bin'
    if pref.is_file() and _is_scorev01(pref):
        return pref
    for p in sorted(directory.glob(f'{arch}-s*.bin')):
        if not p.stem.endswith('-dpu-scores') and _is_scorev01(p):
            return p
    raise FileNotFoundError(f'Canonical SCOREV01 scorer missing for {arch} in {directory}')


def discover_models():
    ms_dir = DATA_ROOT / 'results/issue-24/artifacts/model-selection-20261021'
    obs_dir = DATA_ROOT / 'results/issue-24/artifacts/obstacle-model-selection-20261021'
    models = {}
    for arch in ('bnn', 'depthwise_int8', 'int8', 'fp32'):
        p = _pick_canonical(ms_dir, arch, f'{arch}-s2419')
        models[f'fire:{p.stem}'] = p
    obs_prefs = {
        'bnn': 'bnn-s2420',
        'depthwise_int8': 'depthwise_int8-s2421',
        'int8': 'int8-s2420',
        'fp32': 'fp32-s2420',
    }
    for arch, pref in obs_prefs.items():
        p = _pick_canonical(obs_dir, arch, pref)
        models[f'obs:{p.stem}'] = p
    if 'fire:bnn-s2419' not in models or 'fire:depthwise_int8-s2419' not in models or len(models) != 8:
        raise RuntimeError(f'Unexpected canonical model set: {list(models.keys())}')
    return models


def load_datasets_and_traces():
    import numpy as np
    artifacts = DATA_ROOT / 'results/issue-24/artifacts'
    ms_dir = artifacts / 'model-selection-20261021'
    ref_dir = artifacts / 'semantic-v1-dpu-20261017/reference'
    st1_dir = artifacts / 'tilenic-redesign-20261106/stage1-attempt04'
    s23_dir = artifacts / 'tilenic-redesign-20261106/stage23-archive-20261106'

    selection = json.loads((ms_dir / 'selection.json').read_text())
    canvases = np.load(ref_dir / 'canvases.npz')['images']
    m1_images = np.load(st1_dir / 'm1-images.npy')
    if m1_images.shape != (64, 256, 256, 3):
        raise ValueError(f'Unexpected m1-images shape: {m1_images.shape}')

    # Index selection rows by canvas_sha256 for zero-ambiguity matching
    sel_by_sha = {r['canvas_sha256']: r for r in selection}
    test_meta = []
    for i in range(len(m1_images)):
        digest = sha256_bytes(m1_images[i].tobytes())
        r = sel_by_sha[digest]
        if r['split'] != 'test':
            raise ValueError(f'm1-images[{i}] matched non-test split {r["split"]}')
        test_meta.append(dict(img_idx=i, **r))

    val_rows = [r for r in selection if r['split'] == 'val']
    val_images = np.empty((len(val_rows), 256, 256, 3), dtype=np.uint8)
    for idx, r in enumerate(val_rows):
        im = canvases[r['reference_index']]
        if sha256_bytes(im.tobytes()) != r['canvas_sha256']:
            raise ValueError(f'val canvas sha mismatch at ref {r["reference_index"]}')
        val_images[idx] = im

    # Load dynamic traces (prefer stage23 txt traces; fallback to stage2-cpu json traces; fallback to uav_trace)
    traces = {}
    txt_candidates = list((artifacts / 'tilenic-redesign-20261106').glob('**/traces/*.txt'))
    json_candidates = list((artifacts / 'tilenic-redesign-20261106').glob('**/traces/*.json'))
    for p in sorted(txt_candidates):
        if p.stem in ('E1-250k', 'E2-1M', 'U1-3GPP-LOS', 'U2-3GPP-Obstructed'):
            tokens = p.read_text().split()
            cnt = int(tokens[1])
            bns = int(tokens[2])
            rates = [int(x) for x in tokens[3:]]
            if len(rates) == cnt:
                traces[p.stem] = dict(bin_ns=bns, rates=rates, source=str(p), sha256=sha256_file(p))
    for p in sorted(json_candidates):
        if p.stem in ('E1-250k', 'E2-1M', 'U1-3GPP-LOS', 'U2-3GPP-Obstructed') and p.stem not in traces:
            obj = json.loads(p.read_text())
            if 'rates_bps' in obj and 'bin_ns' in obj:
                traces[p.stem] = dict(bin_ns=int(obj['bin_ns']), rates=[int(x) for x in obj['rates_bps']], source=str(p), sha256=sha256_file(p))

    if 'U2-3GPP-Obstructed' not in traces or 'U1-3GPP-LOS' not in traces:
        sys.path.insert(0, str(REPO_ROOT / 'scripts'))
        from prepare_tilenic_traces import uav_trace
        for name, ob, sd in [('U1-3GPP-LOS', False, 3677701), ('U2-3GPP-Obstructed', True, 3677702)]:
            if name not in traces:
                rates, _ = uav_trace(ob, 120, sd)
                traces[name] = dict(bin_ns=BIN_NS, rates=[int(x) for x in rates], source='regenerated_tr36777', sha256=None)

    # Load archived all-frames.csv and check optional stage1/2/3 raw artifacts
    all_frames_csv = s23_dir / 'analysis/all-frames.csv'
    archived_rows = []
    with all_frames_csv.open('r', newline='') as f:
        for r in csv.DictReader(f):
            archived_rows.append(r)

    task_a_files = sorted(str(p) for p in artifacts.glob('**/task-a.json'))
    raw_s1_batches = sorted((artifacts / 'tilenic-redesign-20261106/stage1-attempt04').glob('M1-*'))

    teacher_pt = ms_dir / 'teacher.pt'
    return dict(
        test_images=m1_images,
        test_meta=test_meta,
        val_images=val_images,
        val_meta=val_rows,
        traces=traces,
        archived_rows=archived_rows,
        task_a_files=task_a_files,
        raw_s1_batch_count=len(raw_s1_batches),
        teacher_pt=teacher_pt,
    )


def summarize_archived_csv(archived_rows):
    by_group = collections.defaultdict(list)
    for r in archived_rows:
        key = (r['module'], r['service'], r.get('percent', '0'), r['method'])
        alarm = r['alarm'] == 'True'
        label = int(r['label'])
        w_ms = float(r['warning_ms']) if r['warning_ms'] not in ('', 'None', 'null') else None
        tiles = None
        for k in ('deliveries', 'tiles'):
            if r.get(k) not in (None, '', 'None', 'null'):
                tiles = int(r[k])
                break
        by_group[key].append(dict(
            cluster=r['cluster'],
            label=label,
            alarm=alarm,
            warning_ms=w_ms,
            completion_ms=float(r['completion_ms']),
            tiles=tiles if tiles is not None else 0,
        ))
    summary = {}
    for (mod, svc, pct, meth), rows in sorted(by_group.items()):
        if mod in ('M1', 'M2', 'M3', 'M5', 'M6') and ('DW-INT8' in meth or 'BNN' in meth or meth in ('Full', 'Raster-Early')):
            summary[f'{mod}|{svc}|{pct}%|{meth}'] = summarize_rows(rows)
    return summary


B1_C_SOURCE = r"""
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *(*fn_open_t)(const char *);
typedef void (*fn_close_t)(void *);
typedef void (*fn_batch_t)(void *, const uint8_t *, const uint32_t *, float *, uint32_t);
typedef void (*fn_contig_t)(const float *, double, double, uint32_t *);
typedef void (*fn_cinit_t)(const float *, float, float *, float *, int *, uint32_t *);
typedef uint32_t (*fn_cstep_t)(float *, float *, int *, int, float);
typedef uint64_t (*fn_binit_t)(const float *, double, unsigned);
typedef uint64_t (*fn_bench_t)(const float *, double, double, unsigned);

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int bench_coord(const char *so_path, const char *label, const float *all_scores, unsigned n_imgs) {
    void *h = dlopen(so_path, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen %s failed: %s\n", so_path, dlerror()); return 1; }
    fn_binit_t f_binit = (fn_binit_t)dlsym(h, "bench_init");
    fn_bench_t f_bench = (fn_bench_t)dlsym(h, "bench");
    fn_cinit_t f_cinit = (fn_cinit_t)dlsym(h, "contig_init");
    fn_cstep_t f_cstep = (fn_cstep_t)dlsym(h, "contig_step");
    if (!f_binit || !f_bench || !f_cinit || !f_cstep) { fprintf(stderr, "missing coord symbols\n"); return 2; }

    /* Warmup */
    (void)f_binit(all_scores, 0.0, 200);
    (void)f_bench(all_scores, 0.0, 0.5, 200);

    uint64_t *init_samples = calloc(n_imgs, sizeof(uint64_t));
    uint64_t *full_samples = calloc(n_imgs, sizeof(uint64_t));
    uint64_t *step_samples = calloc(n_imgs, sizeof(uint64_t));
    const unsigned iters = 250;
    float base[256], rmax[256];
    int rbest[256];

    for (unsigned i = 0; i < n_imgs; i++) {
        const float *s = all_scores + (size_t)i * 256;
        uint64_t t0 = f_binit(s, 0.0, iters);
        uint64_t t1 = f_bench(s, 0.0, 0.5, iters);
        init_samples[i] = t0 / iters;
        full_samples[i] = t1 / iters;

        /* Direct measurement of 255 contig_step calls inside one loop */
        uint64_t acc_step = 0;
        for (unsigned k = 0; k < iters; k++) {
            uint32_t first = 0;
            f_cinit(s, 0.0f, base, rmax, rbest, &first);
            int prev = (int)first;
            uint64_t s0 = now_ns();
            for (int step = 1; step < 256; step++) {
                prev = (int)f_cstep(base, rmax, rbest, prev, 0.5f);
            }
            uint64_t s1 = now_ns();
            acc_step += (s1 - s0);
        }
        step_samples[i] = acc_step / iters;
    }

    qsort(init_samples, n_imgs, sizeof(uint64_t), cmp_u64);
    qsort(full_samples, n_imgs, sizeof(uint64_t), cmp_u64);
    qsort(step_samples, n_imgs, sizeof(uint64_t), cmp_u64);

    uint64_t init_med = init_samples[n_imgs / 2];
    uint64_t full_med = full_samples[n_imgs / 2];
    uint64_t full_p90 = full_samples[(n_imgs * 90) / 100];
    uint64_t step_med = step_samples[n_imgs / 2];
    uint64_t step_p90 = step_samples[(n_imgs * 90) / 100];
    double init_sum = 0, full_sum = 0, step_sum = 0;
    for (unsigned i = 0; i < n_imgs; i++) {
        init_sum += (double)init_samples[i];
        full_sum += (double)full_samples[i];
        step_sum += (double)step_samples[i];
    }
    printf("COORD %s init_med_ns=%llu init_mean_ns=%.2f full256_med_ns=%llu full256_p90_ns=%llu full256_mean_ns=%.2f step255_med_ns=%llu step255_p90_ns=%llu per_step_diff_med_ns=%.2f per_step_direct_med_ns=%.2f\n",
           label,
           (unsigned long long)init_med, init_sum / n_imgs,
           (unsigned long long)full_med, (unsigned long long)full_p90, full_sum / n_imgs,
           (unsigned long long)step_med, (unsigned long long)step_p90,
           ((double)full_med - (double)init_med) / 255.0,
           (double)step_med / 255.0);

    free(init_samples); free(full_samples); free(step_samples);
    dlclose(h);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) return 1;
    const char *coord_port = argv[1];
    const char *coord_nat = argv[2];
    const char *fam_so = argv[3];
    const char *tiles_bin = argv[4];
    const char *scores_in_bin = argv[5];
    const char *dump_out_bin = argv[6];

    const unsigned n_imgs = 64, n_tiles = 256;
    size_t tiles_bytes = (size_t)n_imgs * n_tiles * 768;
    uint8_t *tiles = malloc(tiles_bytes);
    FILE *ft = fopen(tiles_bin, "rb");
    if (!ft || fread(tiles, 1, tiles_bytes, ft) != tiles_bytes) return 2;
    fclose(ft);

    float *x86_scores = malloc((size_t)n_imgs * n_tiles * sizeof(float));
    FILE *fs = fopen(scores_in_bin, "rb");
    if (!fs || fread(x86_scores, sizeof(float), (size_t)n_imgs * n_tiles, fs) != (size_t)n_imgs * n_tiles) return 3;
    fclose(fs);

    if (bench_coord(coord_port, "portable", x86_scores, n_imgs)) return 4;
    if (bench_coord(coord_nat, "native", x86_scores, n_imgs)) return 5;

    /* Verify contig orders using both portable and native builds + score/benchmark all models */
    void *hf = dlopen(fam_so, RTLD_NOW);
    void *hc = dlopen(coord_nat, RTLD_NOW);
    if (!hf || !hc) return 6;
    fn_open_t f_open = (fn_open_t)dlsym(hf, "family_open");
    fn_close_t f_close = (fn_close_t)dlsym(hf, "family_close");
    fn_batch_t f_batch = (fn_batch_t)dlsym(hf, "family_batch");
    fn_contig_t f_contig = (fn_contig_t)dlsym(hc, "contig");

    uint32_t ids[256];
    for (unsigned t = 0; t < 256; t++) ids[t] = t;

    float *dpu_scores = calloc((size_t)n_imgs * n_tiles, sizeof(float));
    uint32_t *dpu_orders = calloc((size_t)n_imgs * 3 * n_tiles, sizeof(uint32_t));
    const double gammas[3] = {0.0, 0.5, 1.0};
    const double betas[3] = {0.5, 0.5, 1.0};

    for (int a = 7; a < argc; a++) {
        const char *spec = argv[a];
        const char *eq = strchr(spec, '=');
        if (!eq) continue;
        char name[128];
        size_t nlen = (size_t)(eq - spec);
        if (nlen >= sizeof(name)) nlen = sizeof(name) - 1;
        memcpy(name, spec, nlen);
        name[nlen] = 0;
        const char *mpath = eq + 1;
        void *m = f_open(mpath);
        if (!m) { fprintf(stderr, "family_open failed: %s\n", mpath); return 7; }

        float tmp[256];
        uint64_t w0_t0 = now_ns();
        f_batch(m, tiles, ids, tmp, 256);
        uint64_t w0_ns = now_ns() - w0_t0;
        f_batch(m, tiles, ids, tmp, 256);

        uint64_t frame_ns[64];
        const int repeats = (w0_ns > 20000000ULL) ? 2 : 5;
        for (unsigned i = 0; i < n_imgs; i++) {
            const uint8_t *im = tiles + (size_t)i * 256 * 768;
            uint64_t t0 = now_ns();
            for (int r = 0; r < repeats; r++) {
                f_batch(m, im, ids, tmp, 256);
            }
            uint64_t t1 = now_ns();
            frame_ns[i] = (t1 - t0) / (uint64_t)repeats;
            if (strcmp(name, "fire:depthwise_int8-s2419") == 0) {
                memcpy(dpu_scores + (size_t)i * 256, tmp, 256 * sizeof(float));
                for (int p = 0; p < 3; p++) {
                    f_contig(tmp, gammas[p], betas[p], dpu_orders + ((size_t)i * 3 + p) * 256);
                }
            }
        }
        qsort(frame_ns, n_imgs, sizeof(uint64_t), cmp_u64);
        double f_sum = 0;
        for (unsigned i = 0; i < n_imgs; i++) f_sum += (double)frame_ns[i];
        printf("MODEL %s frame_med_ns=%llu frame_p90_ns=%llu frame_mean_ns=%.2f tile_med_ns=%.2f repeats=%d\n",
               name,
               (unsigned long long)frame_ns[n_imgs / 2],
               (unsigned long long)frame_ns[(n_imgs * 90) / 100],
               f_sum / n_imgs,
               (double)frame_ns[n_imgs / 2] / 256.0,
               repeats);
        f_close(m);
    }

    FILE *fo = fopen(dump_out_bin, "wb");
    if (!fo) return 8;
    fwrite(dpu_scores, sizeof(float), (size_t)n_imgs * n_tiles, fo);
    fwrite(dpu_orders, sizeof(uint32_t), (size_t)n_imgs * 3 * n_tiles, fo);
    fclose(fo);
    free(tiles); free(x86_scores); free(dpu_scores); free(dpu_orders);
    dlclose(hc); dlclose(hf);
    return 0;
}
"""


def _parse_kv_line(tokens):
    d = {}
    for tok in tokens:
        k, v = tok.split('=', 1)
        d[k] = float(v) if '.' in v else int(v)
    return d


def _dpu_ssh_worker(spec_path: Path, out_path: Path):
    """Run user-space B1 benchmark on one DPU host (uses stdlib + paramiko only)."""
    import paramiko

    spec = json.loads(spec_path.read_text())
    host = spec['host']
    pw = os.environ.get('DPU_SSH_PASSWORD', '')
    if not pw:
        raise RuntimeError('DPU_SSH_PASSWORD environment variable is required for B1')

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, username='admin', password=pw, timeout=20, allow_agent=False, look_for_keys=False)
    rem = None
    try:
        def run_sh(cmd: str, timeout_s: float = 240.0):
            _, stdout, stderr = cli.exec_command(cmd, timeout=20)
            ch = stdout.channel
            out_chunks, err_chunks = [], []
            deadline = time.monotonic() + timeout_s
            while True:
                while ch.recv_ready():
                    out_chunks.append(ch.recv(65536).decode(errors='replace'))
                while ch.recv_stderr_ready():
                    err_chunks.append(ch.recv_stderr(65536).decode(errors='replace'))
                if ch.exit_status_ready():
                    break
                if time.monotonic() > deadline:
                    ch.close()
                    raise TimeoutError(f'{host} cmd timed out after {timeout_s}s: {cmd}')
                time.sleep(0.05)
            while ch.recv_ready():
                out_chunks.append(ch.recv(65536).decode(errors='replace'))
            while ch.recv_stderr_ready():
                err_chunks.append(ch.recv_stderr(65536).decode(errors='replace'))
            rc = ch.recv_exit_status()
            out = ''.join(out_chunks)
            err = ''.join(err_chunks)
            if rc != 0:
                raise RuntimeError(f'{host} cmd failed ({rc}): {cmd}\nSTDOUT:{out}\nSTDERR:{err}')
            return out, err

        run_sh("pkill -u admin -x tmc_b1_bench || true; rm -rf /tmp/tmc-b1-* || true", timeout_s=20)
        rem = run_sh('mktemp -d /tmp/tmc-b1-XXXXXX', timeout_s=20)[0].strip()

        sf = cli.open_sftp()
        try:
            for loc, rel in spec['uploads']:
                sf.put(loc, f'{rem}/{rel}')
            model_args = []
            for mname, loc, rname in spec['model_uploads']:
                sf.put(loc, f'{rem}/{rname}')
                model_args.append(f'{mname}={rem}/{rname}')
        finally:
            sf.close()

        cpu_probe, _ = run_sh(
            'lscpu | egrep "Architecture|Model name|CPU\\(s\\)|On-line" || uname -a; '
            'cat /sys/devices/system/cpu/isolated || true',
            timeout_s=20,
        )
        compile_cmd = (
            f'cd {rem} && '
            'cc -O3 -D_POSIX_C_SOURCE=200809L -std=c11 -ffp-contract=off -fPIC -shared coordinator.c -o coordinator_portable.so -lm && '
            'cc -O3 -mcpu=native -D_POSIX_C_SOURCE=200809L -std=c11 -ffp-contract=off -fPIC -shared coordinator.c -o coordinator_native.so -lm && '
            'cc -O3 -mcpu=native -std=c11 -ffp-contract=off -fPIC -shared scorer_family.c scorer_family_api.c -o family_dpu.so -lm && '
            'cc -O3 -mcpu=native -std=c11 tmc_b1_bench.c -o tmc_b1_bench -ldl -lm'
        )
        run_sh(compile_cmd, timeout_s=120)

        try:
            run_sh('taskset -c 14 true', timeout_s=15)
            pinned_core = 14
            pin_prefix = 'taskset -c 14 '
        except Exception:
            pinned_core = None
            pin_prefix = ''
        args_quoted = ' '.join(f"'{a}'" for a in model_args)
        bench_cmd = (
            f'cd {rem} && {pin_prefix}./tmc_b1_bench '
            f'{rem}/coordinator_portable.so {rem}/coordinator_native.so {rem}/family_dpu.so '
            f'{rem}/tiles.bin {rem}/x86_scores.bin {rem}/dump_out.bin {args_quoted}'
        )
        bench_out, _ = run_sh(bench_cmd, timeout_s=300)

        sf = cli.open_sftp()
        try:
            sf.get(f'{rem}/dump_out.bin', spec['local_dump'])
        finally:
            sf.close()

        out_path.write_text(json.dumps(dict(
            pinned_core=pinned_core,
            cpu_probe=cpu_probe,
            bench_out=bench_out,
        )))
    finally:
        if rem:
            try:
                cli.exec_command(f'rm -rf {rem}', timeout=30)
            except Exception:
                pass
        cli.close()


def run_b1_dpu_microbench(test_images, fam, coord, coord_c: Path, models):
    """B1: Compile and run strictly user-space ARMv8 microbenchmarks on .53 and .52."""
    import numpy as np

    pw = os.environ.get('DPU_SSH_PASSWORD', '')
    if not pw:
        raise RuntimeError('DPU_SSH_PASSWORD environment variable is required for B1')

    try:
        import paramiko  # noqa: F401
        has_paramiko = True
    except ImportError:
        has_paramiko = False
    sys_py = os.environ.get('TMC_SYSTEM_PYTHON', '/usr/bin/python3')

    # Prepare 64 x 256 x 16 x 16 x 3 raw tile buffer + x86 DW-INT8 reference scores & contig orders
    tiles_u8 = np.ascontiguousarray(
        test_images.reshape(64, 16, 16, 16, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(64, 256, 768),
        dtype=np.uint8,
    )
    dw_path = models['fire:depthwise_int8-s2419']
    handle = fam.family_open(str(dw_path).encode())
    if not handle:
        raise RuntimeError('x86 family_open failed for DW-INT8')
    try:
        ids = (ctypes.c_uint32 * 256)(*range(256))
        x86_scores = np.empty((64, 256), dtype=np.float32)
        buf = (ctypes.c_float * 256)()
        for i in range(64):
            fam.family_batch(handle, tiles_u8[i].ctypes.data_as(ctypes.c_void_p), ids, buf, 256)
            x86_scores[i] = np.ctypeslib.as_array(buf)
    finally:
        fam.family_close(handle)

    pairs = [(0.0, 0.5), (0.5, 0.5), (1.0, 1.0)]
    x86_orders = np.empty((64, 3, 256), dtype=np.uint32)
    ord_buf = (ctypes.c_uint32 * 256)()
    for i in range(64):
        sc_ptr = x86_scores[i].ctypes.data_as(ctypes.c_void_p)
        for p, (g, b) in enumerate(pairs):
            coord.contig(sc_ptr, float(g), float(b), ord_buf)
            x86_orders[i, p] = np.ctypeslib.as_array(ord_buf)

    # Also measure x86 host coordinator baseline for direct side-by-side comparison
    x86_init_samples, x86_full_samples = [], []
    for i in range(64):
        sc_ptr = x86_scores[i].ctypes.data_as(ctypes.c_void_p)
        x86_init_samples.append(coord.bench_init(sc_ptr, 0.0, 250) / 250.0)
        x86_full_samples.append(coord.bench(sc_ptr, 0.0, 0.5, 250) / 250.0)

    b1_out = dict(
        x86_host_baseline=dict(
            init_med_ns=float(np.median(x86_init_samples)),
            full256_med_ns=float(np.median(x86_full_samples)),
            per_step_diff_med_ns=float((np.median(x86_full_samples) - np.median(x86_init_samples)) / 255.0),
        ),
        dpus={},
    )

    with tempfile.TemporaryDirectory(prefix='tmc-b1-local-') as ldir_str:
        ldir = Path(ldir_str)
        (ldir / 'tiles.bin').write_bytes(tiles_u8.tobytes())
        (ldir / 'x86_scores.bin').write_bytes(x86_scores.tobytes())
        (ldir / 'tmc_b1_bench.c').write_text(B1_C_SOURCE)

        uploads = [
            [str(REPO_ROOT / 'src/scorer_family.c'), 'scorer_family.c'],
            [str(REPO_ROOT / 'src/scorer_family.h'), 'scorer_family.h'],
            [str(REPO_ROOT / 'src/scorer_family_api.c'), 'scorer_family_api.c'],
            [str(coord_c), 'coordinator.c'],
            [str(ldir / 'tmc_b1_bench.c'), 'tmc_b1_bench.c'],
            [str(ldir / 'tiles.bin'), 'tiles.bin'],
            [str(ldir / 'x86_scores.bin'), 'x86_scores.bin'],
        ]
        model_uploads = [
            [mname, str(mpath), mname.replace(':', '_') + '.bin']
            for mname, mpath in models.items()
        ]

        for dpu_name, host in [('dpu2_53', '192.168.0.53'), ('dpu1_52', '192.168.0.52')]:
            t0 = time.monotonic()
            print(f'[phase1] B1 starting {dpu_name} ({host})...', flush=True)
            local_dump = ldir / f'{dpu_name}_dump.bin'
            spec_json = ldir / f'{dpu_name}_spec.json'
            out_json = ldir / f'{dpu_name}_out.json'
            spec_json.write_text(json.dumps(dict(
                host=host,
                dpu_name=dpu_name,
                uploads=uploads,
                model_uploads=model_uploads,
                local_dump=str(local_dump),
            )))
            if has_paramiko:
                _dpu_ssh_worker(spec_json, out_json)
            else:
                subprocess.run(
                    [sys_py, str(Path(__file__).resolve()), '--dpu-ssh-worker', str(spec_json), str(out_json)],
                    check=True,
                )
            res = json.loads(out_json.read_text())
            pinned_core = res['pinned_core']
            cpu_probe = res['cpu_probe']
            bench_out = res['bench_out']

            raw = local_dump.read_bytes()
            sc_bytes = 64 * 256 * 4
            dpu_scores = np.frombuffer(raw[:sc_bytes], dtype=np.float32).reshape(64, 256)
            dpu_orders = np.frombuffer(raw[sc_bytes:], dtype=np.uint32).reshape(64, 3, 256)

            score_abs_diff = np.abs(dpu_scores - x86_scores)
            score_bit_exact = int(np.sum(dpu_scores.view(np.uint32) == x86_scores.view(np.uint32)))
            perm_exact_pairs = {}
            for p_idx, (g, b) in enumerate(pairs):
                matches = int(sum(bool(np.array_equal(dpu_orders[i, p_idx], x86_orders[i, p_idx])) for i in range(64)))
                perm_exact_pairs[f'({g},{b})'] = matches

            coords = {}
            model_timings = {}
            for line in bench_out.splitlines():
                toks = line.split()
                if not toks:
                    continue
                if toks[0] == 'COORD':
                    kv = _parse_kv_line(toks[2:])
                    kv['dpu_under_5us_verified'] = bool(
                        kv['per_step_diff_med_ns'] < 5000.0 and kv['per_step_direct_med_ns'] < 5000.0
                    )
                    coords[toks[1]] = kv
                elif toks[0] == 'MODEL':
                    kv = _parse_kv_line(toks[2:])
                    kv['frame_med_ms'] = kv['frame_med_ns'] / 1e6
                    kv['frame_p90_ms'] = kv['frame_p90_ns'] / 1e6
                    kv['tile_med_us'] = kv['tile_med_ns'] / 1e3
                    model_timings[toks[1]] = kv

            b1_out['dpus'][dpu_name] = dict(
                host=host,
                pinned_core=pinned_core,
                cpu_info=cpu_probe.strip().splitlines(),
                coordinator=coords,
                models=model_timings,
                dw_int8_x86_vs_arm_verification=dict(
                    total_scores=64 * 256,
                    score_bit_exact_count=score_bit_exact,
                    score_max_abs_diff=float(score_abs_diff.max()),
                    contig_perm_exact_out_of_64=perm_exact_pairs,
                ),
            )
            print(f'[phase1] B1 finished {dpu_name} in {time.monotonic() - t0:.1f}s', flush=True)

    return b1_out


class GpuEvaluator:
    """Real RTX 4090 D (CUDA:0 under CUDA_VISIBLE_DEVICES=1) YOLO11n-cls predictor + exact bitmask cache."""

    def __init__(self, teacher_pt: Path):
        import inspect
        import numpy as np
        import torch

        self.np = np
        self.torch = torch
        sys.path.insert(0, str(REPO_ROOT / 'scripts'))
        from tilenic_stage2_receiver import checkpoint_predictor
        self._raw_predict = checkpoint_predictor(1, str(teacher_pt), device='cuda:0')
        original = inspect.unwrap(self._raw_predict)
        self._model = next(
            c.cell_contents for c in original.__closure__ if isinstance(c.cell_contents, torch.nn.Module)
        )

        # Deterministic self-test for little-endian 256-bit tile bitmask unpacking
        test_mask = (1 << 0) | (1 << 7) | (1 << 23) | (1 << 255)
        bits = np.unpackbits(
            np.frombuffer(test_mask.to_bytes(32, 'little'), dtype=np.uint8), bitorder='little'
        ).reshape(16, 16)
        up = np.repeat(np.repeat(bits.astype(np.float32), 16, axis=0), 16, axis=1)
        ref_m = np.zeros((256, 256), dtype=np.float32)
        for t in (0, 7, 23, 255):
            y, x = divmod(t, 16)
            ref_m[y * 16:y * 16 + 16, x * 16:x * 16 + 16] = 1.0
        if not np.array_equal(up, ref_m):
            raise RuntimeError('unpackbits bitmask self-test failed')

        self.cache = {}
        self.uncached_calls = 0
        self.cache_hits = 0
        self._images_float = {}
        self._images_gpu = {}
        self.case_stub = {'task': 1}
        self.batch_audit = dict(
            checked_batches=0,
            max_abs_error=0.0,
            single_fallback_batches=0,
            near_threshold_rechecks=0,
        )
        self.gpu_infer_ns = self._warmup_and_time()

    def _warmup_and_time(self) -> int:
        np = self.np
        dummy = np.zeros((3, 256, 256), dtype=np.float32)
        for _ in range(30):
            _ = self._raw_predict(dummy, self.case_stub)
        times = []
        for _ in range(100):
            t0 = time.monotonic_ns()
            _ = self._raw_predict(dummy, self.case_stub)
            t1 = time.monotonic_ns()
            times.append(t1 - t0)
        times.sort()
        self.timing_stats = dict(
            p10_ms=times[10] / 1e6,
            median_ms=times[50] / 1e6,
            p90_ms=times[90] / 1e6,
        )
        return int(times[50])

    def register_images(self, tag: str, images_u8):
        np = self.np
        arr = np.ascontiguousarray(images_u8.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
        self._images_float[tag] = arr
        self._images_gpu[tag] = self.torch.from_numpy(arr).to('cuda:0')

    def eval_masks_batch(self, tag: str, pairs: list) -> list:
        np = self.np
        torch = self.torch
        pending = {}
        for img_idx, mask256 in pairs:
            key = (tag, img_idx, mask256)
            if key in self.cache:
                self.cache_hits += 1
            elif key not in pending:
                pending[key] = (img_idx, mask256)

        items = list(pending.items())
        for start in range(0, len(items), 64):
            chunk = items[start:start + 64]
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
                batch_gpu = self._images_gpu[tag][idx_t] * mask_gpu
                out = self._model(batch_gpu)
                out = out[1] if isinstance(out, tuple) else out
                probs = out.softmax(1)[:, 1].cpu().numpy()

            if not (np.isfinite(probs).all() and ((probs >= 0.0) & (probs <= 1.0)).all()):
                raise RuntimeError('Invalid batched GPU probabilities')

            ch0 = batch_gpu[0].cpu().numpy()
            ref0 = float(self._raw_predict(ch0, self.case_stub))
            err = abs(ref0 - float(probs[0]))
            self.batch_audit['checked_batches'] += 1
            if err > self.batch_audit['max_abs_error']:
                self.batch_audit['max_abs_error'] = err

            if err >= 5e-4 or (ref0 > ALARM_THRESHOLD) != (float(probs[0]) > ALARM_THRESHOLD):
                probs = np.asarray(
                    [float(self._raw_predict(batch_gpu[k].cpu().numpy(), self.case_stub)) for k in range(len(chunk))],
                    dtype=np.float64,
                )
                self.batch_audit['single_fallback_batches'] += 1
            else:
                probs = probs.astype(np.float64, copy=True)
                probs[0] = ref0
                for k in range(1, len(chunk)):
                    if abs(float(probs[k]) - ALARM_THRESHOLD) < 0.005:
                        probs[k] = float(self._raw_predict(batch_gpu[k].cpu().numpy(), self.case_stub))
                        self.batch_audit['near_threshold_rechecks'] += 1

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


def compute_scores_and_orders(test_images, fam, coord, models, dpu_model_timings):
    """Compute exact native scores & sending orders for DW-INT8, BNN, Contig, and Full/Raster."""
    import numpy as np
    tiles_u8 = np.ascontiguousarray(
        test_images.reshape(64, 16, 16, 16, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(64, 256, 768),
        dtype=np.uint8,
    )
    ids = (ctypes.c_uint32 * 256)(*range(256))
    results = {}

    for key, label in [('fire:depthwise_int8-s2419', 'DW-INT8'), ('fire:bnn-s2419', 'BNN')]:
        h = fam.family_open(str(models[key]).encode())
        if not h:
            raise RuntimeError(f'failed opening {key}')
        scores = np.empty((64, 256), dtype=np.float32)
        buf = (ctypes.c_float * 256)()
        try:
            for i in range(64):
                fam.family_batch(h, tiles_u8[i].ctypes.data_as(ctypes.c_void_p), ids, buf, 256)
                scores[i] = np.ctypeslib.as_array(buf)
        finally:
            fam.family_close(h)

        # Policy 8 (Preemptive w16-to-256: window-0 = W0_ORDER[:16] prioritized first or all ready sorted)
        # Check exact reference select(8): waits for order[:16] ready, then global max score across ready tiles.
        # Since all 256 tiles score in <= frame_med_ns on DPU (~2-4ms total), by ~frame_med_ns all 256 tiles are ready.
        # Note: window-0 readiness time w0_ns ~= (16/256) * frame_med_ns; full 256-tile readiness ~= frame_med_ns.
        w0_slice = W0_ORDER[:16]
        orders_preempt = []
        orders_contig = []
        ord_buf = (ctypes.c_uint32 * 256)()
        for i in range(64):
            sc = scores[i]
            # Exact causal Preemptive-w16-to-256: packet 0 waits for window-0 (16 tiles) then picks max-score in w0;
            # during packet 0 serialization, remaining 240 tiles complete and compete globally by (-score, t).
            first_tile = min(w0_slice, key=lambda t, s=sc: (-float(s[t]), t))
            rest = sorted((t for t in range(256) if t != first_tile), key=lambda t, s=sc: (-float(s[t]), t))
            orders_preempt.append([first_tile] + rest)
            coord.contig(sc.ctypes.data_as(ctypes.c_void_p), 0.0, 0.5, ord_buf)
            orders_contig.append(np.ctypeslib.as_array(ord_buf).tolist())

        dpu_frame_ns = int(round(dpu_model_timings[key]['frame_med_ns']))
        results[label] = dict(
            scores=scores,
            orders_preempt=orders_preempt,
            orders_contig=orders_contig,
            dpu_frame_ns=dpu_frame_ns,
            w0_ready_ns=max(1, dpu_frame_ns // 16),
        )
    return results


def precompute_prefix_trajectories(gpu: GpuEvaluator, tag: str, orders_by_method: dict, n_imgs: int):
    """Evaluate real GPU teacher.pt along every unique 1..256 prefix via batch=64 inference."""
    masks_by_method = {}
    all_pairs = []
    for method, orders in orders_by_method.items():
        mat_masks = []
        for i in range(n_imgs):
            order = orders[i]
            row_masks = [0] * 256
            mask = 0
            for r, t in enumerate(order):
                mask |= (1 << t)
                row_masks[r] = mask
                all_pairs.append((i, mask))
            mat_masks.append(row_masks)
        masks_by_method[method] = mat_masks

    _ = gpu.eval_masks_batch(tag, all_pairs)

    probs = {}
    for method, mat_masks in masks_by_method.items():
        probs[method] = [
            [gpu.cache[(tag, i, m)] for m in row_masks]
            for i, row_masks in enumerate(mat_masks)
        ]
    return probs


def run_s1_reverse_stop_loss(data, gpu: GpuEvaluator, scores_info, prefix_probs):
    """S1: Reverse STOP loss sweep [0,2,5,10,15,20]% (Single-STOP vs Idempotent-STOP-20ms), 20 seeds/frame."""
    test_meta = data['test_meta']
    traces = data['traces']
    rev_delay_ns = 10_000_000  # 10 ms reverse delay
    stop_retry_ns = 20_000_000  # 20 ms idempotent STOP retry period
    rates_static = [500_000, 1_000_000]
    dyn_services = ['E1-250k', 'E2-1M', 'U1-3GPP-LOS', 'U2-3GPP-Obstructed']
    p_revs = [0, 2, 5, 10, 15, 20]
    seeds = list(range(20))

    services = []
    for r in rates_static:
        services.append(('M1', str(r), [r], 300_000_000_000, False))
    for name in dyn_services:
        tr = traces[name]
        services.append(('M2', name, tr['rates'], tr['bin_ns'], True))

    panels = []
    for method in ['BNN-Preemptive-w16-to-256', 'DW-INT8-Preemptive-w16-to-256']:
        fam_key = 'BNN' if method.startswith('BNN') else 'DW-INT8'
        dpu_ready_ns = scores_info[fam_key]['w0_ready_ns'] + scores_info[fam_key]['dpu_coord_step_ns']
        frame_probs = prefix_probs[method]

        for module, svc_name, rates, bin_ns, use_phase in services:
            # Deterministic forward delivery/alarm schedule per frame (zero forward loss -> M1/M2 baseline)
            frame_schedules = []
            for m in test_meta:
                i = m['img_idx']
                phase = ((int(hashlib.sha256(f'{svc_name}\0{m["cluster"]}'.encode()).hexdigest()[:8], 16) % 3000) * bin_ns) if use_phase else 0
                t = dpu_ready_ns
                gpu_free = 0
                pending_evals = []  # min-heap of (finish_ns, rank, prob)
                tx_end_ns = [0] * 256
                alarm_ns = None
                alarm_rank = None
                for rank in range(256):
                    # First resolve any GPU eval that finished before packet starts or completes
                    due = trace_deadline(rates, bin_ns, t, DATA_WIRE_BITS, phase)
                    tx_end_ns[rank] = due
                    # Async Stage2Receiver GPU evaluation trigger upon delivery (rx = due + 10ms forward delay?
                    # Note forward link delay cancels identically on baseline, keep rx = due to match M1/M2 + 10ms reverse STOP)
                    rx = due
                    ev_start = max(rx, gpu_free)
                    ev_end = ev_start + gpu.gpu_infer_ns
                    gpu_free = ev_end
                    p = frame_probs[i][rank]
                    if alarm_ns is None and p > ALARM_THRESHOLD:
                        alarm_ns = ev_end
                        alarm_rank = rank
                    t = due
                frame_schedules.append(dict(
                    meta=m,
                    tx_end_ns=tx_end_ns,
                    alarm_ns=alarm_ns,
                    alarm_rank=alarm_rank,
                ))

            for p_rev in p_revs:
                for policy in ['Single-STOP', 'Idempotent-STOP-20ms']:
                    all_rows = []
                    for s_idx in seeds:
                        for fs in frame_schedules:
                            m = fs['meta']
                            tx_end = fs['tx_end_ns']
                            alarm_ns = fs['alarm_ns']
                            alarm_flag = alarm_ns is not None
                            if not alarm_flag:
                                all_rows.append(dict(
                                    frame=m['img_idx'], cluster=m['cluster'], label=m['label'],
                                    alarm=False, warning_ms=None, completion_ms=tx_end[255] / 1e6,
                                    tiles=256, excess_tiles=0, tx_packets=256, stop_pkts=0,
                                    stop_delivered=False, bytes_tx=256 * DATA_WIRE_BYTES,
                                ))
                                continue

                            # Reverse channel seeded by (seed, cluster, frame)
                            ck = cluster_key(m['cluster'])
                            rev_ge = GEChannel(0x5331524556 ^ (s_idx * 0x9E3779B1), ck ^ m['img_idx'], p_rev)
                            stop_arrive_ns = None
                            stop_pkts = 0
                            max_attempts = 1 if policy == 'Single-STOP' else 1000
                            for att in range(1, max_attempts + 1):
                                send_t = alarm_ns + (att - 1) * stop_retry_ns
                                if send_t >= tx_end[255]:
                                    break
                                stop_pkts += 1
                                if rev_ge.next(0, att) == 0:
                                    arr = send_t + rev_delay_ns
                                    stop_arrive_ns = arr
                                    break
                            # Any tile whose commit/serialization started BEFORE stop_arrive_ns finishes cleanly.
                            # Rank r starts serializing at dpu_ready (r=0) or tx_end[r-1] (r>0).
                            if stop_arrive_ns is None or stop_arrive_ns >= tx_end[255]:
                                tiles_tx = 256
                                comp_ns = tx_end[255]
                                stopped = False
                            else:
                                # Find first rank starting >= stop_arrive_ns
                                stopped = True
                                tiles_tx = 256
                                comp_ns = tx_end[255]
                                for r in range(256):
                                    r_start = dpu_ready_ns if r == 0 else tx_end[r - 1]
                                    if r_start >= stop_arrive_ns:
                                        tiles_tx = max(1, r)
                                        comp_ns = tx_end[tiles_tx - 1]
                                        break
                            # Lossless oracle reference at p_rev=0 (1 STOP arrives at alarm_ns + 10ms)
                            ref_tiles = 256
                            oracle_stop = alarm_ns + rev_delay_ns
                            for r in range(256):
                                r_start = dpu_ready_ns if r == 0 else tx_end[r - 1]
                                if r_start >= oracle_stop:
                                    ref_tiles = max(1, r)
                                    break
                            all_rows.append(dict(
                                frame=m['img_idx'], cluster=m['cluster'], label=m['label'],
                                alarm=True, warning_ms=alarm_ns / 1e6, completion_ms=comp_ns / 1e6,
                                tiles=tiles_tx, excess_tiles=max(0, tiles_tx - ref_tiles),
                                tx_packets=tiles_tx, stop_pkts=stop_pkts, stop_delivered=stopped,
                                bytes_tx=tiles_tx * DATA_WIRE_BYTES + stop_pkts * CTRL_WIRE_BYTES,
                            ))

                    st = summarize_rows(all_rows)
                    alarmed = [r for r in all_rows if r['alarm']]
                    pos_rows = [r for r in all_rows if r['label'] == 1]
                    st['excess_tiles_mean'] = sum(r['excess_tiles'] for r in pos_rows) / len(pos_rows)
                    st['stop_pkts_mean_on_alarm'] = (sum(r['stop_pkts'] for r in alarmed) / len(alarmed)) if alarmed else 0.0
                    st['stop_success_rate'] = (sum(1 for r in alarmed if r['stop_delivered']) / len(alarmed)) if alarmed else 1.0
                    panels.append(dict(
                        module=module, service=svc_name, method=method, p_rev=p_rev, policy=policy, **st
                    ))
    return dict(
        description='Reverse STOP channel sweep across p_rev=[0,2,5,10,15,20]%, 20 seeds x 64 test frames, Single-STOP vs Idempotent-STOP-20ms (98B, 10ms rev delay)',
        panels=panels,
    )


def simulate_s2_frame(rates, bin_ns: int, phase: int, fwd_ge: GEChannel, jitter_rng: random.Random,
                      rtt_true_ns: int, policy: str, dpu_ready_ns: int,
                      frame_probs, gpu_infer_ns: int, credit_window: int = 32):
    """Causal discrete-event SR-HOL ARQ + Stop-and-Notify simulation on wire rates with RFC 6298 + Karn's rule."""
    # Fixed-RTO-20ms vs Adaptive-SRTT
    rto_ns = 20_000_000
    srtt_ns = None
    rttvar_ns = None
    g_ns = 1_000_000  # 1 ms clock granularity
    rto_min_ns = 5_000_000
    rto_max_ns = 2_000_000_000

    # Per-rank protocol state (SR-HOL mode=2)
    attempts = [0] * 256
    ambiguous = [False] * 256
    last_emit = [0] * 256
    due_ns = [0] * 256
    acked_by_sender = [False] * 256
    ack_events = []  # min-heap of (ack_arrival_ns, rank, sent_attempt, sample_emit_ns)
    rx_events = []   # min-heap of (rx_ns, rank, attempt)

    received_by_rx = [False] * 256
    hol_base = 0
    gpu_free = 0
    alarm_ns = None
    stop_arrives_sender_ns = None
    now_ns = dpu_ready_ns
    wire_free_ns = dpu_ready_ns
    tx_packets = 0
    spurious_retx = 0
    next_untransmitted = 0

    def process_until(limit_ns: int):
        nonlocal hol_base, gpu_free, alarm_ns, stop_arrives_sender_ns
        nonlocal srtt_ns, rttvar_ns, rto_ns
        # Process rx deliveries and ACKs up to limit_ns in chronological order
        while True:
            next_rx = rx_events[0][0] if rx_events else math.inf
            next_ack = ack_events[0][0] if ack_events else math.inf
            t_ev = min(next_rx, next_ack)
            if t_ev > limit_ns:
                break
            if next_rx <= next_ack:
                rx_t, rank, att = heapq.heappop(rx_events)
                if not received_by_rx[rank]:
                    received_by_rx[rank] = True
                    if hol_base == rank:
                        while hol_base < 256 and received_by_rx[hol_base]:
                            hol_base += 1
                        # Trigger async GPU eval on new HOL frontier
                        ev_s = max(rx_t, gpu_free)
                        ev_e = ev_s + gpu_infer_ns
                        gpu_free = ev_e
                        if alarm_ns is None and frame_probs[hol_base - 1] > ALARM_THRESHOLD:
                            alarm_ns = ev_e
                            half_rev = int(round((rtt_true_ns / 2.0) * (1.0 + jitter_rng.uniform(-0.15, 0.15))))
                            stop_arrives_sender_ns = ev_e + max(100_000, half_rev)
                # Spurious reception if already received at receiver -> already acked
            else:
                ack_t, rank, att, sample_emit = heapq.heappop(ack_events)
                if not acked_by_sender[rank]:
                    acked_by_sender[rank] = True
                    # RFC 6298 + Karn's rule: ONLY update SRTT/RTTVAR if unambiguous (att == 1 and not ambiguous[rank])
                    if policy == 'Adaptive-SRTT' and att == 1 and not ambiguous[rank]:
                        r_sample = ack_t - sample_emit
                        if srtt_ns is None:
                            srtt_ns = float(r_sample)
                            rttvar_ns = r_sample / 2.0
                        else:
                            rttvar_ns = 0.75 * rttvar_ns + 0.25 * abs(srtt_ns - r_sample)
                            srtt_ns = 0.875 * srtt_ns + 0.125 * r_sample
                        rto_ns = int(max(rto_min_ns, min(rto_max_ns, srtt_ns + max(g_ns, 4.0 * rttvar_ns))))

    max_steps = 20000
    for _ in range(max_steps):
        process_until(now_ns)
        if stop_arrives_sender_ns is not None and now_ns >= stop_arrives_sender_ns:
            break
        if all(acked_by_sender):
            break

        # Determine eligible retransmission (earliest due_ns <= now_ns) or fresh rank within window
        inflight = 0
        retry_rank = -1
        earliest_retry_due = math.inf
        for r in range(next_untransmitted):
            if not acked_by_sender[r]:
                inflight += 1
                if due_ns[r] <= now_ns and due_ns[r] < earliest_retry_due:
                    earliest_retry_due = due_ns[r]
                    retry_rank = r

        chosen = -1
        if retry_rank >= 0:
            chosen = retry_rank
        elif inflight < credit_window and next_untransmitted < 256:
            chosen = next_untransmitted

        if chosen < 0:
            # Advance clock to next future timer expiry or next ACK arrival or STOP arrival
            future = [due_ns[r] for r in range(next_untransmitted) if not acked_by_sender[r] and due_ns[r] > now_ns]
            if ack_events:
                future.append(ack_events[0][0])
            if rx_events:
                future.append(rx_events[0][0])
            if stop_arrives_sender_ns is not None and stop_arrives_sender_ns > now_ns:
                future.append(stop_arrives_sender_ns)
            if not future:
                break
            now_ns = min(future)
            continue

        # Schedule packet transmission starting at max(now_ns, wire_free_ns)
        tx_start = max(now_ns, wire_free_ns)
        if stop_arrives_sender_ns is not None and tx_start >= stop_arrives_sender_ns:
            now_ns = stop_arrives_sender_ns
            break
        emit_ns = trace_deadline(rates, bin_ns, tx_start, DATA_WIRE_BITS, phase)
        wire_free_ns = emit_ns
        now_ns = emit_ns

        if chosen == next_untransmitted:
            next_untransmitted += 1
        attempts[chosen] += 1
        att = attempts[chosen]
        tx_packets += 1
        if att > 1:
            ambiguous[chosen] = True
            # Exponential backoff on RTO expiry under Adaptive-SRTT (Karn's rule)
            if policy == 'Adaptive-SRTT':
                rto_ns = min(rto_max_ns, rto_ns * 2)
            # Track whether an earlier non-lost attempt was already in flight (spurious timeout)
            if received_by_rx[chosen] or any(r == chosen for _, r, _ in rx_events):
                spurious_retx += 1

        last_emit[chosen] = emit_ns
        due_ns[chosen] = emit_ns + rto_ns

        lost = fwd_ge.next(chosen, att)
        if not lost:
            j = jitter_rng.uniform(-0.15, 0.15)
            rtt_sample = max(200_000, int(round(rtt_true_ns * (1.0 + j))))
            fwd_d = rtt_sample // 2
            rev_d = rtt_sample - fwd_d
            rx_t = emit_ns + fwd_d
            ack_t = rx_t + rev_d
            heapq.heappush(rx_events, (rx_t, chosen, att))
            heapq.heappush(ack_events, (ack_t, chosen, att, emit_ns))

    # Drain remaining in-flight rx_events up to completion / horizon if alarm hasn't fired yet
    while rx_events:
        rx_t, _, _ = rx_events[0]
        if rx_t > max(now_ns, wire_free_ns) + rtt_true_ns * 2 and alarm_ns is not None:
            break
        process_until(rx_t)

    comp_ns = max(wire_free_ns, now_ns)
    return dict(
        alarm=alarm_ns is not None,
        warning_ms=(alarm_ns / 1e6) if alarm_ns is not None else None,
        completion_ms=comp_ns / 1e6,
        deliveries=hol_base,
        tx_packets=tx_packets,
        spurious_retx=spurious_retx,
        bytes_tx=tx_packets * DATA_WIRE_BYTES + (CTRL_WIRE_BYTES if alarm_ns is not None else 0),
        final_rto_ms=rto_ns / 1e6,
    )


def run_s2_rtt_mismatch(data, gpu: GpuEvaluator, scores_info, prefix_probs):
    """S2: Wireless RTT mismatch sweep [5,10,20,40,60,100]ms (+/-15% jitter), 10% forward GE loss."""
    test_meta = data['test_meta']
    traces = data['traces']
    frame_probs = prefix_probs['DW-INT8-Preemptive-w16-to-256']
    dpu_ready_ns = scores_info['DW-INT8']['w0_ready_ns'] + scores_info['DW-INT8']['dpu_coord_step_ns']
    rtts_ms = [5, 10, 20, 40, 60, 100]
    svcs = [
        ('M3-500k', '500000', [500_000], 300_000_000_000, False),
        ('M3-U2', 'U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns'], True),
    ]

    panels = []
    for _, svc_name, rates, bin_ns, use_phase in svcs:
        for rtt_ms in rtts_ms:
            rtt_ns = rtt_ms * 1_000_000
            for policy in ['Fixed-RTO-20ms', 'Adaptive-SRTT']:
                rows = []
                for m in test_meta:
                    i = m['img_idx']
                    ck = cluster_key(m['cluster'])
                    phase = ((int(hashlib.sha256(f'{svc_name}\0{m["cluster"]}'.encode()).hexdigest()[:8], 16) % 3000) * bin_ns) if use_phase else 0
                    fwd_ge = GEChannel(0x5332465744 ^ i, ck, 10)
                    jit_rng = random.Random(0x53324A4954 ^ ck ^ i)
                    sim = simulate_s2_frame(
                        rates=rates, bin_ns=bin_ns, phase=phase, fwd_ge=fwd_ge, jitter_rng=jit_rng,
                        rtt_true_ns=rtt_ns, policy=policy, dpu_ready_ns=dpu_ready_ns,
                        frame_probs=frame_probs[i], gpu_infer_ns=gpu.gpu_infer_ns, credit_window=32,
                    )
                    rows.append(dict(frame=i, cluster=m['cluster'], label=m['label'], **sim))
                st = summarize_rows(rows)
                st['spurious_retx_mean'] = sum(r['spurious_retx'] for r in rows) / len(rows)
                st['final_rto_ms_mean'] = sum(r['final_rto_ms'] for r in rows) / len(rows)
                panels.append(dict(service=svc_name, rtt_true_ms=rtt_ms, policy=policy, **st))
    return dict(
        description='RTT mismatch sweep (5..100ms, +/-15% jitter, 10% forward GE loss, SR-HOL W=32) for DW-INT8-Preemptive-w16-to-256',
        panels=panels,
    )


def run_s3_continuous_stream(data, gpu: GpuEvaluator, scores_info):
    """S3: 64-frame low-duty-cycle stream (4 x [12 neg + 4 pos], 1500ms interval) + TTL aging + STOP cancel."""
    test_meta = data['test_meta']
    neg_pool = [m for m in test_meta if m['label'] == 0]
    pos_pool = [m for m in test_meta if m['label'] == 1]
    if len(neg_pool) < 12 or len(pos_pool) < 16:
        raise RuntimeError('Insufficient balanced test frames for S3 stream')

    # Construct 64-frame stream: 4 cycles of [12 neg + 4 pos] strictly from test split
    stream = []
    n_cursor = 0
    p_cursor = 0
    for _ in range(4):
        for _ in range(12):
            stream.append(neg_pool[n_cursor % len(neg_pool)])
            n_cursor += 1
        for _ in range(4):
            stream.append(pos_pool[p_cursor % len(pos_pool)])
            p_cursor += 1

    dw_scores = scores_info['DW-INT8']['scores']
    dpu_frame_ns = scores_info['DW-INT8']['dpu_frame_ns']
    frame_interval_ns = 1_500_000_000
    ttl_ns = 3_000_000_000
    rev_delay_ns = 10_000_000
    fwd_delay_ns = 10_000_000

    # Batch-prefetch FIFO and score-priority cumulative prefix masks for all unique stream frames
    w0_set_base = set(W0_ORDER[:16])
    tile_seq_base = list(W0_ORDER[:16]) + [t for t in range(256) if t not in w0_set_base]
    tile_pos_base = {tile: idx for idx, tile in enumerate(tile_seq_base)}
    s3_pairs = []
    for img_idx in sorted({m['img_idx'] for m in stream}):
        m_fifo = 0
        for t in tile_seq_base:
            m_fifo |= (1 << t)
            s3_pairs.append((img_idx, m_fifo))
        sc_arr = dw_scores[img_idx]
        prio_seq = sorted(tile_seq_base, key=lambda t, pos=tile_pos_base, sc=sc_arr: (-float(sc[t]), pos[t]))
        m_prio = 0
        for t in prio_seq:
            m_prio |= (1 << t)
            s3_pairs.append((img_idx, m_prio))
    _ = gpu.eval_masks_batch('test', s3_pairs)

    traces = data['traces']
    svcs = [
        ('500000', [500_000], 300_000_000_000),
        ('U2-3GPP-Obstructed', traces['U2-3GPP-Obstructed']['rates'], traces['U2-3GPP-Obstructed']['bin_ns']),
    ]
    policies = ['FIFO', 'Priority-tail', 'Priority-pushout', 'Priority-pushout-TTL']
    capacities = [64, 256]

    panels = []
    for svc_name, rates, bin_ns in svcs:
        for cap in capacities:
            for policy in policies:
                use_ttl = (policy == 'Priority-pushout-TTL')
                use_fifo = (policy == 'FIFO')
                use_pushout = (policy in ('Priority-pushout', 'Priority-pushout-TTL'))

                # Event simulation across 64 frames (16,384 descriptors)
                q = []  # list of dicts: frame_seq, img_idx, tile, score, serial, ready_ns
                serial_ctr = 0
                counts = dict(offered=0, admitted=0, tail_drops=0, pushout_evicts=0,
                              cancelled_stop=0, expired_ttl=0, committed=0)
                committed_ages_ns = []

                frame_state = [
                    dict(
                        seq=s_idx,
                        meta=m,
                        arrive_ns=s_idx * frame_interval_ns,
                        ready_ns=s_idx * frame_interval_ns + dpu_frame_ns,
                        mask=0,
                        deliveries=0,
                        alarm=False,
                        alarm_ns=None,
                        stop_rx_ns=None,
                        stopped=False,
                        last_tx_end_ns=s_idx * frame_interval_ns,
                    )
                    for s_idx, m in enumerate(stream)
                ]

                def expire_and_cancel(now_t: int):
                    nonlocal q
                    kept = []
                    for ent in q:
                        fs = frame_state[ent['seq']]
                        if fs['stop_rx_ns'] is not None and now_t >= fs['stop_rx_ns']:
                            counts['cancelled_stop'] += 1
                            fs['stopped'] = True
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
                    # Window-0 tiles offered first, then remaining 240 in score order (matching DPU scorer batch ready)
                    w0_set = set(W0_ORDER[:16])
                    tile_seq = list(W0_ORDER[:16]) + [t for t in range(256) if t not in w0_set]
                    for t in tile_seq:
                        counts['offered'] += 1
                        s_val = float(sc[t])
                        ent = dict(seq=fs['seq'], img_idx=img_idx, tile=t, score=s_val,
                                   serial=serial_ctr, ready_ns=now_t)
                        serial_ctr += 1
                        if len(q) < cap:
                            q.append(ent)
                            counts['admitted'] += 1
                        elif use_pushout:
                            # Find worst score (ties: highest serial evicted first)
                            w_i = min(range(len(q)), key=lambda idx: (q[idx]['score'], -q[idx]['serial']))
                            if s_val > q[w_i]['score']:
                                q[w_i] = ent
                                counts['pushout_evicts'] += 1
                                counts['admitted'] += 1
                            else:
                                counts['tail_drops'] += 1
                        else:
                            counts['tail_drops'] += 1

                next_admit = 0
                wire_free_ns = 0
                gpu_free_ns = 0
                rx_deliveries = []  # min-heap of (rx_ns, seq, tile)
                stop_timers = []    # min-heap of (stop_rx_ns, seq)

                def process_rx_and_stops(until_t: int):
                    nonlocal gpu_free_ns
                    while True:
                        next_rx = rx_deliveries[0][0] if rx_deliveries else math.inf
                        next_st = stop_timers[0][0] if stop_timers else math.inf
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
                            ev_s = max(rx_t, gpu_free_ns)
                            ev_e = ev_s + gpu.gpu_infer_ns
                            gpu_free_ns = ev_e
                            p = gpu.eval_mask('test', fs['meta']['img_idx'], fs['mask'])
                            if p > ALARM_THRESHOLD:
                                fs['alarm'] = True
                                fs['alarm_ns'] = ev_e
                                fs['stop_rx_ns'] = ev_e + rev_delay_ns
                                heapq.heappush(stop_timers, (fs['stop_rx_ns'], fseq))
                        else:
                            st_t, _ = heapq.heappop(stop_timers)
                            expire_and_cancel(st_t)

                # Continuous stream clock
                t_now = 0
                stream_end_ns = (len(stream) - 1) * frame_interval_ns + HORIZON_NS
                while t_now <= stream_end_ns:
                    while next_admit < len(frame_state) and frame_state[next_admit]['ready_ns'] <= t_now:
                        process_rx_and_stops(frame_state[next_admit]['ready_ns'])
                        admit_frame(frame_state[next_admit])
                        next_admit += 1

                    process_rx_and_stops(t_now)
                    expire_and_cancel(t_now)

                    if not q:
                        next_wake = []
                        if next_admit < len(frame_state):
                            next_wake.append(frame_state[next_admit]['ready_ns'])
                        if rx_deliveries:
                            next_wake.append(rx_deliveries[0][0])
                        if not next_wake:
                            break
                        t_now = max(t_now, min(next_wake))
                        continue

                    # Pick next descriptor to transmit on wire
                    if use_fifo:
                        best_i = min(range(len(q)), key=lambda idx: q[idx]['serial'])
                    else:
                        best_i = max(range(len(q)), key=lambda idx: (q[idx]['score'], -q[idx]['serial']))
                    ent = q.pop(best_i)
                    tx_s = max(t_now, wire_free_ns)
                    emit_ns = trace_deadline(rates, bin_ns, tx_s, DATA_WIRE_BITS, phase_ns=0)
                    wire_free_ns = emit_ns
                    t_now = emit_ns
                    counts['committed'] += 1
                    committed_ages_ns.append(tx_s - ent['ready_ns'])
                    fs = frame_state[ent['seq']]
                    fs['last_tx_end_ns'] = max(fs['last_tx_end_ns'], emit_ns)
                    heapq.heappush(rx_deliveries, (emit_ns + fwd_delay_ns, ent['seq'], ent['tile']))

                # Drain remaining rx_deliveries
                while rx_deliveries:
                    rx_t, _, _ = rx_deliveries[0]
                    process_rx_and_stops(rx_t)

                all_rows = []
                for fs in frame_state:
                    w_rel_ms = ((fs['alarm_ns'] - fs['arrive_ns']) / 1e6) if fs['alarm'] else None
                    comp_rel_ms = max(0.0, (fs['last_tx_end_ns'] - fs['arrive_ns']) / 1e6)
                    all_rows.append(dict(
                        frame=fs['seq'],
                        cluster=fs['meta']['cluster'],
                        label=fs['meta']['label'],
                        alarm=fs['alarm'],
                        warning_ms=w_rel_ms,
                        completion_ms=comp_rel_ms,
                        deliveries=fs['deliveries'],
                    ))
                st = summarize_rows(all_rows)
                st['queue_counts'] = counts
                if committed_ages_ns:
                    import numpy as np
                    ages_ms = np.asarray(committed_ages_ns, dtype=float) / 1e6
                    st['queue_age_committed_mean_ms'] = float(ages_ms.mean())
                    st['queue_age_committed_p95_ms'] = float(np.percentile(ages_ms, 95))
                    st['queue_age_committed_max_ms'] = float(ages_ms.max())
                else:
                    st['queue_age_committed_mean_ms'] = 0.0
                    st['queue_age_committed_p95_ms'] = 0.0
                    st['queue_age_committed_max_ms'] = 0.0
                panels.append(dict(service=svc_name, capacity=cap, policy=policy, **st))
    return dict(
        description='64-frame continuous stream (4x [12 neg + 4 pos], 1500ms interval) comparing queue overflow & TTL=3s + STOP cancellation',
        panels=panels,
    )


def run_s4_task_a_and_matched_fpr(data, gpu: GpuEvaluator, scores_info, prefix_probs, b1):
    """S4: Same-GPU RTX 4090 D Task A verification + Val-calibrated & Test-oracle Matched-FPR Full baselines."""
    test_meta = data['test_meta']
    val_meta = data['val_meta']

    # Step 1: Same-GPU Task A verification across M1 static rates [100k, 250k, 500k, 1M, 2M, 10M]
    dpu53_coord = b1['dpus']['dpu2_53']['coordinator']['native']
    dpu53_models = b1['dpus']['dpu2_53']['models']
    x86_coord = b1['x86_host_baseline']
    rate_list = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 10_000_000]
    task_a_rows = []
    dw_preempt_500k_rows = None

    order_variants = [
        ('Full', 'Raster', 0.80, False),
        ('Raster-Early', 'Raster', 0.80, True),
        ('DW-INT8-Preemptive-w16-to-256', 'DW-INT8-Preemptive-w16-to-256', 0.80, True),
        ('DW-INT8-Contig-g0-b05', 'DW-INT8-Contig-g0-b05', 0.80, True),
    ]

    for rate_bps in rate_list:
        for meth_name, prob_key, tau, early_stop in order_variants:
            if meth_name == 'Full':
                dpu_init_ns = 0
                step_ns = 0
            elif meth_name == 'Raster-Early':
                dpu_init_ns = 0
                step_ns = 0
            else:
                dpu_init_ns = int(round(dpu53_models['fire:depthwise_int8-s2419']['frame_med_ns'] / 16.0))
                step_ns = int(round(dpu53_coord['per_step_direct_med_ns']))

            rows = []
            for m in test_meta:
                i = m['img_idx']
                p_vec = prefix_probs[prob_key][i]
                if not early_stop:
                    # Full sends all 256 packets then evaluates once on GPU
                    t_wire = trace_deadline([rate_bps], 300_000_000_000, 0, DATA_WIRE_BITS * 256)
                    prob = p_vec[255]
                    alarm = prob > tau
                    w_ms = (t_wire + gpu.gpu_infer_ns) / 1e6 if alarm else None
                    rows.append(dict(
                        frame=i, cluster=m['cluster'], label=m['label'],
                        alarm=alarm, warning_ms=w_ms, completion_ms=t_wire / 1e6,
                        tiles=256, bytes_tx=256 * DATA_WIRE_BYTES, full_prob=prob,
                    ))
                else:
                    t = dpu_init_ns + step_ns
                    gpu_free = 0
                    alarm_ns = None
                    stop_at_sender = None
                    tiles_tx = 256
                    comp_ns = 0
                    for r in range(256):
                        if stop_at_sender is not None and t >= stop_at_sender:
                            tiles_tx = r
                            break
                        due = trace_deadline([rate_bps], 300_000_000_000, t, DATA_WIRE_BITS)
                        comp_ns = due
                        ev_s = max(due, gpu_free)
                        ev_e = ev_s + gpu.gpu_infer_ns
                        gpu_free = ev_e
                        if alarm_ns is None and p_vec[r] > tau:
                            alarm_ns = ev_e
                            stop_at_sender = ev_e  # zero reverse delay baseline, or matches M1 protocol
                        t = due + step_ns
                    rows.append(dict(
                        frame=i, cluster=m['cluster'], label=m['label'],
                        alarm=alarm_ns is not None,
                        warning_ms=(alarm_ns / 1e6) if alarm_ns is not None else None,
                        completion_ms=comp_ns / 1e6,
                        tiles=tiles_tx,
                        bytes_tx=tiles_tx * DATA_WIRE_BYTES + (CTRL_WIRE_BYTES if alarm_ns is not None else 0),
                    ))

            st = summarize_rows(rows)
            task_a_rows.append(dict(rate_bps=rate_bps, method=meth_name, tau=tau, **st))
            if rate_bps == 500_000 and meth_name == 'DW-INT8-Preemptive-w16-to-256':
                dw_preempt_500k_rows = rows

    # Step 2: Matched-FPR calibration on val (N_val frames) and test-oracle at 500 kbps
    full_mask = (1 << 256) - 1
    val_probs = gpu.eval_masks_batch('val', [(idx, full_mask) for idx in range(len(val_meta))])
    val_full = [
        dict(val_idx=idx, label=rm['label'], cluster=rm['cluster'], prob=p)
        for idx, (rm, p) in enumerate(zip(val_meta, val_probs))
    ]

    test_full = []
    for m in test_meta:
        i = m['img_idx']
        p = prefix_probs['Raster'][i][255]
        test_full.append(dict(img_idx=i, label=m['label'], cluster=m['cluster'], prob=p))

    val_neg_sorted = sorted([r['prob'] for r in val_full if r['label'] == 0], reverse=True)
    test_neg_sorted = sorted([r['prob'] for r in test_full if r['label'] == 0], reverse=True)

    def _above(p: float) -> float:
        return min(1.0, p + 1e-6) if p + 1e-6 < 1.0 else math.nextafter(p, 1.0)

    tau_val_fp0 = max(0.80, _above(val_neg_sorted[0])) if val_neg_sorted else 0.80
    tau_val_raw_fp0 = _above(val_neg_sorted[0]) if val_neg_sorted else 0.80
    tau_val_fp1 = max(0.80, _above(val_neg_sorted[1])) if len(val_neg_sorted) > 1 else 0.80
    tau_test_oracle_fp0 = max(0.80, _above(test_neg_sorted[0])) if test_neg_sorted else 0.80
    tau_test_oracle_fp1 = max(0.80, _above(test_neg_sorted[1])) if len(test_neg_sorted) > 1 else 0.80

    t_full_500k_ns = trace_deadline([500_000], 300_000_000_000, 0, DATA_WIRE_BITS * 256)
    matched_fpr_rows = []
    sweep_specs = [
        ('Full (tau=0.80)', 0.80),
        ('Full (tau_val_raw_fp0)', tau_val_raw_fp0),
        ('Full (tau_val_matched_ge0.80)', tau_val_fp0),
        ('Full (tau_val_fp1)', tau_val_fp1),
        ('Full (tau_test_oracle_fp0)', tau_test_oracle_fp0),
        ('Full (tau_test_oracle_fp1)', tau_test_oracle_fp1),
        ('Full (tau=0.85)', 0.85),
        ('Full (tau=0.90)', 0.90),
        ('Full (tau=0.95)', 0.95),
        ('Full (tau=0.99)', 0.99),
    ]

    pos_clusters = [r['cluster'] for r in dw_preempt_500k_rows if r['label'] == 1]
    neg_clusters = [r['cluster'] for r in dw_preempt_500k_rows if r['label'] == 0]
    dw_pos_j20 = [min(r['warning_ms'], 20000.0) if r['alarm'] else 20000.0 for r in dw_preempt_500k_rows if r['label'] == 1]
    dw_pos_alarm = [r['alarm'] for r in dw_preempt_500k_rows if r['label'] == 1]
    dw_neg_alarm = [r['alarm'] for r in dw_preempt_500k_rows if r['label'] == 0]

    for label_name, tau in sweep_specs:
        rows = []
        for tf in test_full:
            alarm = tf['prob'] > tau
            w_ms = (t_full_500k_ns + gpu.gpu_infer_ns) / 1e6 if alarm else None
            rows.append(dict(
                frame=tf['img_idx'], cluster=tf['cluster'], label=tf['label'],
                alarm=alarm, warning_ms=w_ms, completion_ms=t_full_500k_ns / 1e6,
                tiles=256, bytes_tx=256 * DATA_WIRE_BYTES,
            ))
        st = summarize_rows(rows)
        # Paired tests vs DW-INT8-Preemptive-w16-to-256 (tau=0.80)
        full_pos_j20 = [min(r['warning_ms'], 20000.0) if r['alarm'] else 20000.0 for r in rows if r['label'] == 1]
        diffs = [a - b for a, b in zip(dw_pos_j20, full_pos_j20)]
        boot = paired_bootstrap(diffs, pos_clusters, seed=24110604)
        wilc = wilcoxon_exact(diffs)
        mcn_tp = mcnemar_exact(dw_pos_alarm, [r['alarm'] for r in rows if r['label'] == 1])
        mcn_fp = mcnemar_exact(dw_neg_alarm, [r['alarm'] for r in rows if r['label'] == 0])
        matched_fpr_rows.append(dict(
            baseline=label_name,
            tau=float(tau),
            **st,
            dw_preempt_minus_full_j20_ms=boot,
            wilcoxon=wilc,
            mcnemar_tp=mcn_tp,
            mcnemar_fp=mcn_fp,
        ))

    # Also compare DW-INT8-Preemptive vs archived M1 all-frames.csv for sanity
    return dict(
        task_a_rates=task_a_rows,
        dw_preempt_500k_ref=summarize_rows(dw_preempt_500k_rows),
        val_split_size=len(val_full),
        val_neg_top5=val_neg_sorted[:5],
        test_neg_top5=test_neg_sorted[:5],
        matched_fpr_500k=matched_fpr_rows,
        dpu53_coord_overhead_ns=float(dpu53_coord['full256_med_ns']),
        x86_host_coord_overhead_ns=float(x86_coord['full256_med_ns']),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--dpu-ssh-worker', nargs=2, metavar=('SPEC_JSON', 'OUT_JSON'))
    args = ap.parse_args()

    if args.dpu_ssh_worker:
        _dpu_ssh_worker(Path(args.dpu_ssh_worker[0]), Path(args.dpu_ssh_worker[1]))
        return

    with tempfile.TemporaryDirectory(prefix='tmc-phase1-') as work_str:
        work = Path(work_str)
        print('[phase1] setup & loading datasets...', flush=True)
        env_info = setup_environment(work)
        fam, coord, coord_c = build_local_libs(work)
        models = discover_models()
        data = load_datasets_and_traces()

        # Fast GPU & Ultralytics preflight BEFORE touching DPUs so any environment error fails in <8s
        print('[phase1] initializing GPU evaluator & warming up RTX 4090 D...', flush=True)
        gpu = GpuEvaluator(data['teacher_pt'])
        print(f'[phase1] GPU infer median={gpu.timing_stats["median_ms"]:.3f} ms', flush=True)
        gpu.register_images('test', data['test_images'])
        gpu.register_images('val', data['val_images'])
        _ = gpu.eval_masks_batch('test', [(0, 1), (0, (1 << 256) - 1)])

        # Run B1 first so real DPU ARMv8 timings feed directly into S1/S2/S3/S4
        print(f'[phase1] running B1 on dual DPUs ({len(models)} canonical models)...', flush=True)
        b1 = run_b1_dpu_microbench(data['test_images'], fam, coord, coord_c, models)

        # Inject DPU2 (.53) measured step latency into scores_info
        dpu53_coord_step = b1['dpus']['dpu2_53']['coordinator']['native']['per_step_direct_med_ns']
        scores_info = compute_scores_and_orders(
            data['test_images'], fam, coord, models, b1['dpus']['dpu2_53']['models']
        )
        for k in scores_info:
            scores_info[k]['dpu_coord_step_ns'] = int(round(dpu53_coord_step))

        orders_by_method = {
            'Raster': [list(range(256)) for _ in range(64)],
            'DW-INT8-Preemptive-w16-to-256': scores_info['DW-INT8']['orders_preempt'],
            'DW-INT8-Contig-g0-b05': scores_info['DW-INT8']['orders_contig'],
            'BNN-Preemptive-w16-to-256': scores_info['BNN']['orders_preempt'],
        }
        print('[phase1] precomputing prefix trajectories on GPU 1...', flush=True)
        prefix_probs = precompute_prefix_trajectories(gpu, 'test', orders_by_method, 64)
        print(f'[phase1] prefixes done (uncached={gpu.uncached_calls}, hits={gpu.cache_hits}); running S1...', flush=True)
        s1 = run_s1_reverse_stop_loss(data, gpu, scores_info, prefix_probs)
        print(f'[phase1] S1 done; running S2...', flush=True)
        s2 = run_s2_rtt_mismatch(data, gpu, scores_info, prefix_probs)
        print(f'[phase1] S2 done; running S3...', flush=True)
        s3 = run_s3_continuous_stream(data, gpu, scores_info)
        print(f'[phase1] S3 done (uncached={gpu.uncached_calls}, hits={gpu.cache_hits}); running S4...', flush=True)
        s4 = run_s4_task_a_and_matched_fpr(data, gpu, scores_info, prefix_probs, b1)
        print(f'[phase1] S4 done; finalizing...', flush=True)

        archived_summary = summarize_archived_csv(data['archived_rows'])

        # Compact payload without huge numpy arrays
        payload = dict(
            generated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            environment=env_info,
            data_provenance=dict(
                test_count=len(data['test_meta']),
                val_count=len(data['val_meta']),
                raw_s1_batch_dirs=data['raw_s1_batch_count'],
                task_a_files=data['task_a_files'],
                traces={k: {kk: vv for kk, vv in v.items() if kk != 'rates'} for k, v in data['traces'].items()},
                models={k: str(v) for k, v in models.items()},
                timing_source='all_frames_csv_plus_b1_dpu_microbench' if data['raw_s1_batch_count'] == 0 else 'archived_logs_plus_b1',
            ),
            gpu_evaluator=dict(
                timing_ms=gpu.timing_stats,
                uncached_calls=gpu.uncached_calls,
                cache_hits=gpu.cache_hits,
                batch_audit=gpu.batch_audit,
            ),
            B1=b1,
            S1=s1,
            S2=s2,
            S3=s3,
            S4=s4,
            archived_all_frames_ref=archived_summary,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')

        # Build compact stdout JSON (<60 KB) retaining all aggregate tables while trimming huge raw lists if needed
        compact = json.dumps(payload, separators=(',', ':'), ensure_ascii=False)
        if len(compact) > 55000:
            trimmed = dict(payload)
            trimmed['archived_all_frames_ref'] = {
                k: v for k, v in archived_summary.items() if k.startswith('M1|500000|') or k.startswith('M2|U2-3GPP-Obstructed|')
            }
            compact = json.dumps(trimmed, separators=(',', ':'), ensure_ascii=False)

        print('===TMC_PHASE1_JSON_BEGIN===')
        print(compact)
        print('===TMC_PHASE1_JSON_END===')


if __name__ == '__main__':
    main()
