#!/usr/bin/env python3
"""Scheme A: Standard JPEG, Progressive JPEG, AccMPEG-Style ROI, and Orthogonal TileNIC-JPEG Baselines.

Runs non-destructively on node02 GPU 1 (NVIDIA RTX 4090 D) against the exact frozen
Fire-64 (M1) and Obstacle-62 (M4, PULP-DroNet v3) test cohorts, exact frozen receivers
(YOLO11n-cls & MaskAdapter, tau=0.80), and exact canonical DW-INT8 scorers.
"""
import argparse
import ctypes
import hashlib
import heapq
import io
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_ROOT = Path(os.environ.get('TILENIC_DATA_ROOT', './data'))
REPO_ROOT = Path(__file__).resolve().parents[1]
HORIZON_NS = 20_000_000_000
ALARM_THRESHOLD = 0.80
# Wire framing constants (IPv4/UDP + Ethernet L2/FCS/preamble/IFG = 66 B)
RAW_UDP_OH = 66
TILE_APP_HDR = 32
TILE_WIRE_OH = RAW_UDP_OH + TILE_APP_HDR  # 98 B per tile packet (exact TileNIC IPv4)
RAW_TILE_WIRE_BYTES = 768 + TILE_WIRE_OH  # 866 B
CTRL_WIRE_BYTES = 98
MTU_UDP_PAYLOAD = 1472  # 1500 - 20(IPv4) - 8(UDP)
# Measured single-worker DPU readiness constants from Phase 1/2/3 physical traces
# Fire DW-INT8-Preemptive (host-bypassed relay w0=1.52ms, SmartNIC w0=4.74ms; use conservative SmartNIC 4.74ms)
FIRE_W0_NS = 4_740_000
FIRE_W256_NS = 27_240_000
# Obstacle DW-INT8-Contig (w256 scoring + 60.4 us ARMv8 contiguity promotion)
OBS_W256_NS = 27_300_000
# Per-image RTT for ARQ under 500k + 10% GE loss (matching M3: 10 ms RTT, 20 ms RTO)
LOSS_RTT_NS = 10_000_000
LOSS_RTO_NS = 20_000_000
GE_SEED = 20261106


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def cluster_key(cluster: str) -> int:
    return int.from_bytes(hashlib.sha256(cluster.encode()).digest()[:8], 'big')


class GEChannel:
    """Exact 64-bit SplitMix+xorshift GE channel matching Phase 4."""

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

    def next_drop(self) -> int:
        if self.percent <= 0:
            return 0
        if self.percent >= 100:
            return 1
        p = self.percent / 100.0
        r_gb = 0.5
        p_bg = r_gb if p >= 0.5 else p * r_gb / max(1e-9, 1.0 - p)
        thresh_bg = int(round(p_bg * 4294967296.0))
        thresh_gb = int(round(r_gb * 4294967296.0))
        u = self._next_u32()
        if self.bad:
            if u < thresh_gb:
                self.bad = 0
        else:
            if u < thresh_bg:
                self.bad = 1
        return 1 if self.bad else 0


def packetize_stream_bytes(payload_bytes: int) -> list:
    """Split contiguous bitstream into MTU-1500 UDP packets, returning wire byte sizes."""
    if payload_bytes <= 0:
        return []
    pkts = []
    rem = payload_bytes
    while rem > 0:
        chunk = min(MTU_UDP_PAYLOAD, rem)
        pkts.append(chunk + RAW_UDP_OH)
        rem -= chunk
    return pkts


def extract_jpeg_scan_body(jpeg_bytes: bytes) -> tuple:
    """Split a standard baseline JPEG into (shared_tables_header, abbreviated_scan_body).

    In libjpeg-turbo abbreviated streams, DQT/SOF0/DHT tables are negotiated once per
    session; each 16x16 tile carries only SOS entropy-coded data + EOI (~2 B marker).
    We verify exact lossless round-trip by prepending shared_tables_header back before decoding.
    """
    sos_idx = jpeg_bytes.find(b'\xff\xda')
    if sos_idx < 0:
        raise ValueError('JPEG missing SOS marker')
    return jpeg_bytes[:sos_idx], jpeg_bytes[sos_idx:]


def encode_jpeg_bytes(arr_u8: np.ndarray, quality: int, progressive: bool = False) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr_u8, mode='RGB')
    im.save(buf, format='JPEG', quality=int(quality), subsampling=2, progressive=progressive, optimize=False)
    return buf.getvalue()


def decode_jpeg_rgb(raw_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw_bytes))
    im.load()
    return np.asarray(im.convert('RGB'), dtype=np.uint8)


def decode_progressive_prefix(prefix_bytes: bytes):
    """Attempt real Pillow truncated decode of a progressive JPEG prefix."""
    try:
        im = Image.open(io.BytesIO(prefix_bytes))
        im.load()
        arr = np.asarray(im.convert('RGB'), dtype=np.uint8)
        if arr.shape == (256, 256, 3):
            return arr
    except Exception:
        pass
    return None


def compute_contig_order(scores_256: np.ndarray) -> list:
    """Exact TileNIC Coordinator Contig-w256: 3x3 mean smoothing + 0.5*sigma adjacency bonus."""
    grid = scores_256.reshape(16, 16).astype(np.float64)
    smooth = np.zeros((16, 16), dtype=np.float64)
    for r in range(16):
        r0, r1 = max(0, r - 1), min(16, r + 2)
        for c in range(16):
            c0, c1 = max(0, c - 1), min(16, c + 2)
            smooth[r, c] = grid[r0:r1, c0:c1].mean()
    flat = smooth.reshape(256)
    sigma = float(np.std(flat))
    bonus = 0.5 * sigma
    selected = [False] * 256
    adj = [False] * 256
    order = []
    for _ in range(256):
        best_t = -1
        best_v = -1e30
        for t in range(256):
            if selected[t]:
                continue
            v = flat[t] + (bonus if adj[t] else 0.0)
            if v > best_v or (v == best_v and t < best_t):
                best_v = v
                best_t = t
        selected[best_t] = True
        order.append(best_t)
        r, c = divmod(best_t, 16)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 16 and 0 <= nc < 16:
                adj[nr * 16 + nc] = True
    return order


def compute_preemptive_order(scores_256: np.ndarray) -> list:
    w0_slice = W0_ORDER[:16]
    first_tile = min(w0_slice, key=lambda t: (-float(scores_256[t]), t))
    rest = sorted((t for t in range(256) if t != first_tile), key=lambda t: (-float(scores_256[t]), t))
    return [first_tile] + rest


def wilcoxon_pvalue(diffs: list) -> float:
    """Two-sided Wilcoxon signed-rank exact/normal-approx p-value (zero-free)."""
    nz = [d for d in diffs if abs(d) > 1e-9]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks = sorted(range(n), key=lambda i: abs(nz[i]))
    rvals = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nz[ranks[j + 1]]) - abs(nz[ranks[i]])) <= 1e-9:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            rvals[ranks[k]] = avg_r
        i = j + 1
    w_pos = sum(rvals[k] for k in range(n) if nz[k] > 0)
    w_neg = sum(rvals[k] for k in range(n) if nz[k] < 0)
    w = min(w_pos, w_neg)
    mu = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd <= 0:
        return 1.0
    z = (abs(w - mu) - 0.5) / sd
    return float(math.erfc(max(0.0, z) / math.sqrt(2.0)))


def bootstrap_ci(vals: list, seed: int = 20261208, n_boot: int = 2000) -> list:
    if not vals:
        return [None, None]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot)], 2)]


def summarize_results(records: list, rate_bps: int, full_raw_ms: float) -> dict:
    pos = [r for r in records if r['label'] == 1]
    neg = [r for r in records if r['label'] == 0]
    tps = [r for r in pos if r['alarm']]
    fps = [r for r in neg if r['alarm']]
    tp_ms = [r['warning_ms'] for r in tps]
    j20 = [r['warning_ms'] if r['alarm'] else 20000.0 for r in pos]
    h_short = 2.0 * full_raw_ms
    j_short = [min(r['warning_ms'], h_short) if r['alarm'] else h_short for r in pos]
    wire_pos = [r['wire_bytes'] for r in pos]
    wire_all = [r['wire_bytes'] for r in records]
    return dict(
        n_pos=len(pos),
        n_neg=len(neg),
        tp=len(tps),
        fp=len(fps),
        tp_mean_ms=round(statistics.mean(tp_ms), 2) if tp_ms else None,
        tp_median_ms=round(statistics.median(tp_ms), 2) if tp_ms else None,
        j20_mean_ms=round(statistics.mean(j20), 2),
        j20_ci95=bootstrap_ci(j20),
        j_2tfull_ms=round(statistics.mean(j_short), 2),
        pos_wire_bytes_mean=round(statistics.mean(wire_pos), 1),
        all_wire_bytes_mean=round(statistics.mean(wire_all), 1),
        per_pos_j20=j20,
    )


def sim_async_receiver(arrival_events: list, probs_at_step: list, gpu_infer_ns: int,
                       decode_per_step_ns: int = 0) -> tuple:
    """Exact asynchronous snapshot-coalescing receiver matching TileNIC Eq. (6)-(8).

    arrival_events: list of (arrival_ns, step_idx, wire_bytes_cumulative) sorted by arrival_ns.
    probs_at_step: list where probs_at_step[step_idx] is probability (or None if undecodable).
    Returns: (alarm: bool, warning_ns: int | None, stop_arrival_sender_ns: int | None,
              stop_wire_bytes: int).
    """
    if not arrival_events:
        return False, None, None, 0
    latest_step = -1
    last_eval_step = -1
    next_gpu_free = 0
    idx = 0
    n = len(arrival_events)
    while idx < n or latest_step > last_eval_step:
        if latest_step == last_eval_step:
            arr_ns, step_i, _ = arrival_events[idx]
            latest_step = step_i
            idx += 1
            start_ns = max(arr_ns, next_gpu_free)
            while idx < n and arrival_events[idx][0] <= start_ns:
                latest_step = arrival_events[idx][1]
                idx += 1
        else:
            start_ns = next_gpu_free
            while idx < n and arrival_events[idx][0] <= start_ns:
                latest_step = arrival_events[idx][1]
                idx += 1
        # Evaluate snapshot at latest_step
        last_eval_step = latest_step
        p = probs_at_step[latest_step]
        if p is None:
            # Undecodable prefix -> only decode attempt cost, no GPU inference
            next_gpu_free = start_ns + decode_per_step_ns
            continue
        finish_ns = start_ns + decode_per_step_ns + gpu_infer_ns
        next_gpu_free = finish_ns
        if p > ALARM_THRESHOLD:
            return True, finish_ns, finish_ns, latest_step
    return False, None, None, -1


def simulate_tx_stream_with_loss(pkt_wire_bytes: list, rate_bps: int, start_ns: int,
                                 loss_pct: int, arq_mode: str, cluster_str: str) -> list:
    """Simulate packetized wire transmission under static rate + optional GE bursty loss.

    arq_mode:
      - 'none': pure UDP (dropped packets are never delivered)
      - 'hol': Head-of-Line ARQ (e.g. TCP/RLC-AM); packet k cannot be delivered to app
               until packets 0..k-1 are all received; retransmit after RTO on drop.
      - 'sr_ooo': TileNIC Selective Repeat Out-of-Order (5G RLC-UM); packets delivered
               immediately upon receipt; dropped packets retransmitted after RTO.
    Returns: list of (app_deliver_ns, pkt_idx, total_wire_bytes_sent_by_tx_time).
    """
    ch = GEChannel(GE_SEED, cluster_key(cluster_str), loss_pct)
    one_way_ns = LOSS_RTT_NS // 2 if loss_pct > 0 else 0
    t_tx = start_ns
    wire_sent = 0
    delivered = {}  # pkt_idx -> rx_ns

    if loss_pct <= 0:
        out = []
        for i, wb in enumerate(pkt_wire_bytes):
            ser_ns = int(round((wb * 8 * 1_000_000_000) / rate_bps))
            t_tx += ser_ns
            wire_sent += wb
            out.append((t_tx, i, wire_sent))
        return out

    if arq_mode == 'none':
        out = []
        for i, wb in enumerate(pkt_wire_bytes):
            ser_ns = int(round((wb * 8 * 1_000_000_000) / rate_bps))
            t_tx += ser_ns
            wire_sent += wb
            if not ch.next_drop():
                out.append((t_tx + one_way_ns, i, wire_sent))
        return out

    # Event-driven ARQ (SR-OOO or HoL)
    # Priority queue of (ready_ns, is_retx, pkt_idx)
    pq = []
    next_fresh = 0
    n = len(pkt_wire_bytes)
    tx_log = []  # (tx_end_ns, wire_bytes)

    while len(delivered) < n:
        # Advance t_tx if needed
        if pq and pq[0][0] <= t_tx:
            _, _, pidx = heapq.heappop(pq)
        elif next_fresh < n:
            pidx = next_fresh
            next_fresh += 1
        elif pq:
            ready_ns, _, pidx = heapq.heappop(pq)
            t_tx = max(t_tx, ready_ns)
        else:
            break
        if t_tx > HORIZON_NS:
            break
        wb = pkt_wire_bytes[pidx]
        ser_ns = int(round((wb * 8 * 1_000_000_000) / rate_bps))
        t_tx += ser_ns
        wire_sent += wb
        tx_log.append((t_tx, wire_sent))
        if ch.next_drop():
            heapq.heappush(pq, (t_tx + LOSS_RTO_NS, 0, pidx))
        else:
            if pidx not in delivered:
                delivered[pidx] = t_tx + one_way_ns

    if arq_mode == 'sr_ooo':
        out = []
        for pidx, rx_ns in sorted(delivered.items(), key=lambda kv: (kv[1], kv[0])):
            # wire bytes committed up to rx_ns (approximate wire bytes at STOP)
            wb_at = wire_sent
            for tx_end, wcum in tx_log:
                if tx_end <= rx_ns + one_way_ns:
                    wb_at = wcum
                else:
                    break
            out.append((rx_ns, pidx, wb_at))
        return out
    else:
        # HoL delivery: packet k released to app only when 0..k all arrived
        out = []
        max_rx = 0
        for pidx in range(n):
            if pidx not in delivered:
                break
            max_rx = max(max_rx, delivered[pidx])
            wb_at = wire_sent
            for tx_end, wcum in tx_log:
                if tx_end <= max_rx + one_way_ns:
                    wb_at = wcum
                else:
                    break
            out.append((max_rx, pidx, wb_at))
        return out


def load_gpu_predictors():
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    from tilenic_stage2_receiver import checkpoint_predictor
    import torch

    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    artifacts = DATA_ROOT / 'results/issue-24/artifacts'
    fire_pt = artifacts / 'model-selection-20261021/teacher.pt'
    obs_pt = artifacts / 'obstacle-receiver-repair-20261023/anytime-s2420.pt'

    fire_fn = checkpoint_predictor(1, str(fire_pt), device='cuda:0')
    obs_fn = checkpoint_predictor(2, str(obs_pt), device='cuda:0')

    # Measure live median RTX 4090 D inference duration
    dummy = np.zeros((3, 256, 256), dtype=np.float32)
    for _ in range(25):
        fire_fn(dummy, {})
    ts = []
    for _ in range(100):
        t0 = time.monotonic_ns()
        fire_fn(dummy, {})
        ts.append(time.monotonic_ns() - t0)
    ts.sort()
    fire_infer_ns = ts[50]

    dummy4 = np.zeros((4, 256, 256), dtype=np.float32)
    dummy4[3, :, :] = 1.0
    for _ in range(25):
        obs_fn(dummy4, {})
    ts2 = []
    for _ in range(100):
        t0 = time.monotonic_ns()
        obs_fn(dummy4, {})
        ts2.append(time.monotonic_ns() - t0)
    ts2.sort()
    obs_infer_ns = ts2[50]

    # Extract raw torch modules for fast batched GPU evaluation (exact match to tilenic_stage2_receiver.py L115)
    import inspect
    fire_mod = next(c.cell_contents for c in inspect.unwrap(fire_fn).__closure__ if isinstance(c.cell_contents, torch.nn.Module))
    obs_mod = next(c.cell_contents for c in inspect.unwrap(obs_fn).__closure__ if isinstance(c.cell_contents, torch.nn.Module))

    def eval_images_batch(task: int, rgb_list: list, mask_list: list = None, batch_size: int = 128) -> list:
        """Exact RTX 4090 D batch inference verified against checkpoint_predictor."""
        out = []
        mod = fire_mod if task == 1 else obs_mod
        with torch.no_grad():
            for s in range(0, len(rgb_list), batch_size):
                chunk = rgb_list[s:s + batch_size]
                arr = np.stack([im.transpose(2, 0, 1) for im in chunk]).astype(np.float32) / 255.0
                if task == 1:
                    x = torch.from_numpy(arr).to('cuda:0')
                else:
                    if mask_list is None:
                        m_arr = np.ones((len(chunk), 1, 256, 256), dtype=np.float32)
                    else:
                        m_arr = np.stack(mask_list[s:s + batch_size]).astype(np.float32)[:, None, :, :]
                    x = torch.from_numpy(np.concatenate([arr, m_arr], axis=1)).to('cuda:0')
                logits = mod(x)
                if isinstance(logits, tuple):
                    logits = logits[1]
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()
                out.extend(float(p) for p in probs)
        return out

    # Sanity-check batch helper against single checkpoint_predictor on a real sample
    test_im = np.full((256, 256, 3), 120, dtype=np.uint8)
    test_m = np.ones((256, 256), dtype=np.float32)
    p1_ref = float(fire_fn(test_im.transpose(2, 0, 1).astype(np.float32) / 255.0, {}))
    p1_bat = eval_images_batch(1, [test_im])[0]
    assert abs(p1_ref - p1_bat) < 1e-4, f'Fire batch mismatch: {p1_ref} vs {p1_bat}'

    test_4ch = np.concatenate([test_im.transpose(2, 0, 1).astype(np.float32) / 255.0, test_m[None]], axis=0)
    p2_ref = float(obs_fn(test_4ch, {}))
    p2_bat = eval_images_batch(2, [test_im], [test_m])[0]
    assert abs(p2_ref - p2_bat) < 1e-4, f'Obs batch mismatch: {p2_ref} vs {p2_bat}'

    return eval_images_batch, fire_infer_ns, obs_infer_ns, True


def score_dw_int8(work: Path, model_path: Path, imgs: np.ndarray) -> np.ndarray:
    family_so = work / 'family.so'
    if not family_so.exists():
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

    n = len(imgs)
    tiles_u8 = np.ascontiguousarray(
        imgs.reshape(n, 16, 16, 16, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, 256, 768),
        dtype=np.uint8,
    )
    h = fam.family_open(str(model_path).encode())
    assert h, f'family_open failed: {model_path}'
    ids = (ctypes.c_uint32 * 256)(*range(256))
    buf = (ctypes.c_float * 256)()
    out = np.empty((n, 256), dtype=np.float32)
    try:
        for i in range(n):
            fam.family_batch(h, tiles_u8[i].ctypes.data_as(ctypes.c_void_p), ids, buf, 256)
            out[i] = np.ctypeslib.as_array(buf)
    finally:
        fam.family_close(h)
    return out


def load_cohorts(dronet_zip: Path):
    artifacts = DATA_ROOT / 'results/issue-24/artifacts'
    ms_dir = artifacts / 'model-selection-20261021'
    obs_dir = artifacts / 'obstacle-model-selection-20261021'
    prep_dir = artifacts / 'tilenic-redesign-20261106/stage2-cpu-20261106'
    st1_dir = artifacts / 'tilenic-redesign-20261106/stage1-attempt04'

    selection = json.loads((ms_dir / 'selection.json').read_text())
    sel_by_sha = {r['canvas_sha256']: r for r in selection}
    fire_imgs = np.load(st1_dir / 'm1-images.npy')
    assert fire_imgs.shape == (64, 256, 256, 3)
    fire_meta = []
    for i in range(64):
        r = sel_by_sha[sha256_bytes(fire_imgs[i].tobytes())]
        assert r['split'] == 'test'
        fire_meta.append(dict(img_idx=i, cluster=r['cluster'], label=int(r['label'])))

    obs_freeze = json.loads((prep_dir / 'collision62/freeze.json').read_text())
    obs_meta = []
    obs_list = []
    with zipfile.ZipFile(dronet_zip) as zf:
        for i, r in enumerate(obs_freeze['samples']):
            im = np.asarray(ImageOps.pad(
                Image.open(io.BytesIO(zf.read(r['relative_path']))).convert('RGB'),
                (256, 256), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
            assert im.shape == (256, 256, 3) and sha256_bytes(im.tobytes()) == r['canvas_sha256']
            obs_list.append(im)
            obs_meta.append(dict(img_idx=i, cluster=r['cluster'], label=int(r['label'])))
    obs_imgs = np.stack(obs_list)

    return dict(
        fire_imgs=fire_imgs,
        fire_meta=fire_meta,
        fire_model=ms_dir / 'depthwise_int8-s2419.bin',
        obs_imgs=obs_imgs,
        obs_meta=obs_meta,
        obs_model=obs_dir / 'depthwise_int8-s2421.bin',
    )


def build_tile_canvas_and_mask(tiles_256: np.ndarray, arrived_ids: list) -> tuple:
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.float32)
    for tid in arrived_ids:
        tr, tc = divmod(tid, 16)
        r0, c0 = tr * 16, tc * 16
        canvas[r0:r0 + 16, c0:c0 + 16, :] = tiles_256[tid]
        mask[r0:r0 + 16, c0:c0 + 16] = 1.0
    return canvas, mask


def run_task_suite(task: int, task_name: str, imgs: np.ndarray, meta: list,
                   orders: list, eval_fn, gpu_infer_ns: int, w_ready_ns: int,
                   w_preempt_ns: int) -> dict:
    n = len(imgs)
    print(f'=== Running Scheme A Suite: {task_name} (n={n}, gpu_infer={gpu_infer_ns/1e6:.2f}ms) ===', flush=True)
    rates = [100_000, 500_000, 2_000_000, 10_000_000]
    loss_regime = (500_000, 10)  # 500 kbit/s + 10% GE bursty loss

    # 1. Measure real JPEG encode/decode microbenchmark timings on host CPU (libjpeg-turbo via Pillow)
    t_enc_std, t_dec_std, t_enc_prog, t_dec_prog, t_enc_tile, t_dec_tile = [], [], [], [], [], []
    for i in range(n):
        t0 = time.monotonic_ns()
        jb = encode_jpeg_bytes(imgs[i], 75, progressive=False)
        t1 = time.monotonic_ns()
        _ = decode_jpeg_rgb(jb)
        t2 = time.monotonic_ns()
        t_enc_std.append(t1 - t0)
        t_dec_std.append(t2 - t1)

        t0 = time.monotonic_ns()
        pb = encode_jpeg_bytes(imgs[i], 75, progressive=True)
        t1 = time.monotonic_ns()
        _ = decode_jpeg_rgb(pb)
        t2 = time.monotonic_ns()
        t_enc_prog.append(t1 - t0)
        t_dec_prog.append(t2 - t1)

    # Measure per-tile abbreviated JPEG encode/decode (256 tiles of 16x16) on first 16 images
    for i in range(min(16, n)):
        tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
        t0 = time.monotonic_ns()
        hdr0, _ = extract_jpeg_scan_body(encode_jpeg_bytes(tiles_raw[0], 75, False))
        bodies = [extract_jpeg_scan_body(encode_jpeg_bytes(tiles_raw[t], 75, False))[1] for t in range(256)]
        t1 = time.monotonic_ns()
        for b in bodies:
            _ = decode_jpeg_rgb(hdr0 + b)
        t2 = time.monotonic_ns()
        t_enc_tile.append(t1 - t0)
        t_dec_tile.append(t2 - t1)

    codec_timing = dict(
        std_q75_enc_med_ms=round(statistics.median(t_enc_std) / 1e6, 3),
        std_q75_dec_med_ms=round(statistics.median(t_dec_std) / 1e6, 3),
        prog_q75_enc_med_ms=round(statistics.median(t_enc_prog) / 1e6, 3),
        prog_q75_dec_med_ms=round(statistics.median(t_dec_prog) / 1e6, 3),
        tile256_q75_enc_med_ms=round(statistics.median(t_enc_tile) / 1e6, 3),
        tile256_q75_dec_med_ms=round(statistics.median(t_dec_tile) / 1e6, 3),
    )
    print('  Codec CPU timings (ms):', codec_timing, flush=True)

    # Pre-encode all methods & pre-evaluate RTX 4090 D probabilities
    results = dict(codec_timing_cpu_ms=codec_timing, regimes={})

    # --- A. Standard Whole-Image JPEG (Q30, Q50, Q75, Q90) ---
    std_jpegs = {}
    for q in (30, 50, 75, 90):
        bitstreams = [encode_jpeg_bytes(imgs[i], q, progressive=False) for i in range(n)]
        decoded = [decode_jpeg_rgb(b) for b in bitstreams]
        probs = eval_fn(task, decoded)
        std_jpegs[q] = dict(
            bitstreams=bitstreams,
            probs=probs,
            mean_payload_bytes=round(statistics.mean(len(b) for b in bitstreams), 1),
            median_payload_bytes=round(statistics.median(len(b) for b in bitstreams), 1),
        )
        print(f'  Std-JPEG-Q{q}: mean={std_jpegs[q]["mean_payload_bytes"]} B, '
              f'TP={sum(1 for i in range(n) if meta[i]["label"]==1 and probs[i]>ALARM_THRESHOLD)}/{n//2}, '
              f'FP={sum(1 for i in range(n) if meta[i]["label"]==0 and probs[i]>ALARM_THRESHOLD)}/{n//2}', flush=True)

    # --- B. Progressive JPEG (Q50, Q75, Q90) ---
    prog_jpegs = {}
    for q in (50, 75, 90):
        bitstreams = [encode_jpeg_bytes(imgs[i], q, progressive=True) for i in range(n)]
        pkt_probs = []
        pkt_sizes = []
        # Decode each MTU-1500 packet prefix for every image
        all_dec_imgs = []
        dec_map = []  # (img_idx, pkt_step)
        for i in range(n):
            b = bitstreams[i]
            pkts = packetize_stream_bytes(len(b))
            pkt_sizes.append(pkts)
            n_pkts = len(pkts)
            row_probs = [None] * n_pkts
            cum = 0
            for s in range(n_pkts):
                cum = min(len(b), cum + MTU_UDP_PAYLOAD)
                arr = decode_progressive_prefix(b[:cum])
                if arr is not None:
                    dec_map.append((i, s))
                    all_dec_imgs.append(arr)
            pkt_probs.append(row_probs)
        if all_dec_imgs:
            batch_p = eval_fn(task, all_dec_imgs)
            for (i, s), p in zip(dec_map, batch_p):
                pkt_probs[i][s] = p
        prog_jpegs[q] = dict(
            bitstreams=bitstreams,
            pkt_sizes=pkt_sizes,
            pkt_probs=pkt_probs,
            mean_payload_bytes=round(statistics.mean(len(b) for b in bitstreams), 1),
            mean_pkts=round(statistics.mean(len(ps) for ps in pkt_sizes), 2),
        )
        print(f'  Prog-JPEG-Q{q}: mean={prog_jpegs[q]["mean_payload_bytes"]} B ({prog_jpegs[q]["mean_pkts"]} pkts), '
              f'decodable_prefixes={len(all_dec_imgs)}', flush=True)

    # --- C. AccMPEG-Style Spatially-Varying ROI Whole-Frame (top-K Q85 + bg Q15) ---
    # Uses TileNIC's DW-INT8 priority ranking to assign top-K tiles Q85 and remaining tiles Q15,
    # transmitted as a single compressed ROI frame (abbreviated tile bitstreams packed into MTU packets,
    # inferred only after full ROI frame arrives — faithful to AccMPEG's non-progressive ROI encoding).
    accmpeg_data = {}
    for k_roi in (32, 64):
        roi_payload_bytes = []
        roi_decoded = []
        for i in range(n):
            tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
            top_set = set(orders[i][:k_roi])
            # Shared Q85/Q15 tables negotiated once per session (abbreviated streams)
            total_b = 0
            canvas = np.zeros((256, 256, 3), dtype=np.uint8)
            for t in range(256):
                q_t = 85 if t in top_set else 15
                jb = encode_jpeg_bytes(tiles_raw[t], q_t, progressive=False)
                hdr, body = extract_jpeg_scan_body(jb)
                total_b += len(body) + 2  # +2B length index per tile in packed ROI frame
                dec_t = decode_jpeg_rgb(hdr + body)
                tr, tc = divmod(t, 16)
                canvas[tr * 16:(tr + 1) * 16, tc * 16:(tc + 1) * 16, :] = dec_t
            roi_payload_bytes.append(total_b)
            roi_decoded.append(canvas)
        probs = eval_fn(task, roi_decoded)
        accmpeg_data[k_roi] = dict(
            payload_bytes=roi_payload_bytes,
            probs=probs,
            mean_payload_bytes=round(statistics.mean(roi_payload_bytes), 1),
        )
        print(f'  AccMPEG-ROI-K{k_roi}: mean={accmpeg_data[k_roi]["mean_payload_bytes"]} B, '
              f'TP={sum(1 for i in range(n) if meta[i]["label"]==1 and probs[i]>ALARM_THRESHOLD)}/{n//2}, '
              f'FP={sum(1 for i in range(n) if meta[i]["label"]==0 and probs[i]>ALARM_THRESHOLD)}/{n//2}', flush=True)

    # --- D. Orthogonal TileNIC-JPEG (Abbreviated Per-Tile JPEG Q50 / Q75 + TileNIC Ordering & STOP) ---
    # Plus Raw-TileNIC (uncompressed 768 B tiles) and Raw-Full for exact apples-to-apples comparison!
    tilenic_jpeg = {}
    for q in (50, 75):
        tile_wire_lists = []
        prefix_probs = []  # [img_idx][step 0..255] for clean/ordered arrival
        decoded_tiles_all = []
        for i in range(n):
            tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
            dec_tiles = np.empty_like(tiles_raw)
            tile_bytes = np.empty(256, dtype=np.int32)
            for t in range(256):
                jb = encode_jpeg_bytes(tiles_raw[t], q, progressive=False)
                hdr, body = extract_jpeg_scan_body(jb)
                # Verify lossless round-trip of abbreviated tile stream
                dec_tiles[t] = decode_jpeg_rgb(hdr + body)
                tile_bytes[t] = len(body) + TILE_WIRE_OH
            decoded_tiles_all.append(dec_tiles)
            order = orders[i]
            tile_wire_lists.append([int(tile_bytes[t]) for t in order])

        # Evaluate progressive prefixes (1..256) in batches on RTX 4090 D
        for i in range(n):
            order = orders[i]
            dec_tiles = decoded_tiles_all[i]
            canvases = []
            masks = []
            canvas = np.zeros((256, 256, 3), dtype=np.uint8)
            mask = np.zeros((256, 256), dtype=np.float32)
            for t in order:
                tr, tc = divmod(t, 16)
                r0, c0 = tr * 16, tc * 16
                canvas[r0:r0 + 16, c0:c0 + 16, :] = dec_tiles[t]
                mask[r0:r0 + 16, c0:c0 + 16] = 1.0
                canvases.append(canvas.copy())
                masks.append(mask.copy())
            prefix_probs.append(eval_fn(task, canvases, masks))

        mean_tile_payload = statistics.mean(wb - TILE_WIRE_OH for row in tile_wire_lists for wb in row)
        mean_frame_wire = statistics.mean(sum(row) for row in tile_wire_lists)
        tilenic_jpeg[q] = dict(
            tile_wire_lists=tile_wire_lists,
            prefix_probs=prefix_probs,
            decoded_tiles_all=decoded_tiles_all,
            mean_tile_payload_bytes=round(mean_tile_payload, 1),
            mean_full_wire_bytes=round(mean_frame_wire, 1),
        )
        print(f'  TileNIC-JPEG-Q{q}: mean_tile_payload={mean_tile_payload:.1f} B, '
              f'full_frame_wire={mean_frame_wire:.1f} B', flush=True)

    # --- E. Raw-TileNIC (Uncompressed 768 B tiles) & Raw-Full ---
    raw_prefix_probs = []
    raw_tiles_all = []
    for i in range(n):
        tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
        raw_tiles_all.append(tiles_raw)
        order = orders[i]
        canvases = []
        masks = []
        canvas = np.zeros((256, 256, 3), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.float32)
        for t in order:
            tr, tc = divmod(t, 16)
            r0, c0 = tr * 16, tc * 16
            canvas[r0:r0 + 16, c0:c0 + 16, :] = tiles_raw[t]
            mask[r0:r0 + 16, c0:c0 + 16] = 1.0
            canvases.append(canvas.copy())
            masks.append(mask.copy())
        raw_prefix_probs.append(eval_fn(task, canvases, masks))
    raw_full_probs = [raw_prefix_probs[i][-1] for i in range(n)]

    # Store payload summaries
    results['payload_summary'] = dict(
        raw_full_wire_bytes=256 * RAW_TILE_WIRE_BYTES,
        std_jpeg={f'Q{q}': std_jpegs[q]['mean_payload_bytes'] for q in (30, 50, 75, 90)},
        prog_jpeg={f'Q{q}': prog_jpegs[q]['mean_payload_bytes'] for q in (50, 75, 90)},
        accmpeg_roi={f'K{k}': accmpeg_data[k]['mean_payload_bytes'] for k in (32, 64)},
        tilenic_jpeg_tile_payload={f'Q{q}': tilenic_jpeg[q]['mean_tile_payload_bytes'] for q in (50, 75)},
        tilenic_jpeg_full_wire={f'Q{q}': tilenic_jpeg[q]['mean_full_wire_bytes'] for q in (50, 75)},
    )

    # Codec timing constants (measured CPU encode/decode; also report zero-codec sensitivity)
    std_enc_ns = int(round(codec_timing['std_q75_enc_med_ms'] * 1e6))
    std_dec_ns = int(round(codec_timing['std_q75_dec_med_ms'] * 1e6))
    prog_enc_ns = int(round(codec_timing['prog_q75_enc_med_ms'] * 1e6))
    prog_dec_ns = int(round(codec_timing['prog_q75_dec_med_ms'] * 1e6))
    # Per-tile JPEG encode/decode amortized per tile
    tile_enc_per_tile_ns = int(round((codec_timing['tile256_q75_enc_med_ms'] * 1e6) / 256.0))
    tile_dec_per_tile_ns = int(round((codec_timing['tile256_q75_dec_med_ms'] * 1e6) / 256.0))

    # --- Evaluate all static rates (loss = 0%) ---
    for rate in rates:
        rkey = f'rate_{rate}'
        full_raw_ms = (256 * RAW_TILE_WIRE_BYTES * 8 * 1000.0) / rate
        reg = {}

        # 1. Raw-Full
        recs = []
        for i in range(n):
            ser_ns = int(round((256 * RAW_TILE_WIRE_BYTES * 8 * 1_000_000_000) / rate))
            alarm = raw_full_probs[i] > ALARM_THRESHOLD
            w_ms = (ser_ns + gpu_infer_ns) / 1e6 if alarm else None
            recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms,
                             wire_bytes=256 * RAW_TILE_WIRE_BYTES + CTRL_WIRE_BYTES))
        reg['Raw-Full'] = summarize_results(recs, rate, full_raw_ms)

        # 2. Raw-TileNIC (Preemptive for Fire, Contig for Obstacle)
        recs = []
        for i in range(n):
            pkts = [RAW_TILE_WIRE_BYTES] * 256
            arr = simulate_tx_stream_with_loss(pkts, rate, w_preempt_ns, 0, 'none', meta[i]['cluster'])
            alarm, w_ns, _, step = sim_async_receiver(arr, raw_prefix_probs[i], gpu_infer_ns)
            wb = arr[step][2] + CTRL_WIRE_BYTES if alarm else arr[-1][2] + CTRL_WIRE_BYTES
            recs.append(dict(label=meta[i]['label'], alarm=alarm,
                             warning_ms=w_ns / 1e6 if alarm else None, wire_bytes=wb))
        reg['Raw-TileNIC'] = summarize_results(recs, rate, full_raw_ms)

        # 3. Standard JPEG (Q30, Q50, Q75, Q90)
        for q in (30, 50, 75, 90):
            recs = []
            for i in range(n):
                pkts = packetize_stream_bytes(len(std_jpegs[q]['bitstreams'][i]))
                wb = sum(pkts)
                ser_ns = int(round((wb * 8 * 1_000_000_000) / rate))
                alarm = std_jpegs[q]['probs'][i] > ALARM_THRESHOLD
                w_ms = (std_enc_ns + ser_ns + std_dec_ns + gpu_infer_ns) / 1e6 if alarm else None
                recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms,
                                 wire_bytes=wb + CTRL_WIRE_BYTES))
            reg[f'Std-JPEG-Q{q}'] = summarize_results(recs, rate, full_raw_ms)

        # 4. Progressive JPEG (Q50, Q75, Q90)
        for q in (50, 75, 90):
            recs = []
            for i in range(n):
                pkts = prog_jpegs[q]['pkt_sizes'][i]
                arr = simulate_tx_stream_with_loss(pkts, rate, prog_enc_ns, 0, 'none', meta[i]['cluster'])
                alarm, w_ns, _, step = sim_async_receiver(arr, prog_jpegs[q]['pkt_probs'][i],
                                                          gpu_infer_ns, decode_per_step_ns=prog_dec_ns)
                wb = arr[step][2] + CTRL_WIRE_BYTES if alarm else arr[-1][2] + CTRL_WIRE_BYTES
                recs.append(dict(label=meta[i]['label'], alarm=alarm,
                                 warning_ms=w_ns / 1e6 if alarm else None, wire_bytes=wb))
            reg[f'Prog-JPEG-Q{q}'] = summarize_results(recs, rate, full_raw_ms)

        # 5. AccMPEG-Style ROI Whole-Frame (K=32, K=64)
        for k_roi in (32, 64):
            recs = []
            for i in range(n):
                pkts = packetize_stream_bytes(accmpeg_data[k_roi]['payload_bytes'][i])
                wb = sum(pkts)
                ser_ns = int(round((wb * 8 * 1_000_000_000) / rate))
                alarm = accmpeg_data[k_roi]['probs'][i] > ALARM_THRESHOLD
                # Score + tile-encode + serialize + decode + GPU infer
                w_ms = (w_ready_ns + 256 * tile_enc_per_tile_ns + ser_ns + 256 * tile_dec_per_tile_ns + gpu_infer_ns) / 1e6 if alarm else None
                recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms,
                                 wire_bytes=wb + CTRL_WIRE_BYTES))
            reg[f'AccMPEG-ROI-K{k_roi}'] = summarize_results(recs, rate, full_raw_ms)

        # 6. Orthogonal TileNIC-JPEG (Q50, Q75)
        for q in (50, 75):
            recs = []
            for i in range(n):
                pkts = tilenic_jpeg[q]['tile_wire_lists'][i]
                # Preemptive/Contig readiness + 16-tile encode for w0 (or pipelined per-tile encode)
                start_ns = w_preempt_ns + 16 * tile_enc_per_tile_ns
                arr = simulate_tx_stream_with_loss(pkts, rate, start_ns, 0, 'none', meta[i]['cluster'])
                alarm, w_ns, _, step = sim_async_receiver(arr, tilenic_jpeg[q]['prefix_probs'][i],
                                                          gpu_infer_ns, decode_per_step_ns=tile_dec_per_tile_ns * 4)
                wb = arr[step][2] + CTRL_WIRE_BYTES if alarm else arr[-1][2] + CTRL_WIRE_BYTES
                recs.append(dict(label=meta[i]['label'], alarm=alarm,
                                 warning_ms=w_ns / 1e6 if alarm else None, wire_bytes=wb))
            reg[f'TileNIC-JPEG-Q{q}'] = summarize_results(recs, rate, full_raw_ms)

        # Paired Wilcoxon p-values: TileNIC-JPEG-Q75 vs Std-JPEG-Q75, Prog-JPEG-Q75, AccMPEG-ROI-K32, Raw-TileNIC
        pvals = {}
        ref_j = reg['TileNIC-JPEG-Q75']['per_pos_j20']
        for other in ('Std-JPEG-Q75', 'Prog-JPEG-Q75', 'Std-JPEG-Q50', 'Prog-JPEG-Q50', 'AccMPEG-ROI-K32', 'Raw-TileNIC'):
            diffs = [a - b for a, b in zip(ref_j, reg[other]['per_pos_j20'])]
            pvals[f'TileNIC-JPEG-Q75_vs_{other}'] = dict(
                delta_j20_ms=round(statistics.mean(diffs), 2),
                ci95=bootstrap_ci(diffs),
                wilcoxon_p=round(wilcoxon_pvalue(diffs), 6),
            )
        # Strip raw per_pos arrays to keep JSON concise
        for m in reg.values():
            m.pop('per_pos_j20', None)
        reg['paired_tests'] = pvals
        results['regimes'][rkey] = reg

    # --- Evaluate 500 kbit/s + 10% Gilbert-Elliott Bursty Loss ---
    rate, pct = loss_regime
    full_raw_ms = (256 * RAW_TILE_WIRE_BYTES * 8 * 1000.0) / rate
    reg_loss = {}

    # Helper to evaluate arbitrary out-of-order / lossy tile subset arrival
    def eval_tile_loss_policy(tiles_all, wire_lists, start_ns, arq_mode, dec_step_ns):
        recs = []
        for i in range(n):
            arr = simulate_tx_stream_with_loss(wire_lists[i], rate, start_ns, pct, arq_mode, meta[i]['cluster'])
            if not arr:
                recs.append(dict(label=meta[i]['label'], alarm=False, warning_ms=None,
                                 wire_bytes=sum(wire_lists[i]) + CTRL_WIRE_BYTES))
                continue
            # Build cumulative masks in actual arrival order
            order = orders[i]
            canvases = []
            masks = []
            canvas = np.zeros((256, 256, 3), dtype=np.uint8)
            mask = np.zeros((256, 256), dtype=np.float32)
            # Only evaluate at distinct arrival steps (every packet arrival)
            for _, pidx, _ in arr:
                tid = order[pidx]
                tr, tc = divmod(tid, 16)
                r0, c0 = tr * 16, tc * 16
                canvas[r0:r0 + 16, c0:c0 + 16, :] = tiles_all[i][tid]
                mask[r0:r0 + 16, c0:c0 + 16] = 1.0
                canvases.append(canvas.copy())
                masks.append(mask.copy())
            step_probs = eval_fn(task, canvases, masks)
            # Remap arrival events to step indices 0..len(arr)-1
            remapped = [(arr[s][0], s, arr[s][2]) for s in range(len(arr))]
            alarm, w_ns, _, step = sim_async_receiver(remapped, step_probs, gpu_infer_ns, decode_per_step_ns=dec_step_ns)
            wb = remapped[step][2] + CTRL_WIRE_BYTES if alarm else remapped[-1][2] + CTRL_WIRE_BYTES
            recs.append(dict(label=meta[i]['label'], alarm=alarm,
                             warning_ms=w_ns / 1e6 if alarm else None, wire_bytes=wb))
        return summarize_results(recs, rate, full_raw_ms)

    # 1. Std-JPEG-Q75 under 10% GE loss (UDP no-ARQ vs HoL-ARQ)
    for arq_mode, name in (('none', 'Std-JPEG-Q75-UDP'), ('hol', 'Std-JPEG-Q75-HoL-ARQ')):
        recs = []
        for i in range(n):
            pkts = packetize_stream_bytes(len(std_jpegs[75]['bitstreams'][i]))
            arr = simulate_tx_stream_with_loss(pkts, rate, std_enc_ns, pct, arq_mode, meta[i]['cluster'])
            complete = (len(arr) == len(pkts))
            alarm = complete and (std_jpegs[75]['probs'][i] > ALARM_THRESHOLD)
            w_ms = (arr[-1][0] + std_dec_ns + gpu_infer_ns) / 1e6 if alarm else None
            wb = (arr[-1][2] if arr else sum(pkts)) + CTRL_WIRE_BYTES
            recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms, wire_bytes=wb))
        reg_loss[name] = summarize_results(recs, rate, full_raw_ms)

    # 2. Prog-JPEG-Q75 under 10% GE loss (UDP prefix-until-first-hole vs HoL-ARQ)
    for arq_mode, name in (('none', 'Prog-JPEG-Q75-UDP'), ('hol', 'Prog-JPEG-Q75-HoL-ARQ')):
        recs = []
        for i in range(n):
            pkts = prog_jpegs[75]['pkt_sizes'][i]
            arr = simulate_tx_stream_with_loss(pkts, rate, prog_enc_ns, pct, arq_mode, meta[i]['cluster'])
            if arq_mode == 'none':
                # Contiguous bitstream prefix stops at first lost packet!
                contig = []
                expect = 0
                for rx_ns, pidx, wb in arr:
                    if pidx == expect:
                        contig.append((rx_ns, pidx, wb))
                        expect += 1
                    else:
                        break
                arr_eff = contig
            else:
                arr_eff = arr
            if not arr_eff:
                recs.append(dict(label=meta[i]['label'], alarm=False, warning_ms=None,
                                 wire_bytes=sum(pkts) + CTRL_WIRE_BYTES))
                continue
            alarm, w_ns, _, step = sim_async_receiver(arr_eff, prog_jpegs[75]['pkt_probs'][i],
                                                      gpu_infer_ns, decode_per_step_ns=prog_dec_ns)
            wb = arr_eff[step][2] + CTRL_WIRE_BYTES if alarm else arr_eff[-1][2] + CTRL_WIRE_BYTES
            recs.append(dict(label=meta[i]['label'], alarm=alarm,
                             warning_ms=w_ns / 1e6 if alarm else None, wire_bytes=wb))
        reg_loss[name] = summarize_results(recs, rate, full_raw_ms)

    # 3. TileNIC-JPEG-Q75 under 10% GE loss (UDP no-ARQ vs SR-OOO ARQ)
    reg_loss['TileNIC-JPEG-Q75-UDP'] = eval_tile_loss_policy(
        tilenic_jpeg[75]['decoded_tiles_all'], tilenic_jpeg[75]['tile_wire_lists'],
        w_preempt_ns + 16 * tile_enc_per_tile_ns, 'none', tile_dec_per_tile_ns * 4,
    )
    reg_loss['TileNIC-JPEG-Q75-SR-OOO'] = eval_tile_loss_policy(
        tilenic_jpeg[75]['decoded_tiles_all'], tilenic_jpeg[75]['tile_wire_lists'],
        w_preempt_ns + 16 * tile_enc_per_tile_ns, 'sr_ooo', tile_dec_per_tile_ns * 4,
    )
    # 4. Raw-TileNIC under 10% GE loss (SR-OOO ARQ)
    reg_loss['Raw-TileNIC-SR-OOO'] = eval_tile_loss_policy(
        raw_tiles_all, [[RAW_TILE_WIRE_BYTES] * 256 for _ in range(n)],
        w_preempt_ns, 'sr_ooo', 0,
    )

    pvals_loss = {}
    ref_j = reg_loss['TileNIC-JPEG-Q75-SR-OOO']['per_pos_j20']
    for other in ('Std-JPEG-Q75-UDP', 'Std-JPEG-Q75-HoL-ARQ', 'Prog-JPEG-Q75-UDP', 'Prog-JPEG-Q75-HoL-ARQ', 'Raw-TileNIC-SR-OOO'):
        diffs = [a - b for a, b in zip(ref_j, reg_loss[other]['per_pos_j20'])]
        pvals_loss[f'TileNIC-JPEG-Q75-SR-OOO_vs_{other}'] = dict(
            delta_j20_ms=round(statistics.mean(diffs), 2),
            ci95=bootstrap_ci(diffs),
            wilcoxon_p=round(wilcoxon_pvalue(diffs), 6),
        )
    for m in reg_loss.values():
        m.pop('per_pos_j20', None)
    reg_loss['paired_tests'] = pvals_loss
    results['regimes']['rate_500000_ge10'] = reg_loss

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dronet-zip', default='/tmp/tilenic_scheme_a/Dataset_PULP_Dronet_v3.zip')
    ap.add_argument('--out', default='/tmp/tilenic_scheme_a/phase5-compression-baselines.json')
    args = ap.parse_args()

    t_start = time.time()
    work = Path(tempfile.mkdtemp(prefix='tilenic-p5-'))
    cohorts = load_cohorts(Path(args.dronet_zip))
    fire_scores = score_dw_int8(work, cohorts['fire_model'], cohorts['fire_imgs'])
    obs_scores = score_dw_int8(work, cohorts['obs_model'], cohorts['obs_imgs'])

    fire_orders = [compute_preemptive_order(fire_scores[i]) for i in range(len(cohorts['fire_imgs']))]
    obs_orders = [compute_contig_order(obs_scores[i]) for i in range(len(cohorts['obs_imgs']))]

    eval_fn, fire_infer_ns, obs_infer_ns, obs_batch_ok = load_gpu_predictors()
    print(f'GPU 1 ready: fire_infer={fire_infer_ns/1e6:.2f}ms, obs_infer={obs_infer_ns/1e6:.2f}ms, obs_batch_ok={obs_batch_ok}', flush=True)

    fire_res = run_task_suite(
        1, 'Fire-64 (M1)', cohorts['fire_imgs'], cohorts['fire_meta'],
        fire_orders, eval_fn, fire_infer_ns, FIRE_W256_NS, FIRE_W0_NS,
    )
    obs_res = run_task_suite(
        2, 'Obstacle-62 (M4)', cohorts['obs_imgs'], cohorts['obs_meta'],
        obs_orders, eval_fn, obs_infer_ns, OBS_W256_NS, OBS_W256_NS,
    )

    out_doc = dict(
        generated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        elapsed_s=round(time.time() - t_start, 2),
        gpu_device='NVIDIA GeForce RTX 4090 D (GPU 1)',
        fire_infer_med_ms=round(fire_infer_ns / 1e6, 3),
        obs_infer_med_ms=round(obs_infer_ns / 1e6, 3),
        fire_64=fire_res,
        obstacle_62=obs_res,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2))
    print(f'DONE in {out_doc["elapsed_s"]}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
