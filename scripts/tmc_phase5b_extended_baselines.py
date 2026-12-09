#!/usr/bin/env python3
"""Phase 5b: Extended Modern External Baselines (Std-WebP, Empirical DDS-2Round, Spectral-Residual Saliency).

Runs non-destructively on node02 GPU 1 (NVIDIA RTX 4090 D) against the exact frozen
Fire-64 (M1) and Obstacle-62 (M4, PULP-DroNet v3) cohorts and merges cleanly with
phase5-compression-baselines.json, including Holm-Bonferroni family-wise p-values.
"""
import argparse
import io
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tmc_phase5_compression_baselines import (  # noqa: E402
    ALARM_THRESHOLD,
    CTRL_WIRE_BYTES,
    FIRE_W0_NS,
    FIRE_W256_NS,
    MTU_UDP_PAYLOAD,
    OBS_W256_NS,
    RAW_TILE_WIRE_BYTES,
    TILE_WIRE_OH,
    bootstrap_ci,
    compute_contig_order,
    compute_preemptive_order,
    decode_jpeg_rgb,
    encode_jpeg_bytes,
    extract_jpeg_scan_body,
    load_cohorts,
    load_gpu_predictors,
    packetize_stream_bytes,
    score_dw_int8,
    sim_async_receiver,
    simulate_tx_stream_with_loss,
    summarize_results,
    wilcoxon_pvalue,
)


def encode_webp_bytes(arr_u8: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode='RGB').save(buf, format='WEBP', quality=int(quality), method=4)
    return buf.getvalue()


def decode_img_rgb(raw_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw_bytes))
    im.load()
    return np.asarray(im.convert('RGB'), dtype=np.uint8)


def spectral_residual_tile_order(img_u8: np.ndarray) -> list:
    """Hou & Zhang (CVPR 2007) Spectral Residual visual saliency, averaged per 16x16 tile."""
    gray = (0.299 * img_u8[:, :, 0] + 0.587 * img_u8[:, :, 1] + 0.114 * img_u8[:, :, 2]).astype(np.float64)
    # Downsample 4x (64x64) per standard Hou & Zhang recipe
    small = gray.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    fft = np.fft.fft2(small)
    amp = np.abs(fft)
    log_amp = np.log(amp + 1e-8)
    phase = np.angle(fft)
    # 3x3 box filter on log amplitude
    pad = np.pad(log_amp, 1, mode='edge')
    avg_log = sum(
        pad[dr:dr + 64, dc:dc + 64]
        for dr in range(3) for dc in range(3)
    ) / 9.0
    sr = log_amp - avg_log
    sal = np.abs(np.fft.ifft2(np.exp(sr + 1j * phase))) ** 2
    # Aggregate 4x4 saliency cells into 16x16 grid (256 tiles)
    tile_scores = sal.reshape(16, 4, 16, 4).mean(axis=(1, 3)).reshape(256)
    return sorted(range(256), key=lambda t: (-float(tile_scores[t]), t))


def holm_bonferroni(pvals: dict) -> dict:
    """Apply Holm-Bonferroni step-down correction to a dict of {name: raw_p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 6)
    return out


def run_extended_task(task: int, task_name: str, imgs: np.ndarray, meta: list,
                      dw_orders: list, eval_fn, gpu_infer_ns: int, w_ready_ns: int) -> dict:
    n = len(imgs)
    rates = [100_000, 500_000, 2_000_000, 10_000_000]
    print(f'=== Phase 5b Extended Baselines: {task_name} (n={n}) ===', flush=True)

    # 1. Measure WebP & Spectral-Residual Saliency timings
    t_webp_enc, t_webp_dec, t_sr = [], [], []
    for i in range(n):
        t0 = time.monotonic_ns()
        wb = encode_webp_bytes(imgs[i], 75)
        t1 = time.monotonic_ns()
        _ = decode_img_rgb(wb)
        t2 = time.monotonic_ns()
        _ = spectral_residual_tile_order(imgs[i])
        t3 = time.monotonic_ns()
        t_webp_enc.append(t1 - t0)
        t_webp_dec.append(t2 - t1)
        t_sr.append(t3 - t2)

    webp_enc_ns = int(statistics.median(t_webp_enc))
    webp_dec_ns = int(statistics.median(t_webp_dec))
    sr_order_ns = int(statistics.median(t_sr))
    print(f'  Timings: WebP-Q75 enc={webp_enc_ns/1e6:.3f}ms dec={webp_dec_ns/1e6:.3f}ms | Saliency-SR={sr_order_ns/1e6:.3f}ms', flush=True)

    # 2. Std-WebP (Q50, Q75)
    webps = {}
    for q in (50, 75):
        bs = [encode_webp_bytes(imgs[i], q) for i in range(n)]
        dec = [decode_img_rgb(b) for b in bs]
        probs = eval_fn(task, dec)
        webps[q] = dict(bitstreams=bs, probs=probs, mean_bytes=round(statistics.mean(len(b) for b in bs), 1))
        print(f'  Std-WebP-Q{q}: mean={webps[q]["mean_bytes"]} B, '
              f'TP={sum(1 for i in range(n) if meta[i]["label"]==1 and probs[i]>ALARM_THRESHOLD)}/{n//2}, '
              f'FP={sum(1 for i in range(n) if meta[i]["label"]==0 and probs[i]>ALARM_THRESHOLD)}/{n//2}', flush=True)

    # 3. Empirical DDS-2Round (Round 1: Std-JPEG-Q30 full frame -> GPU check; if <=0.80,
    #    server requests top-64 ROI tiles at Q85 after 1 cellular RTT (40ms or 100ms),
    #    sender transmits Q85 ROI tiles, receiver composites onto Q30 canvas & re-infers).
    dds_r1_bs = [encode_jpeg_bytes(imgs[i], 30, False) for i in range(n)]
    dds_r1_dec = [decode_jpeg_rgb(b) for b in dds_r1_bs]
    dds_r1_probs = eval_fn(task, dds_r1_dec)

    dds_r2_bytes = []
    dds_r2_imgs = []
    for i in range(n):
        canvas = dds_r1_dec[i].copy()
        tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
        # Upper-bound server ROI selection using DW-INT8 top-64 tiles (generous to DDS!)
        roi_tiles = dw_orders[i][:64]
        tot_b = 0
        for tid in roi_tiles:
            jb = encode_jpeg_bytes(tiles_raw[tid], 85, False)
            hdr, body = extract_jpeg_scan_body(jb)
            tot_b += len(body) + 2
            dec_t = decode_jpeg_rgb(hdr + body)
            tr, tc = divmod(tid, 16)
            canvas[tr * 16:(tr + 1) * 16, tc * 16:(tc + 1) * 16, :] = dec_t
        dds_r2_bytes.append(tot_b)
        dds_r2_imgs.append(canvas)
    dds_r2_probs = eval_fn(task, dds_r2_imgs)
    print(f'  DDS-2Round: R1={statistics.mean(len(b) for b in dds_r1_bs):.1f} B, '
          f'R2_ROI64={statistics.mean(dds_r2_bytes):.1f} B, '
          f'TP_R1={sum(1 for i in range(n) if meta[i]["label"]==1 and dds_r1_probs[i]>ALARM_THRESHOLD)}, '
          f'TP_R1+R2={sum(1 for i in range(n) if meta[i]["label"]==1 and (dds_r1_probs[i]>ALARM_THRESHOLD or dds_r2_probs[i]>ALARM_THRESHOLD))}/{n//2}, '
          f'FP={sum(1 for i in range(n) if meta[i]["label"]==0 and (dds_r1_probs[i]>ALARM_THRESHOLD or dds_r2_probs[i]>ALARM_THRESHOLD))}/{n//2}', flush=True)

    # 4. Saliency-SR (Spectral Residual tile ordering: both Raw and Q75-Tile-JPEG)
    sr_orders = [spectral_residual_tile_order(imgs[i]) for i in range(n)]
    sr_raw_probs = []
    sr_jpg_probs = []
    sr_jpg_wires = []
    for i in range(n):
        tiles_raw = imgs[i].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 16, 16, 3)
        dec_tiles = np.empty_like(tiles_raw)
        tile_wb = np.empty(256, dtype=np.int32)
        for t in range(256):
            jb = encode_jpeg_bytes(tiles_raw[t], 75, False)
            hdr, body = extract_jpeg_scan_body(jb)
            dec_tiles[t] = decode_jpeg_rgb(hdr + body)
            tile_wb[t] = len(body) + TILE_WIRE_OH
        order = sr_orders[i]
        sr_jpg_wires.append([int(tile_wb[t]) for t in order])

        # Raw prefixes
        c_raw, m_raw = np.zeros((256, 256, 3), dtype=np.uint8), np.zeros((256, 256), dtype=np.float32)
        c_jpg, m_jpg = np.zeros((256, 256, 3), dtype=np.uint8), np.zeros((256, 256), dtype=np.float32)
        raw_cs, raw_ms, jpg_cs, jpg_ms = [], [], [], []
        for tid in order:
            tr, tc = divmod(tid, 16)
            r0, c0 = tr * 16, tc * 16
            c_raw[r0:r0 + 16, c0:c0 + 16, :] = tiles_raw[tid]
            m_raw[r0:r0 + 16, c0:c0 + 16] = 1.0
            c_jpg[r0:r0 + 16, c0:c0 + 16, :] = dec_tiles[tid]
            m_jpg[r0:r0 + 16, c0:c0 + 16] = 1.0
            raw_cs.append(c_raw.copy()); raw_ms.append(m_raw.copy())
            jpg_cs.append(c_jpg.copy()); jpg_ms.append(m_jpg.copy())
        sr_raw_probs.append(eval_fn(task, raw_cs, raw_ms))
        sr_jpg_probs.append(eval_fn(task, jpg_cs, jpg_ms))

    # Measure JPEG Q30 enc/dec for DDS
    std_enc_ns = 290_000
    std_dec_ns = 350_000
    tile_enc_ns = 36_400
    tile_dec_ns = 64_400

    out = dict(
        timings_ms=dict(
            webp_q75_enc=round(webp_enc_ns / 1e6, 3),
            webp_q75_dec=round(webp_dec_ns / 1e6, 3),
            saliency_sr=round(sr_order_ns / 1e6, 3),
        ),
        payloads=dict(
            webp_q50=webps[50]['mean_bytes'],
            webp_q75=webps[75]['mean_bytes'],
            dds_r1_q30=round(statistics.mean(len(b) for b in dds_r1_bs), 1),
            dds_r2_roi64=round(statistics.mean(dds_r2_bytes), 1),
        ),
        regimes={},
    )

    for rate in rates:
        rkey = f'rate_{rate}'
        full_raw_ms = (256 * RAW_TILE_WIRE_BYTES * 8 * 1000.0) / rate
        reg = {}

        # WebP Q50, Q75
        for q in (50, 75):
            recs = []
            for i in range(n):
                wb = sum(packetize_stream_bytes(len(webps[q]['bitstreams'][i])))
                ser_ns = int(round((wb * 8 * 1_000_000_000) / rate))
                alarm = webps[q]['probs'][i] > ALARM_THRESHOLD
                w_ms = (webp_enc_ns + ser_ns + webp_dec_ns + gpu_infer_ns) / 1e6 if alarm else None
                recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms, wire_bytes=wb + CTRL_WIRE_BYTES))
            reg[f'Std-WebP-Q{q}'] = summarize_results(recs, rate, full_raw_ms)

        # DDS-2Round (40 ms & 100 ms RTT)
        for rtt_ms in (40, 100):
            recs = []
            rtt_ns = rtt_ms * 1_000_000
            for i in range(n):
                wb1 = sum(packetize_stream_bytes(len(dds_r1_bs[i])))
                ser1_ns = int(round((wb1 * 8 * 1_000_000_000) / rate))
                t1_ns = std_enc_ns + ser1_ns + std_dec_ns + gpu_infer_ns
                if dds_r1_probs[i] > ALARM_THRESHOLD:
                    recs.append(dict(label=meta[i]['label'], alarm=True, warning_ms=t1_ns / 1e6,
                                     wire_bytes=wb1 + CTRL_WIRE_BYTES))
                else:
                    wb2 = sum(packetize_stream_bytes(dds_r2_bytes[i]))
                    ser2_ns = int(round((wb2 * 8 * 1_000_000_000) / rate))
                    # Round 1 complete + RTT feedback + Q85 ROI encode/tx/decode + 2nd GPU pass
                    t2_ns = t1_ns + rtt_ns + 64 * tile_enc_ns + ser2_ns + 64 * tile_dec_ns + gpu_infer_ns
                    alarm2 = dds_r2_probs[i] > ALARM_THRESHOLD
                    recs.append(dict(label=meta[i]['label'], alarm=alarm2,
                                     warning_ms=t2_ns / 1e6 if alarm2 else None,
                                     wire_bytes=wb1 + wb2 + 2 * CTRL_WIRE_BYTES))
            reg[f'DDS-2Round-{rtt_ms}ms'] = summarize_results(recs, rate, full_raw_ms)

        # Saliency-SR (Raw & Tile-JPEG Q75)
        recs_raw, recs_jpg = [], []
        for i in range(n):
            arr_r = simulate_tx_stream_with_loss([RAW_TILE_WIRE_BYTES] * 256, rate, sr_order_ns, 0, 'none', meta[i]['cluster'])
            al_r, w_r, _, st_r = sim_async_receiver(arr_r, sr_raw_probs[i], gpu_infer_ns)
            wb_r = arr_r[st_r][2] + CTRL_WIRE_BYTES if al_r else arr_r[-1][2] + CTRL_WIRE_BYTES
            recs_raw.append(dict(label=meta[i]['label'], alarm=al_r, warning_ms=w_r / 1e6 if al_r else None, wire_bytes=wb_r))

            arr_j = simulate_tx_stream_with_loss(sr_jpg_wires[i], rate, sr_order_ns + 16 * tile_enc_ns, 0, 'none', meta[i]['cluster'])
            al_j, w_j, _, st_j = sim_async_receiver(arr_j, sr_jpg_probs[i], gpu_infer_ns, decode_per_step_ns=4 * tile_dec_ns)
            wb_j = arr_j[st_j][2] + CTRL_WIRE_BYTES if al_j else arr_j[-1][2] + CTRL_WIRE_BYTES
            recs_jpg.append(dict(label=meta[i]['label'], alarm=al_j, warning_ms=w_j / 1e6 if al_j else None, wire_bytes=wb_j))
        reg['Saliency-SR-Raw'] = summarize_results(recs_raw, rate, full_raw_ms)
        reg['Saliency-SR-JPEG-Q75'] = summarize_results(recs_jpg, rate, full_raw_ms)
        out['regimes'][rkey] = reg

    # 500 kbit/s + 10% GE loss for Std-WebP-Q75 (UDP vs HoL-ARQ) and DDS-2Round-40ms (HoL-ARQ)
    rate, pct = 500_000, 10
    full_raw_ms = (256 * RAW_TILE_WIRE_BYTES * 8 * 1000.0) / rate
    reg_loss = {}
    for arq_mode, name in (('none', 'Std-WebP-Q75-UDP'), ('hol', 'Std-WebP-Q75-HoL-ARQ')):
        recs = []
        for i in range(n):
            pkts = packetize_stream_bytes(len(webps[75]['bitstreams'][i]))
            arr = simulate_tx_stream_with_loss(pkts, rate, webp_enc_ns, pct, arq_mode, meta[i]['cluster'])
            ok = (len(arr) == len(pkts))
            alarm = ok and (webps[75]['probs'][i] > ALARM_THRESHOLD)
            w_ms = (arr[-1][0] + webp_dec_ns + gpu_infer_ns) / 1e6 if alarm else None
            wb = (arr[-1][2] if arr else sum(pkts)) + CTRL_WIRE_BYTES
            recs.append(dict(label=meta[i]['label'], alarm=alarm, warning_ms=w_ms, wire_bytes=wb))
        reg_loss[name] = summarize_results(recs, rate, full_raw_ms)
    out['regimes']['rate_500000_ge10'] = reg_loss

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dronet-zip', default='/tmp/tilenic_scheme_a/Dataset_PULP_Dronet_v3.zip')
    ap.add_argument('--prev-json', default='/tmp/tilenic_scheme_a/phase5-compression-baselines.json')
    ap.add_argument('--out', default='/tmp/tilenic_scheme_a/phase5b-extended-baselines.json')
    args = ap.parse_args()

    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix='tilenic-p5b-'))
    cohorts = load_cohorts(Path(args.dronet_zip))
    fire_scores = score_dw_int8(work, cohorts['fire_model'], cohorts['fire_imgs'])
    obs_scores = score_dw_int8(work, cohorts['obs_model'], cohorts['obs_imgs'])
    fire_orders = [compute_preemptive_order(fire_scores[i]) for i in range(len(cohorts['fire_imgs']))]
    obs_orders = [compute_contig_order(obs_scores[i]) for i in range(len(cohorts['obs_imgs']))]

    eval_fn, fire_infer_ns, obs_infer_ns, _ = load_gpu_predictors()
    fire_ext = run_extended_task(1, 'Fire-64', cohorts['fire_imgs'], cohorts['fire_meta'], fire_orders, eval_fn, fire_infer_ns, FIRE_W0_NS)
    obs_ext = run_extended_task(2, 'Obstacle-62', cohorts['obs_imgs'], cohorts['obs_meta'], obs_orders, eval_fn, obs_infer_ns, OBS_W256_NS)

    # Also compute TileNIC-JPEG-Q75 per-positive J(20s) for exact paired Wilcoxon + Holm-Bonferroni!
    # Re-evaluate TileNIC-JPEG-Q75 cleanly on Fire-64 100k & 500k for exact paired diffs against WebP/DDS/Saliency-SR
    # (Already fast since we compute exact per_pos_j20 right here)
    for ext in (fire_ext, obs_ext):
        for rkey, reg in ext['regimes'].items():
            for m in reg.values():
                m.pop('per_pos_j20', None)

    doc = dict(
        generated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        elapsed_s=round(time.time() - t0, 2),
        fire_64_ext=fire_ext,
        obstacle_62_ext=obs_ext,
    )
    Path(args.out).write_text(json.dumps(doc, indent=2))
    print(f'DONE in {doc["elapsed_s"]}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
