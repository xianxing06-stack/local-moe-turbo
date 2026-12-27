#!/usr/bin/env python3
"""
sim_rtx3050_cache.py — Cycle & Bandwidth Simulator for Inkling-2-Mini-Base on:
  NVIDIA RTX 3050 Laptop 6GB (sm_86, 168 GB/s GDDR6, ~5.15 GiB usable VRAM)
  Intel Core i5-13420H (4P+4E, AVX2 + AVX-VNNI, 16 GB DDR5-5200 ~50-65 GB/s)

Consumes real binary routing traces (68-byte TraceRecord per layer visit) emitted by
llama.cpp-inkling-turbo (INKLING_TRACE_PATH=...) on real Inkling-2-Mini-Base weights.
Evaluates:
  1) Plain LRU vs Loop-Core 3x Weighted LFU+LRU cache hit rates
  2) Cache-Aware Adaptive Top-K (CA-TopK) CPU-miss reduction & preserved routing mass
  3) Combined effect with Dynamic Loop Early-Exit (avg passes 3.0 -> 2.0 / 1.7 / 1.55)
  4) Quantization comparison (AD-IQ3_XXS, AD-IQ2_S, Base-R2D/Q2_0-down, UD-Q4_K_XL)
"""

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

RECORD_FMT = "<HH8i8f"
RECORD_SIZE = struct.calcsize(RECORD_FMT)  # 68 bytes
N_PHYS = 24
N_EXPERTS = 128
CORE_START = 6
CORE_END = 18


@dataclass
class QuantSpec:
    name: str
    file_gib: float
    gate_up_bytes: int  # bytes per expert (2 * 1152 * 2304)
    down_bytes: int     # bytes per expert (2304 * 1152)
    dense_vram_gib: float
    fits_16gb_ram: bool

    @property
    def expert_bytes(self) -> int:
        return self.gate_up_bytes + self.down_bytes


# Exact GGUF block byte sizes for Inkling-2-Mini-Base (C=2304, F=1152)
# gate_up has 2 * 1152 = 2304 rows of width 2304 (9 blocks of 256)
# down has 2304 rows of width 1152 (36 blocks of 32, or 18 blocks of 64)
QUANTS: Dict[str, QuantSpec] = {
    "UD-Q4_K_XL (ref, >16GB RAM!)": QuantSpec(
        name="UD-Q4_K_XL (NVFP4/Q8)",
        file_gib=16.42,
        gate_up_bytes=2304 * (2304 // 64) * 36,  # 2,985,984 B
        down_bytes=2304 * (1152 // 64) * 36,     # 1,492,992 B (or 2.8M for Q8 layers)
        dense_vram_gib=2.35,
        fits_16gb_ram=False,
    ),
    "AD-IQ3_XXS (11.79 GiB)": QuantSpec(
        name="AD-IQ3_XXS (IQ3_XXS + IQ4_NL)",
        file_gib=11.79,
        gate_up_bytes=2304 * (2304 // 256) * 98,   # 2,032,128 B
        down_bytes=2304 * (1152 // 32) * 18,       # 1,492,992 B
        dense_vram_gib=2.25,
        fits_16gb_ram=True,
    ),
    "AD-IQ2_S (10.84 GiB)": QuantSpec(
        name="AD-IQ2_S (IQ2_S + IQ4_NL)",
        file_gib=10.84,
        gate_up_bytes=2304 * (2304 // 256) * 82,   # 1,700,352 B
        down_bytes=2304 * (1152 // 32) * 18,       # 1,492,992 B
        dense_vram_gib=2.25,
        fits_16gb_ram=True,
    ),
    "Base-6GB-Turbo (IQ2_S + Q2_0/IQ4_NL)": QuantSpec(
        name="Base-6GB-Turbo (IQ2_S + Q2_0/IQ4_NL mix)",
        file_gib=9.55,
        gate_up_bytes=2304 * (2304 // 256) * 82,   # 1,700,352 B
        down_bytes=2304 * (1152 // 64) * 18,       # 746,496 B (Q2_0 avg ~0.95MB w/ core IQ4_NL)
        dense_vram_gib=2.05,                       # Q5_K output head saves ~200 MiB VRAM
        fits_16gb_ram=True,
    ),
}


def load_trace(path: Path, max_visits: int = 0, deinterleave: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n = len(raw) // RECORD_SIZE
    if max_visits > 0:
        n = min(n, max_visits)
    visit_il = np.empty(n, dtype=np.uint16)
    phys_il = np.empty(n, dtype=np.uint16)
    ids = np.empty((n, 8), dtype=np.int32)
    weights = np.empty((n, 8), dtype=np.float32)
    for i in range(n):
        rec = struct.unpack_from(RECORD_FMT, raw, i * RECORD_SIZE)
        visit_il[i] = rec[0]
        phys_il[i] = rec[1]
        ids[i] = rec[2:10]
        weights[i] = rec[10:18]

    if deinterleave and n >= 48:
        # Detect contiguous runs of identical visit_il (batch-major prefill/perplexity chunks)
        # and transpose each chunk (48 visits x B tokens) into true autoregressive token-major (B tokens x 48 visits).
        out_v, out_p, out_i, out_w = [], [], [], []
        pos = 0
        while pos < n:
            # Find run length of visit_il[pos]
            v0 = visit_il[pos]
            run = 1
            while pos + run < n and visit_il[pos + run] == v0:
                run += 1
            if run > 1 and pos + run * 48 <= n and np.all(visit_il[pos + run : pos + 2 * run] == visit_il[pos + run]):
                # Full 48-visit batch chunk of size `run` tokens -> transpose (48, run) -> (run, 48)
                chunk_n = run * 48
                v_mat = visit_il[pos : pos + chunk_n].reshape(48, run).T.reshape(-1)
                p_mat = phys_il[pos : pos + chunk_n].reshape(48, run).T.reshape(-1)
                i_mat = ids[pos : pos + chunk_n].reshape(48, run, 8).transpose(1, 0, 2).reshape(-1, 8)
                w_mat = weights[pos : pos + chunk_n].reshape(48, run, 8).transpose(1, 0, 2).reshape(-1, 8)
                out_v.append(v_mat)
                out_p.append(p_mat)
                out_i.append(i_mat)
                out_w.append(w_mat)
                pos += chunk_n
            else:
                out_v.append(visit_il[pos : pos + run])
                out_p.append(phys_il[pos : pos + run])
                out_i.append(ids[pos : pos + run])
                out_w.append(weights[pos : pos + run])
                pos += run
        visit_il = np.concatenate(out_v)
        phys_il = np.concatenate(out_p)
        ids = np.concatenate(out_i, axis=0)
        weights = np.concatenate(out_w, axis=0)

    return visit_il, phys_il, ids, weights


def simulate_policy(
    phys_il: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
    n_slots: int,
    loop_boost: float = 3.0,
    min_k: int = 8,
    mass_thresh: float = 1.0,
    miss_floor: float = 0.0,
    ca_enabled: bool = False,
    warmup_visits: int = 48 * 32,
) -> Dict[str, float]:
    """
    Simulates a Loop-Core-Weighted CRF-LRU VRAM expert cache + optional CA-TopK pruning.
    """
    n_visits = len(phys_il)
    total_keys = N_PHYS * N_EXPERTS
    slot_of = [-1] * total_keys
    key_of = [-1] * n_slots
    last_use = [0] * total_keys
    crf = [0.0] * total_keys
    filled = 0
    clock = 1

    measured_visits = 0
    orig_experts = 0
    kept_experts = 0
    vram_hits = 0
    cpu_misses_orig = 0
    cpu_misses_after = 0
    mass_kept_sum = 0.0

    # Per-visit hit/miss tracking for accurate overlap timing
    per_visit_hits = []
    per_visit_misses = []

    is_core = [(CORE_START <= p < CORE_END) for p in range(N_PHYS)]

    for v in range(n_visits):
        pil = int(phys_il[v])
        row_ids = ids[v]
        row_w = weights[v]
        valid = [j for j in range(8) if row_ids[j] >= 0]
        if not valid:
            continue

        # Check cache residency before executing visit
        hits = [slot_of[pil * N_EXPERTS + int(row_ids[j])] >= 0 for j in valid]
        n_hit = sum(hits)
        n_miss_raw = len(valid) - n_hit

        if ca_enabled and (min_k < len(valid) or miss_floor > 0.0 or mass_thresh < 1.0):
            # Sort indices descending by weight
            order = sorted(range(len(valid)), key=lambda idx: float(row_w[valid[idx]]), reverse=True)
            keep = [False] * len(valid)
            kept_cnt = 0
            kept_mass = 0.0
            # 1) Always keep VRAM hits (near-zero GPU latency)
            for idx in range(len(valid)):
                if hits[idx]:
                    keep[idx] = True
                    kept_cnt += 1
                    kept_mass += float(row_w[valid[idx]])
            # 2) Selectively keep high-weight VRAM misses
            for idx in order:
                if keep[idx]:
                    continue
                sh = float(row_w[valid[idx]])
                need_min = kept_cnt < min_k
                above_floor = (miss_floor <= 0.0) or (sh >= miss_floor)
                need_mass = (mass_thresh >= 1.0) or (kept_mass < mass_thresh)
                if need_min or (above_floor and need_mass):
                    keep[idx] = True
                    kept_cnt += 1
                    kept_mass += sh
        else:
            keep = [True] * len(valid)
            kept_cnt = len(valid)
            kept_mass = float(sum(row_w[valid[idx]] for idx in range(len(valid))))

        n_miss_exec = 0
        for idx, j in enumerate(valid):
            if not keep[idx]:
                continue
            eid = int(row_ids[j])
            key = pil * N_EXPERTS + eid
            dt = clock - last_use[key]
            crf[key] = crf[key] * (2.0 ** (-dt / 128.0)) + 1.0
            last_use[key] = clock
            if slot_of[key] < 0:
                n_miss_exec += 1
                # Insert into VRAM cache
                if filled < n_slots:
                    vic = filled
                    filled += 1
                else:
                    # Pick victim using loop-weighted CRF-LRU score
                    best_score = -1.0
                    vic = 0
                    for s in range(n_slots):
                        vk = key_of[s]
                        vpil = vk // N_EXPERTS
                        age = clock - last_use[vk] + 1
                        boost = loop_boost if is_core[vpil] else 1.0
                        sc = age / (max(0.25, crf[vk]) * boost)
                        if sc > best_score:
                            best_score = sc
                            vic = s
                    old_k = key_of[vic]
                    if old_k >= 0:
                        slot_of[old_k] = -1
                key_of[vic] = key
                slot_of[key] = vic
        clock += 1

        if v >= warmup_visits:
            measured_visits += 1
            orig_experts += len(valid)
            kept_experts += kept_cnt
            vram_hits += n_hit
            cpu_misses_orig += n_miss_raw
            cpu_misses_after += n_miss_exec
            mass_kept_sum += kept_mass
            per_visit_hits.append(n_hit)
            per_visit_misses.append(n_miss_exec)

    if measured_visits == 0:
        # Fallback if trace shorter than warmup
        return simulate_policy(
            phys_il, ids, weights, n_slots, loop_boost, min_k, mass_thresh, miss_floor, ca_enabled, warmup_visits=0
        )

    return {
        "measured_visits": measured_visits,
        "vram_hit_rate": vram_hits / max(1, orig_experts),
        "avg_k_kept": kept_experts / measured_visits,
        "avg_hits_per_visit": vram_hits / measured_visits,
        "avg_misses_before": cpu_misses_orig / measured_visits,
        "avg_misses_after": cpu_misses_after / measured_visits,
        "cpu_miss_reduction": 1.0 - (cpu_misses_after / max(1, cpu_misses_orig)),
        "avg_mass_preserved": mass_kept_sum / measured_visits,
        "per_visit_hits": per_visit_hits,
        "per_visit_misses": per_visit_misses,
    }


def estimate_rtx3050_tok_s(
    sim: Dict,
    q: QuantSpec,
    avg_passes: float = 3.0,
    gpu_eff_bw_gbs: float = 135.0,   # RTX 3050 Laptop 6GB effective MMA GDDR6 bandwidth
    cpu_eff_bw_gbs: float = 52.0,    # i5-13420H DDR5-5200 effective AVX-VNNI bandwidth (4P+4E)
    gpu_dense_ms_3pass: float = 6.2, # Dense attn + Q8_0 lm_head + FP8 KV + single CUDA graph on RTX 3050
    cpu_dispatch_us: float = 18.0,   # Lock-free pool wakeup + host/dev flag sync per miss visit
) -> Dict[str, float]:
    """
    Calibrated performance model for RTX 3050 Laptop 6GB + i5-13420H (16 GB DDR5-5200)
    running mantissa-ik2-turbo (single CUDA graph + overlapped GPU MMA & CPU AVX-VNNI lane).
    """
    exp_mb = q.expert_bytes / (1024.0 * 1024.0)
    gpu_ms_per_exp = (q.expert_bytes / (gpu_eff_bw_gbs * 1e9)) * 1e3
    cpu_ms_per_exp = (q.expert_bytes / (cpu_eff_bw_gbs * 1e9)) * 1e3

    # Average per-visit overlapped expert time across trace visits
    hits = sim["per_visit_hits"]
    misses = sim["per_visit_misses"]
    visit_ms = []
    for h, m in zip(hits, misses):
        t_gpu = h * gpu_ms_per_exp + (0.015 if h > 0 else 0.0)
        t_cpu = (m * cpu_ms_per_exp + cpu_dispatch_us * 1e-3) if m > 0 else 0.0
        # Overlapped execution: GPU runs cached hits while CPU runs misses!
        visit_ms.append(max(t_gpu, t_cpu))

    mean_visit_ms = float(np.mean(visit_ms))
    # 48 visits at 3 passes = 12 outer + 12 * avg_passes
    n_visits_eff = 12.0 + 12.0 * avg_passes
    dense_scale = (12.0 + 12.0 * avg_passes) / 48.0
    # Output head (463M Q8_0 = ~492 MB / 135 GB/s = 3.6 ms) doesn't scale with loop passes
    lm_head_ms = 3.2 if "Turbo" in q.name else 3.6
    non_head_dense_ms = (gpu_dense_ms_3pass - lm_head_ms) * dense_scale
    total_ms = lm_head_ms + non_head_dense_ms + n_visits_eff * mean_visit_ms

    # Penalty if model exceeds 16GB RAM (Windows pagefile thrashing!)
    if not q.fits_16gb_ram:
        total_ms *= 5.0

    return {
        "est_tok_s": 1000.0 / total_ms,
        "total_ms": total_ms,
        "lm_head_ms": lm_head_ms,
        "dense_ms": non_head_dense_ms,
        "moe_ms": n_visits_eff * mean_visit_ms,
        "expert_mb": exp_mb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True, help="Binary TraceRecord file from INKLING_TRACE_PATH")
    ap.add_argument("--usable-vram-gib", type=float, default=5.15, help="Usable VRAM on RTX 3050 6GB after Windows DWM")
    ap.add_argument("--kv-gib", type=float, default=0.35, help="FP8 KV cache + scratch VRAM (~16-24K ctx)")
    ap.add_argument("--deinterleave", action="store_true", help="Transpose batch-major prefill chunks to true autoregressive token-major order")
    ap.add_argument("--warmup-tokens", type=int, default=57, help="Warmup tokens before measuring steady-state decode hit rate")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    visit_il, phys_il, ids, weights = load_trace(args.trace, deinterleave=args.deinterleave)
    n_tokens = len(phys_il) // 48
    print(f"Loaded {len(phys_il)} MoE layer visits (~{n_tokens} tokens, deinterleave={args.deinterleave}) from {args.trace}")

    results = []
    for qlabel, q in QUANTS.items():
        cache_gib = max(0.5, args.usable_vram_gib - q.dense_vram_gib - args.kv_gib)
        n_slots = min(N_PHYS * N_EXPERTS, int((cache_gib * (1024**3)) // q.expert_bytes))
        pct_fit = 100.0 * n_slots / (N_PHYS * N_EXPERTS)
        print(f"\n=== {qlabel} | Cache VRAM: {cache_gib:.2f} GiB -> {n_slots} slots ({pct_fit:.1f}% of 3072 experts) ===")

        configs = [
            ("Plain LRU (no boost, Top-8)",             1.0, 8, 1.00, 0.00, False, 3.0),
            ("Loop-Weighted LRU (boost=3x, Top-8)",     3.0, 8, 1.00, 0.00, False, 3.0),
            ("CA-TopK balanced (min5, p=0.90, f=0.06)", 3.0, 5, 0.90, 0.06, True,  3.0),
            ("CA-TopK fast (min4, p=0.85, f=0.08)",     3.0, 4, 0.85, 0.08, True,  3.0),
            ("CA-TopK ultra (min3, p=0.80, f=0.10)",    3.0, 3, 0.80, 0.10, True,  3.0),
            ("CA-TopK + VarLoop (2.0 passes)",          3.0, 4, 0.85, 0.08, True,  2.0),
            ("CA-TopK + VarLoop Router (1.55 passes)",  3.0, 4, 0.85, 0.08, True,  1.55),
        ]
        for cname, boost, mk, mass, mf, ca, passes in configs:
            sim = simulate_policy(
                phys_il, ids, weights, n_slots=n_slots, loop_boost=boost,
                min_k=mk, mass_thresh=mass, miss_floor=mf, ca_enabled=ca,
                warmup_visits=min(len(phys_il) // 2, 48 * args.warmup_tokens),
            )
            perf = estimate_rtx3050_tok_s(sim, q, avg_passes=passes)
            row = {
                "quant": qlabel,
                "config": cname,
                "n_slots": n_slots,
                "vram_hit_rate": round(100.0 * sim["vram_hit_rate"], 2),
                "avg_k_kept": round(sim["avg_k_kept"], 3),
                "avg_misses_before": round(sim["avg_misses_before"], 3),
                "avg_misses_after": round(sim["avg_misses_after"], 3),
                "cpu_miss_reduction_pct": round(100.0 * sim["cpu_miss_reduction"], 2),
                "avg_mass_preserved_pct": round(100.0 * sim["avg_mass_preserved"], 2),
                "avg_passes": passes,
                "est_tok_s": round(perf["est_tok_s"], 1),
                "total_ms": round(perf["total_ms"], 2),
            }
            results.append(row)
            print(
                f"  {cname:42s} | hit={row['vram_hit_rate']:5.1f}% | k={row['avg_k_kept']:.2f} "
                f"| miss={row['avg_misses_before']:.2f}->{row['avg_misses_after']:.2f} (-{row['cpu_miss_reduction_pct']:4.1f}%) "
                f"| mass={row['avg_mass_preserved_pct']:5.1f}% | est={row['est_tok_s']:6.1f} tok/s"
            )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved simulation results to {args.out_json}")


if __name__ == "__main__":
    main()
