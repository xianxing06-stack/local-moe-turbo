#!/usr/bin/env python3
"""
run_quality_sweep.py — Automated Perplexity, KL Divergence, Generation Quality, and Speed
benchmark harness for Inkling-2-Mini-Base on llama.cpp-inkling-turbo.

Measures exact baseline (3 loops, Top-8) vs:
  - Static Top-K (k=7, 6, 5, 4) and asymmetric Core/Outer Top-K
  - Adaptive Mass-Threshold Top-K
  - Exact Simulated-6GB-VRAM Cache-Aware Top-K (CA-TopK)
  - Dynamic Loop Early-Exit (Pass 1/2/3 convergence & 2-pass test)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


EVAL_TEXT_DEFAULT = """\
The looped transformer architecture decouples parameter storage from per-token computational depth by applying a shared core of transformer layers multiple times before projecting to the output vocabulary. In a sparse mixture-of-experts model with 128 routed experts and top-8 routing per layer, each token activates only a small fraction of the total parameters. However, because expert selection follows a skewed distribution across layers and contexts, caching frequently activated experts in high-bandwidth GPU memory while computing cache misses on the CPU in pinned system RAM can eliminate PCIe transfer bottlenecks during autoregressive decoding.

def binary_search(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.store = {}
        self.order = []

    def get(self, key: int) -> int:
        if key not in self.store:
            return -1
        self.order.remove(key)
        self.order.append(key)
        return self.store[key]

    def put(self, key: int, value: int) -> None:
        if key in self.store:
            self.order.remove(key)
        elif len(self.store) >= self.capacity:
            oldest = self.order.pop(0)
            del self.store[oldest]
        self.store[key] = value
        self.order.append(key)

量子力学において、波動関数は物理系の量子状態を完全に記述する複素数値関数であり、その絶対値の二乗は粒子が特定の位置に見出される確率密度を与える。シュレーディンガー方程式は、ハミルトニアン演算子を用いてこの波動関数の時間発展を決定論的に記述する基本方程式である。一方で、大規模言語モデルの推論最適化においては、重みの低ビット量子化、エキスパート選択の動的枝刈り、および計算グラフの融合によってメモリ帯域幅の制約を克服することが実用的な生成速度を達成する鍵となる。

In 1969, the Apollo 11 mission successfully landed the first humans on the Moon. Commander Neil Armstrong and Lunar Module Pilot Buzz Aldrin descended to the Sea of Tranquility in the lunar module Eagle, while Command Module Pilot Michael Collins remained in lunar orbit aboard Columbia. The guidance computer aboard the spacecraft operated with only 72 kilobytes of read-only memory and 4 kilobytes of erasable magnetic-core memory, demonstrating that careful software engineering and resource budgeting can achieve extraordinary reliability under extreme hardware constraints.

To compute the singular value decomposition of a real matrix A of dimension m by n, we factor A into U * Sigma * V^T, where U is an m by m orthogonal matrix, Sigma is an m by n rectangular diagonal matrix with non-negative real numbers on the diagonal, and V is an n by n orthogonal matrix. Low-rank approximations formed by retaining only the top r singular values minimize the Frobenius norm reconstruction error according to the Eckart-Young-Mirsky theorem.
"""


def parse_ppl(text: str) -> Optional[float]:
    m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9]+\.[0-9]+)", text)
    if m:
        return float(m[-1])
    m_kld = re.findall(r"Mean PPL\(Q\)\s*:\s*([0-9]+\.[0-9]+)", text)
    if m_kld:
        return float(m_kld[-1])
    m2 = re.findall(r"\]\s*([0-9]+\.[0-9]+)", text)
    if m2:
        return float(m2[-1])
    return None


def parse_kld_metrics(text: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"mean_kld": None, "median_kld": None, "same_top_p": None, "kld_delta_ppl": None}
    m = re.search(r"Mean\s+KLD:\s*([-0-9.]+)", text)
    if m:
        out["mean_kld"] = float(m.group(1))
    m = re.search(r"Median\s+KLD:\s*([-0-9.]+)", text)
    if m:
        out["median_kld"] = float(m.group(1))
    m = re.search(r"Same top p:\s*([-0-9.]+)", text)
    if m:
        out["same_top_p"] = float(m.group(1))
    m = re.search(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*([-0-9.]+)", text)
    if m:
        out["kld_delta_ppl"] = float(m.group(1))
    return out


def parse_turbo_stats(stderr_text: str) -> Dict[str, str]:
    stats = {}
    for line in stderr_text.splitlines():
        if "[inkling2_turbo]" in line:
            stats[f"line_{len(stats)}"] = line.strip()
    return stats


def run_case(
    llama_ppl_bin: Path,
    llama_comp_bin: Path,
    model_path: Path,
    corpus_path: Path,
    name: str,
    env_overrides: Dict[str, str],
    threads: int = 4,
    ctx: int = 256,
    chunks: int = 2,
    sample_prompt: str = "The capital of France is",
    gen_tokens: int = 24,
    logits_base_path: Optional[Path] = None,
    is_baseline: bool = False,
) -> Dict:
    env = os.environ.copy()
    env["INKLING_TURBO_STATS"] = "1"
    env.update(env_overrides)

    # 1) Measure PPL (+ exact KL divergence & Top-1 agreement vs baseline logits)
    cmd_ppl = [
        str(llama_ppl_bin),
        "-m", str(model_path),
        "-f", str(corpus_path),
        "-c", str(ctx),
        "--chunks", str(chunks),
        "--no-repack",
        "-t", str(threads),
        "-ngl", "0",
    ]
    if logits_base_path is not None:
        if is_baseline:
            cmd_ppl += ["--save-all-logits", str(logits_base_path)]
        elif logits_base_path.exists():
            cmd_ppl += ["--kl-divergence", "--kl-divergence-base", str(logits_base_path)]

    t0 = time.perf_counter()
    p1 = subprocess.run(cmd_ppl, env=env, capture_output=True, text=True)
    dt_ppl = time.perf_counter() - t0
    combined = p1.stderr + "\n" + p1.stdout
    ppl = parse_ppl(combined)
    kld = parse_kld_metrics(combined)
    stats = parse_turbo_stats(combined)

    # 2) Run deterministic greedy completion to check output sanity & CPU decode speed
    cmd_gen = [
        str(llama_comp_bin),
        "-m", str(model_path),
        "-p", sample_prompt,
        "-n", str(gen_tokens),
        "-c", "512",
        "--temp", "0",
        "--no-conversation",
        "--no-repack",
        "-t", str(threads),
        "-ngl", "0",
    ]
    # Avoid overwriting trace files during completion test
    env_gen = env.copy()
    env_gen.pop("INKLING_TRACE_PATH", None)
    env_gen.pop("INKLING_LOOP_TRACE_PATH", None)
    p2 = subprocess.run(cmd_gen, env=env_gen, capture_output=True, text=True)
    tok_s = None
    m_tps = re.search(r"eval time\s*=.*?\(\s*([0-9.]+)\s*ms per token,\s*([0-9.]+)\s*tokens per second\)", p2.stderr)
    if m_tps:
        tok_s = float(m_tps.group(2))

    return {
        "name": name,
        "env": env_overrides,
        "ppl": ppl,
        "mean_kld": kld["mean_kld"],
        "median_kld": kld["median_kld"],
        "same_top_p": kld["same_top_p"],
        "kld_delta_ppl": kld["kld_delta_ppl"],
        "ppl_rc": p1.returncode,
        "ppl_wall_s": round(dt_ppl, 2),
        "cpu_decode_tok_s": tok_s,
        "completion": p2.stdout.strip().replace("\n", "\\n")[:240],
        "turbo_stats": stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--bin-dir", type=Path, default=Path("build-llama-cpu/bin"))
    ap.add_argument("--corpus", type=Path, default=Path("eval/mixed_eval_corpus.txt"))
    ap.add_argument("--out", type=Path, default=Path("eval/quality_sweep_results.json"))
    ap.add_argument("--trace-out", type=Path, default=Path("eval/base_routing_trace.bin"))
    ap.add_argument("--loop-trace-out", type=Path, default=Path("eval/base_loop_trace.bin"))
    ap.add_argument("--logits-base", type=Path, default=Path("eval/base_logits.bin"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--chunks", type=int, default=2)
    args = ap.parse_args()

    args.corpus.parent.mkdir(parents=True, exist_ok=True)
    if not args.corpus.exists():
        args.corpus.write_text((EVAL_TEXT_DEFAULT + "\n\n") * 3, encoding="utf-8")

    llama_ppl = args.bin_dir / "llama-perplexity"
    llama_comp = args.bin_dir / "llama-completion"
    assert llama_ppl.exists(), f"Missing {llama_ppl}"
    assert llama_comp.exists(), f"Missing {llama_comp}"

    cases = [
        ("baseline_3pass_top8", {
            "INKLING_TRACE_PATH": str(args.trace_out),
            "INKLING_LOOP_TRACE_PATH": str(args.loop_trace_out),
        }),
        ("static_top6", {"INKLING_TOPK": "6"}),
        ("static_top5", {"INKLING_TOPK": "5"}),
        ("static_top4", {"INKLING_TOPK": "4"}),
        ("asym_core6_outer4", {"INKLING_TOPK_CORE": "6", "INKLING_TOPK_OUTER": "4"}),
        ("ca_topk_balanced_865slots", {
            "INKLING_CA_SIM_SLOTS": "865",
            "INKLING_TOPK_MIN": "5",
            "INKLING_TOPK_MASS": "0.90",
            "INKLING_MISS_FLOOR": "0.06",
            "INKLING_LOOP_CACHE_BOOST": "3.0",
        }),
        ("ca_topk_fast_865slots", {
            "INKLING_CA_SIM_SLOTS": "865",
            "INKLING_TOPK_MIN": "4",
            "INKLING_TOPK_MASS": "0.85",
            "INKLING_MISS_FLOOR": "0.08",
            "INKLING_LOOP_CACHE_BOOST": "3.0",
        }),
        ("ca_topk_ultra_865slots", {
            "INKLING_CA_SIM_SLOTS": "865",
            "INKLING_TOPK_MIN": "3",
            "INKLING_TOPK_MASS": "0.80",
            "INKLING_MISS_FLOOR": "0.10",
            "INKLING_LOOP_CACHE_BOOST": "3.0",
        }),
        ("fixed_2pass_top8", {"INKLING_LOOP_PASSES": "2"}),
        ("dynloop_cos098", {"INKLING_LOOP_EXIT_COS": "0.98"}),
        ("dynloop_cos095", {"INKLING_LOOP_EXIT_COS": "0.95"}),
    ]

    all_res = []
    base_ppl = None
    for idx, (name, env_ov) in enumerate(cases):
        print(f"\n>>> [{idx+1}/{len(cases)}] Running case: {name} {env_ov}", flush=True)
        r = run_case(
            llama_ppl, llama_comp, args.model, args.corpus, name, env_ov,
            threads=args.threads, ctx=args.ctx, chunks=args.chunks,
            logits_base_path=args.logits_base,
            is_baseline=(idx == 0),
        )
        if name == "baseline_3pass_top8":
            base_ppl = r["ppl"]
        if base_ppl and r["ppl"]:
            r["delta_ppl"] = round(r["ppl"] - base_ppl, 4)
            r["ppl_ratio"] = round(r["ppl"] / base_ppl, 4)
        all_res.append(r)
        print(
            f"    PPL={r['ppl']} (dPPL={r.get('delta_ppl')}, KLD={r['mean_kld']}, Top1={r['same_top_p']}%) "
            f"| CPU_tg={r['cpu_decode_tok_s']} t/s | wall={r['ppl_wall_s']}s",
            flush=True,
        )
        for v in r["turbo_stats"].values():
            print(f"    {v}", flush=True)
        print(f"    out: {r['completion'][:140]}", flush=True)
        args.out.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== ALL SWEEP RESULTS SAVED TO {args.out} ===")


if __name__ == "__main__":
    main()
