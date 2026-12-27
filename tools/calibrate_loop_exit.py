#!/usr/bin/env python3
"""
calibrate_loop_exit.py — Analyzes real Inkling-2-Mini-Base pass-1/2/3 hidden-state convergence
traces (from INKLING_LOOP_TRACE_PATH) and converts kozhash/inkling2-dynamic-loop-router PyTorch
checkpoints (`router_bundle.pt`) into the zero-dependency C++ binary format `IK2R` consumed by
`mantissa-ik2-turbo` (`IK2_LOOP_ROUTER=...`).
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np

LOOP_REC_FMT = "<fffffffI"
LOOP_REC_SIZE = struct.calcsize(LOOP_REC_FMT)  # 32 bytes


def analyze_loop_trace(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    n = len(raw) // LOOP_REC_SIZE
    if n == 0:
        raise ValueError(f"Empty loop trace: {path}")
    cos12 = np.empty(n, dtype=np.float32)
    rel12 = np.empty(n, dtype=np.float32)
    cos23 = np.empty(n, dtype=np.float32)
    rel23 = np.empty(n, dtype=np.float32)
    n1 = np.empty(n, dtype=np.float32)
    n2 = np.empty(n, dtype=np.float32)
    n3 = np.empty(n, dtype=np.float32)
    for i in range(n):
        c12, r12, c23, r23, a1, a2, a3, _ = struct.unpack_from(LOOP_REC_FMT, raw, i * LOOP_REC_SIZE)
        cos12[i], rel12[i], cos23[i], rel23[i] = c12, r12, c23, r23
        n1[i], n2[i], n3[i] = a1, a2, a3

    report = {
        "tokens": int(n),
        "cos_p1_p2": {
            "mean": round(float(np.mean(cos12)), 5),
            "p10": round(float(np.percentile(cos12, 10)), 5),
            "median": round(float(np.median(cos12)), 5),
            "p90": round(float(np.percentile(cos12, 90)), 5),
            "p95": round(float(np.percentile(cos12, 95)), 5),
            "p99": round(float(np.percentile(cos12, 99)), 5),
        },
        "rel_delta_p1_p2": {
            "mean": round(float(np.mean(rel12)), 5),
            "p10": round(float(np.percentile(rel12, 10)), 5),
            "median": round(float(np.median(rel12)), 5),
            "p90": round(float(np.percentile(rel12, 90)), 5),
        },
        "cos_p2_p3": {
            "mean": round(float(np.mean(cos23)), 5),
            "p10": round(float(np.percentile(cos23, 10)), 5),
            "median": round(float(np.median(cos23)), 5),
            "p90": round(float(np.percentile(cos23, 90)), 5),
        },
        "rel_delta_p2_p3": {
            "mean": round(float(np.mean(rel23)), 5),
            "median": round(float(np.median(rel23)), 5),
        },
        "norms": {
            "mean_p1": round(float(np.mean(n1)), 3),
            "mean_p2": round(float(np.mean(n2)), 3),
            "mean_p3": round(float(np.mean(n3)), 3),
        },
        "threshold_exit_rates_pct": {
            f"cos>={th:.2f}": round(100.0 * float(np.mean(cos12 >= th)), 2)
            for th in (0.98, 0.96, 0.95, 0.93, 0.90)
        },
        "verdict": (
            "PASS3_REQUIRED_FOR_FIXED_BASE"
            if float(np.mean(cos23)) < 0.75
            else "EARLY_EXIT_SAFE"
        ),
    }
    return report


def export_ik2r_binary(
    out_path: Path,
    hidden_size: int,
    mlp_dim: int,
    p1_thresh: float,
    p2_thresh: float,
    gate1_tensors: Dict[str, np.ndarray],
    gate2_tensors: Dict[str, np.ndarray],
) -> None:
    """Write IK2R v1 binary compatible with ik2::turbo::DynamicLoopRouter::load()."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = ["l0_w", "l0_b", "ln0_w", "ln0_b", "l1_w", "l1_b", "ln1_w", "ln1_b", "l2_w", "l2_b"]
    with out_path.open("wb") as f:
        f.write(b"IK2R")
        f.write(struct.pack("<IIIff", 1, hidden_size, mlp_dim, float(p1_thresh), float(p2_thresh)))
        for gate in (gate1_tensors, gate2_tensors):
            for k in order:
                arr = np.ascontiguousarray(gate[k], dtype=np.float32).reshape(-1)
                f.write(arr.tobytes())


def convert_kozhash_pt(pt_path: Path, out_path: Path) -> None:
    """Convert kozhash/inkling2-dynamic-loop-router router_bundle.pt -> ik2_loop_router.bin."""
    try:
        import torch  # type: ignore
    except ImportError:
        raise RuntimeError("PyTorch (`pip install torch`) is required to convert .pt router checkpoints.")

    bundle = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = bundle.get("state_dict", bundle.get("router_state_dict", bundle))
    hidden_size = int(bundle.get("hidden_size", 2304))
    mlp_dim = int(bundle.get("mlp_dim", 256))
    p1_th = float(bundle.get("p1_threshold", bundle.get("tau1", 0.5)))
    p2_th = float(bundle.get("p2_threshold", bundle.get("tau2", 0.5)))

    def extract(prefix: str) -> Dict[str, np.ndarray]:
        # ExitGateMLP.net indices: 0=Linear, 1=LayerNorm, 4=Linear, 5=LayerNorm, 8=Linear
        mapping = {
            "l0_w": f"{prefix}.net.0.weight",
            "l0_b": f"{prefix}.net.0.bias",
            "ln0_w": f"{prefix}.net.1.weight",
            "ln0_b": f"{prefix}.net.1.bias",
            "l1_w": f"{prefix}.net.4.weight",
            "l1_b": f"{prefix}.net.4.bias",
            "ln1_w": f"{prefix}.net.5.weight",
            "ln1_b": f"{prefix}.net.5.bias",
            "l2_w": f"{prefix}.net.8.weight",
            "l2_b": f"{prefix}.net.8.bias",
        }
        return {k: sd[v].detach().float().cpu().numpy() for k, v in mapping.items()}

    export_ik2r_binary(out_path, hidden_size, mlp_dim, p1_th, p2_th, extract("gate1"), extract("gate2"))
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, H={hidden_size}, mlp={mlp_dim})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-trace", type=Path, default=None, help="Path to INKLING_LOOP_TRACE_PATH binary")
    ap.add_argument("--out-json", type=Path, default=None, help="Save trace analysis JSON")
    ap.add_argument("--convert-pt", type=Path, default=None, help="Path to kozhash router_bundle.pt")
    ap.add_argument("--out-bin", type=Path, default=Path("models/ik2_loop_router.bin"))
    args = ap.parse_args()

    if args.analyze_trace:
        rep = analyze_loop_trace(args.analyze_trace)
        print(json.dumps(rep, indent=2))
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.convert_pt:
        convert_kozhash_pt(args.convert_pt, args.out_bin)

    if not args.analyze_trace and not args.convert_pt:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
