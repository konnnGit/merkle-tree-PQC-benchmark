#!/usr/bin/env python3
"""
Merkle tree benchmark + plots with *equivalent* hash comparisons.

Equivalent pairs (same output length):
  - 256-bit output: SHA-256 vs SHAKE256(32B)
  - 512-bit output: SHA-512 vs SHAKE256(64B)

Produces plots for:
  - build time
  - build time per leaf
  - (optional) proof generation + verification

Examples:
  python merkle_bench_equiv_plot.py --max-power 16 --iters 10
  python merkle_bench_equiv_plot.py --max-power 18 --iters 5 --bench-proof --csv out.csv
  python merkle_bench_equiv_plot.py --sizes 1024 2048 4096 8192 --iters 20 --save-prefix results
"""

from __future__ import annotations

import argparse
import hashlib
import os
import statistics
import time
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional

import pandas as pd
import matplotlib.pyplot as plt


# ---------- Hashers ----------

def make_hasher(hash_name: str, digest_bytes: int) -> Tuple[Callable[[bytes], bytes], int]:
    hn = hash_name.lower().strip()

    if hn == "sha256":
        if digest_bytes != 32:
            raise ValueError("sha256 digest-bytes must be 32")
        return (lambda d: hashlib.sha256(d).digest()), 32

    if hn == "sha512":
        if digest_bytes != 64:
            raise ValueError("sha512 digest-bytes must be 64")
        return (lambda d: hashlib.sha512(d).digest()), 64

    if hn == "shake256":
        if digest_bytes < 16:
            raise ValueError("shake256 digest-bytes should be >= 16")
        return (lambda d: hashlib.shake_256(d).digest(digest_bytes)), digest_bytes

    raise ValueError("Unsupported hash. Use: sha256, sha512, shake256")


def hash_leaf(h: Callable[[bytes], bytes], leaf: bytes) -> bytes:
    return h(b"\x00" + leaf)  # domain separation


def hash_node(h: Callable[[bytes], bytes], left: bytes, right: bytes) -> bytes:
    return h(b"\x01" + left + right)  # domain separation


# ---------- Merkle tree ----------

@dataclass
class MerkleTree:
    levels: List[List[bytes]]  # levels[0]=leaf hashes, levels[-1][0]=root

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def leaf_count(self) -> int:
        return len(self.levels[0])

    def proof(self, index: int) -> List[Tuple[bytes, str]]:
        if index < 0 or index >= self.leaf_count:
            raise IndexError("Leaf index out of range")

        path: List[Tuple[bytes, str]] = []
        idx = index
        for level in self.levels[:-1]:
            is_right = (idx % 2 == 1)
            sibling_idx = idx - 1 if is_right else idx + 1
            sibling_hash = level[sibling_idx]
            path.append((sibling_hash, "L" if is_right else "R"))
            idx //= 2
        return path

    @staticmethod
    def verify_proof(
        h: Callable[[bytes], bytes],
        leaf: bytes,
        proof: List[Tuple[bytes, str]],
        root: bytes
    ) -> bool:
        cur = hash_leaf(h, leaf)
        for sibling_hash, direction in proof:
            if direction == "L":
                cur = hash_node(h, sibling_hash, cur)
            elif direction == "R":
                cur = hash_node(h, cur, sibling_hash)
            else:
                raise ValueError("Invalid proof direction; expected 'L' or 'R'")
        return cur == root


def build_merkle_tree(h: Callable[[bytes], bytes], leaves: List[bytes]) -> MerkleTree:
    if not leaves:
        raise ValueError("Need at least 1 leaf")

    current = [hash_leaf(h, x) for x in leaves]
    levels: List[List[bytes]] = [current]

    while len(current) > 1:
        if len(current) % 2 == 1:
            current = current + [current[-1]]  # duplicate last if odd

        nxt: List[bytes] = []
        for i in range(0, len(current), 2):
            nxt.append(hash_node(h, current[i], current[i + 1]))
        current = nxt
        levels.append(current)

    return MerkleTree(levels=levels)


# ---------- Benchmark ----------

def generate_leaves(n: int, leaf_size: int, seed: Optional[int] = None) -> List[bytes]:
    if seed is None:
        return [os.urandom(leaf_size) for _ in range(n)]

    # Deterministic pseudo-random (reproducible)
    state = hashlib.sha256(f"seed:{seed}".encode("utf-8")).digest()
    out = []
    for i in range(n):
        state = hashlib.sha256(state + i.to_bytes(8, "big")).digest()
        leaf = b""
        block = state
        while len(leaf) < leaf_size:
            block = hashlib.sha256(block).digest()
            leaf += block
        out.append(leaf[:leaf_size])
    return out


def summarize(times: List[float]) -> Tuple[float, float, float]:
    mean = statistics.fmean(times)
    stdev = statistics.pstdev(times) if len(times) > 1 else 0.0
    median = statistics.median(times)
    return mean, stdev, median


def bench_config(
    label: str,
    h: Callable[[bytes], bytes],
    sizes: List[int],
    leaf_size: int,
    iters: int,
    bench_proof: bool,
    seed: Optional[int]
) -> List[dict]:
    rows: List[dict] = []

    for n in sizes:
        build_times: List[float] = []
        proof_gen_times: List[float] = []
        proof_verify_times: List[float] = []
        proof_len = None
        proof_ok = None

        for i in range(iters):
            seed_i = None if seed is None else (seed + i)
            leaves = generate_leaves(n, leaf_size, seed=seed_i)

            t0 = time.perf_counter()
            tree = build_merkle_tree(h, leaves)
            t1 = time.perf_counter()
            build_times.append(t1 - t0)

            if bench_proof:
                idx = n // 2

                t2 = time.perf_counter()
                proof = tree.proof(idx)
                t3 = time.perf_counter()
                proof_gen_times.append(t3 - t2)

                t4 = time.perf_counter()
                ok = MerkleTree.verify_proof(h, leaves[idx], proof, tree.root)
                t5 = time.perf_counter()
                proof_verify_times.append(t5 - t4)

                proof_len = len(proof)
                proof_ok = ok

        b_mean, b_sd, b_med = summarize(build_times)
        row = {
            "config": label,
            "n_leaves": n,
            "leaf_size": leaf_size,
            "iters": iters,
            "build_mean_ms": b_mean * 1e3,
            "build_median_ms": b_med * 1e3,
            "build_stdev_ms": b_sd * 1e3,
            "build_us_per_leaf": (b_mean * 1e6) / n,
        }

        if bench_proof:
            pg_mean, pg_sd, pg_med = summarize(proof_gen_times)
            pv_mean, pv_sd, pv_med = summarize(proof_verify_times)
            row.update({
                "proof_len": proof_len,
                "proof_ok": proof_ok,
                "proof_gen_mean_us": pg_mean * 1e6,
                "proof_verify_mean_us": pv_mean * 1e6,
            })

        rows.append(row)

    return rows


# ---------- Plotting ----------

def plot_lines(df: pd.DataFrame, ycol: str, title: str, ylabel: str, save_path: Optional[str]) -> None:
    plt.figure()
    for cfg in df["config"].unique():
        sub = df[df["config"] == cfg].sort_values("n_leaves")
        plt.plot(sub["n_leaves"], sub[ycol], marker="o", label=cfg)
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Number of leaves (log2)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)


# ---------- Main ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", type=int, default=[],
                    help="Leaf counts to benchmark (e.g., 1024 2048 4096).")
    ap.add_argument("--max-power", type=int, default=16,
                    help="If --sizes omitted: sizes = 2^10 .. 2^max_power (default 2^16).")
    ap.add_argument("--leaf-size", type=int, default=32, help="Leaf byte length.")
    ap.add_argument("--iters", type=int, default=10, help="Iterations per size.")
    ap.add_argument("--bench-proof", action="store_true",
                    help="Also benchmark proof generation + verification.")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic leaf generation seed.")
    ap.add_argument("--csv", type=str, default=None, help="Write results to CSV path.")
    ap.add_argument("--no-show", action="store_true", help="Do not display plots.")
    ap.add_argument("--save-prefix", type=str, default=None,
                    help="If set, saves plots as PNG: <prefix>_build.png, _perleaf.png, _proofgen.png, _proofverify.png")
    args = ap.parse_args()

    sizes = args.sizes if args.sizes else [2 ** p for p in range(10, args.max_power + 1)]

    # Equivalent pairs: same digest size per pair.
    configs = [
        ("256-bit: SHA-256", "sha256", 32),
        ("256-bit: SHAKE256(32B)", "shake256", 32),
        ("512-bit: SHA-512", "sha512", 64),
        ("512-bit: SHAKE256(64B)", "shake256", 64),
    ]

    all_rows: List[dict] = []
    for label, hn, db in configs:
        h, _ = make_hasher(hn, db)
        all_rows.extend(
            bench_config(
                label=label,
                h=h,
                sizes=sizes,
                leaf_size=args.leaf_size,
                iters=args.iters,
                bench_proof=args.bench_proof,
                seed=args.seed,
            )
        )

    df = pd.DataFrame(all_rows)

    # Optional CSV
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Wrote CSV: {args.csv}")

    # Plots
    prefix = args.save_prefix
    plot_lines(
        df, "build_mean_ms",
        "Merkle build time (equivalent hash outputs)",
        "Mean build time (ms, log scale)",
        f"{prefix}_build.png" if prefix else None,
    )
    plot_lines(
        df, "build_us_per_leaf",
        "Merkle build cost per leaf (equivalent hash outputs)",
        "Mean time per leaf (µs, log scale)",
        f"{prefix}_perleaf.png" if prefix else None,
    )

    if args.bench_proof:
        plot_lines(
            df, "proof_gen_mean_us",
            "Merkle proof generation time (equivalent hash outputs)",
            "Mean proof gen time (µs, log scale)",
            f"{prefix}_proofgen.png" if prefix else None,
        )
        plot_lines(
            df, "proof_verify_mean_us",
            "Merkle proof verification time (equivalent hash outputs)",
            "Mean proof verify time (µs, log scale)",
            f"{prefix}_proofverify.png" if prefix else None,
        )

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
