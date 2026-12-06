#!/usr/bin/env python3
"""
Build a mean-weight directed graph from many NetworkX pickles (same topology),
then run shortest_path_with_k_nodes_neg as in pickscore-t2i-qwen-cache.py (lines 442-447).

Graph construction matches pickscore-t2i-qwen-cache.py (358-431).
Timestep values t_list[p] match the script: np.linspace(1/max_node, 1, max_node).
Use --square-mode to transform mean weights w to sign(w)*w**2 before shortest path.
Use --topk N to output the N shortest paths (Yen's algorithm; default 1).

Security: only load PKLs from a directory you trust; pickle can execute code on load.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import os
import pickle
import random
from collections import defaultdict

import networkx as nx
import numpy as np


def shortest_path_with_k_nodes_neg(graph, s, t, k):
    """
    Compute the shortest path from s to t that passes through exactly k vertices.
    Supports negative edge weights, but not negative cycles.
    (Copied from CoTj/utils.py for a self-contained script.)
    """
    nodes = list(graph.nodes)
    n_nodes = len(nodes)
    if k < 1 or k > n_nodes:
        raise ValueError(f"k must be in [1, num_nodes]; got k={k}, num_nodes={n_nodes}")
    if s not in graph or t not in graph:
        return None, None

    dp = [[float("inf")] * (k + 1) for _ in range(n_nodes)]
    node_to_idx = {v: i for i, v in enumerate(nodes)}

    start_idx = node_to_idx[s]
    dp[start_idx][1] = 0

    prev = [[None] * (k + 1) for _ in range(n_nodes)]

    for step in range(2, k + 1):
        for v in nodes:
            v_idx = node_to_idx[v]
            for u in graph.predecessors(v):
                u_idx = node_to_idx[u]
                weight = graph[u][v]["weight"]

                if dp[u_idx][step - 1] != float("inf") and dp[u_idx][step - 1] + weight < dp[v_idx][step]:
                    dp[v_idx][step] = dp[u_idx][step - 1] + weight
                    prev[v_idx][step] = u

    target_idx = node_to_idx[t]
    if dp[target_idx][k] == float("inf"):
        return None, None

    path = []
    curr = t
    step = k
    while curr is not None and step > 0:
        path.append(curr)
        curr_idx = node_to_idx[curr]
        curr = prev[curr_idx][step]
        step -= 1
    path.reverse()

    return dp[target_idx][k], path


def _path_cost(graph, path) -> float:
    return float(sum(graph[path[i]][path[i + 1]]["weight"] for i in range(len(path) - 1)))


def topk_shortest_paths_with_k_nodes_neg(graph, s, t, k, topk: int = 1):
    """
    Return up to `topk` loopless shortest paths from s to t with exactly k vertices
    (Yen's algorithm on top of shortest_path_with_k_nodes_neg).

    Each item is (cost, path), ordered by increasing cost.
    """
    if topk < 1:
        raise ValueError(f"topk must be >= 1; got {topk}")

    cost, path = shortest_path_with_k_nodes_neg(graph, s, t, k)
    if path is None:
        return []

    A: list[tuple[float, list]] = [(float(cost), list(path))]
    if topk == 1:
        return A

    B: list[tuple[float, int, list]] = []
    seq = 0
    in_B: set[tuple] = set()

    for _ in range(1, topk):
        prev_path = A[-1][1]
        for i in range(len(prev_path) - 1):
            spur_node = prev_path[i]
            root_path = prev_path[: i + 1]

            g = graph.copy()
            for _, p in A:
                if len(p) > i and p[: i + 1] == root_path:
                    if g.has_edge(p[i], p[i + 1]):
                        g.remove_edge(p[i], p[i + 1])

            for node in root_path[:-1]:
                if g.has_node(node):
                    g.remove_node(node)

            remaining = k - i
            try:
                _, spur_path = shortest_path_with_k_nodes_neg(g, spur_node, t, remaining)
            except ValueError:
                continue
            if spur_path is None:
                continue

            total_path = list(root_path[:-1]) + list(spur_path)
            if len(total_path) != k:
                continue
            key = tuple(total_path)
            if key in in_B or any(total_path == p for _, p in A):
                continue
            try:
                total_cost = _path_cost(graph, total_path)
            except KeyError:
                continue
            seq += 1
            heapq.heappush(B, (total_cost, seq, total_path))
            in_B.add(key)

        if not B:
            break

        total_cost, _, total_path = heapq.heappop(B)
        in_B.discard(tuple(total_path))
        A.append((total_cost, total_path))

    return A


def mean_graph_from_pkls(
    pkl_paths: list[str], *, square_mode: bool = False
) -> tuple[nx.DiGraph, int]:
    """Return (mean-weight DiGraph, max_node) where begin=max_node, end=max_node+1.

    If square_mode is True, each mean edge weight w is replaced by sign(w) * w**2
    (negative weights stay negative).
    """
    if not pkl_paths:
        raise ValueError("no pkl files")

    with open(pkl_paths[0], "rb") as f:
        g0: nx.DiGraph = pickle.load(f)
    edges0 = set(g0.edges())
    n_files = len(pkl_paths)

    edge_sum: dict[tuple[int, int], float] = defaultdict(float)

    for fp in pkl_paths:
        with open(fp, "rb") as f:
            g: nx.DiGraph = pickle.load(f)
        if set(g.edges()) != edges0:
            raise ValueError(f"edge set differs from first graph: {fp}")
        for u, v, d in g.edges(data=True):
            if "weight" not in d:
                raise ValueError(f"missing 'weight' on edge ({u}, {v}) in {fp}")
            edge_sum[(u, v)] += d["weight"]

    mean_g = nx.DiGraph()
    mean_g.add_nodes_from(range(g0.number_of_nodes()))
    for e, wsum in edge_sum.items():
        u, v = e
        w = wsum / n_files
        if square_mode:
            w = float(np.sign(w)) * (w * w)
        mean_g.add_edge(u, v, weight=w)

    max_node = g0.number_of_nodes() - 2
    return mean_g, max_node


def graph_from_single_pkl(pkl_path: str, *, square_mode: bool = False) -> tuple[nx.DiGraph, int]:
    """Return (graph, max_node) from one NetworkX pickle.

    If square_mode is True, each edge weight w is replaced by sign(w) * w**2
    (negative weights stay negative).
    """
    with open(pkl_path, "rb") as f:
        g: nx.DiGraph = pickle.load(f)

    if square_mode:
        out = nx.DiGraph()
        out.add_nodes_from(g.nodes())
        for u, v, d in g.edges(data=True):
            if "weight" not in d:
                raise ValueError(f"missing 'weight' on edge ({u}, {v}) in {pkl_path}")
            w = float(d["weight"])
            w2 = float(np.sign(w)) * (w * w)
            out.add_edge(u, v, weight=w2)
        g = out

    max_node = g.number_of_nodes() - 2
    return g, max_node


def main() -> None:
    parser = argparse.ArgumentParser(description="Mean graph + k-node shortest path over PKL caches.")
    parser.add_argument(
        "--pkl-dir",
        type=str,
        required=True,
        help="Directory containing *.pkl NetworkX DiGraphs",
    )
    parser.add_argument(
        "--k-internal-plus-2",
        type=int,
        default=12,
        help="Total path length in vertices (begin + internals + end). Default 10+2=12 as in script.",
    )
    parser.add_argument(
        "--square-mode",
        action="store_true",
        help="After averaging, set each edge weight to sign(w)*w**2 (negative stays negative).",
    )
    parser.add_argument(
        "--one-shot",
        action="store_true",
        help="Randomly select exactly one PKL from --pkl-dir and run on that graph (no mean graph).",
    )
    parser.add_argument(
        "--number-of-sample-for-graph",
        type=int,
        default=0,
        metavar="N",
        help="Randomly sample N PKLs from --pkl-dir for the mean graph. Default 0 = use all PKLs. Ignored with --one-shot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for --one-shot / --number-of-sample-for-graph selection.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=1,
        metavar="K",
        help="Number of shortest paths to output (Yen's algorithm). Default 1.",
    )
    args = parser.parse_args()
    if args.topk < 1:
        raise SystemExit(f"--topk must be >= 1; got {args.topk}")

    pkl_dir = args.pkl_dir
    paths = sorted(glob.glob(os.path.join(pkl_dir, "*.pkl")))
    if not paths:
        raise SystemExit(f"no .pkl files in {pkl_dir!r}")

    total_pkls = len(paths)
    selected_pkl = None
    if args.one_shot:
        if args.seed is not None:
            random.seed(args.seed)
        selected_pkl = random.choice(paths)
        mean_g, max_node = graph_from_single_pkl(selected_pkl, square_mode=args.square_mode)
        paths = [selected_pkl]
    else:
        n_sample = args.number_of_sample_for_graph
        if n_sample and n_sample > 0:
            if n_sample > len(paths):
                raise SystemExit(
                    f"--number-of-sample-for-graph ({n_sample}) exceeds available PKLs ({len(paths)}) in {pkl_dir!r}"
                )
            if args.seed is not None:
                random.seed(args.seed)
            paths = sorted(random.sample(paths, n_sample))
        mean_g, max_node = mean_graph_from_pkls(paths, square_mode=args.square_mode)
    begin = max_node
    end = max_node + 1
    k = args.k_internal_plus_2
    topk = args.topk

    results = topk_shortest_paths_with_k_nodes_neg(mean_g, begin, end, k, topk=topk)
    if not results:
        raise SystemExit("no path found")

    times = np.linspace(1 / max_node, 1, max_node)

    print(f"pkl_dir: {pkl_dir}")
    print(f"square_mode: {args.square_mode}")
    print(f"one_shot: {args.one_shot}")
    print(f"number_of_sample_for_graph: {args.number_of_sample_for_graph} (0 = all)")
    print(f"total_pkls_in_dir: {total_pkls}")
    if selected_pkl is not None:
        print(f"selected_pkl: {selected_pkl}")
    print(f"num_graphs: {len(paths)}")
    print(f"max_node: {max_node} (nodes 0..{max_node - 1}), begin={begin}, end={end}")
    print(f"k (vertices on full path): {k}")
    print(f"topk: {topk}")
    print(f"num_paths_found: {len(results)}")

    for rank, (cost, path) in enumerate(results, start=1):
        if len(path) != k:
            raise RuntimeError(f"expected path length {k}, got {len(path)}: {path}")
        path_inner = path[1:-1][::-1]
        optimal_times = [float(times[p]) for p in path_inner]
        print(f"--- path rank {rank}/{len(results)} ---")
        print(f"cost: {cost}")
        print(f"full_path: {path}")
        print(f"path after [1:-1][::-1]: {path_inner}")
        print(f"optimal_times (t_list[p]): {optimal_times}")


if __name__ == "__main__":
    main()
