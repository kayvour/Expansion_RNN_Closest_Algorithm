import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree


# ================= CLUSTERING ALGORITHM ================= #
# (UNCHANGED — exactly as you requested)

def expansion_rnn_plus_closest_clustering(X):
    start_time = time.time()
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one point")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one dimension")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values")
    if len(X) == 1:
        return np.array([-1], dtype=int), time.time() - start_time

    n_points = len(X)

    kdtree = KDTree(X, leaf_size=30)
    _, indices = kdtree.query(X, k=2)
    nearest_neighbors = indices[:, 1]

    reverse_lookup = defaultdict(list)
    for i, nn in enumerate(nearest_neighbors):
        reverse_lookup[nn].append(i)

    labels = np.full(n_points, -1, dtype=int)
    assigned = np.zeros(n_points, dtype=bool)

    unassigned = list(range(n_points))
    pos = {i: i for i in unassigned}

    def remove_from_unassigned(x):
        i = pos[x]
        last = unassigned[-1]
        unassigned[i] = last
        pos[last] = i
        unassigned.pop()
        del pos[x]

    cluster_id = 0

    while unassigned:
        r = np.random.randint(len(unassigned))
        seed = unassigned[r]

        assigned[seed] = True
        remove_from_unassigned(seed)

        cluster = {seed}
        queue = [seed]

        while queue:
            cur = queue.pop()
            for rn in reverse_lookup[cur]:
                if not assigned[rn]:
                    assigned[rn] = True
                    cluster.add(rn)
                    remove_from_unassigned(rn)
                    queue.append(rn)

        closest = nearest_neighbors[seed]
        if not assigned[closest]:
            assigned[closest] = True
            cluster.add(closest)
            remove_from_unassigned(closest)

        cluster = np.array(sorted(cluster))
        if len(cluster) == 1:
            labels[cluster[0]] = -1
        else:
            labels[cluster] = cluster_id
            cluster_id += 1

    return labels, time.time() - start_time


# ================= METRICS ================= #

def calculate_cluster_metrics(labels):
    mask = labels != -1
    non_outliers = labels[mask]

    if non_outliers.size == 0:
        return {
            "min_cluster_size": 0,
            "max_cluster_size": 0,
            "avg_cluster_size": 0.0,
            "num_clusters": 0,
            "num_outliers": int(np.sum(~mask))
        }

    _, counts = np.unique(non_outliers, return_counts=True)
    return {
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "avg_cluster_size": float(counts.mean()),
        "num_clusters": len(counts),
        "num_outliers": int(np.sum(~mask))
    }


# ================= DATA ================= #

def generate_uniform_nd(n, d):
    return np.random.uniform(1.0, 100.0, size=(n, d))

def generate_gaussian_nd(n, d, mean=0.0, std=1.0):
    return np.random.normal(loc=mean, scale=std, size=(n, d))



DISTRIBUTIONS = {
    "uniform": generate_uniform_nd,
    "gaussian": generate_gaussian_nd,
}


def default_point_counts():
    """Return the 37 sample sizes from Section III.D of the paper (10^3 to 10^7)."""
    return (
        list(range(1_000, 10_001, 1_000))
        + list(range(20_000, 100_001, 10_000))
        + list(range(200_000, 1_000_001, 100_000))
        + list(range(2_000_000, 10_000_001, 1_000_000))
    )


# ================= RUNNER ================= #

def run_experiments(
    distribution="uniform",
    dimension=2,
    trials=100,
    point_counts=None,
    output_dir=None,
):
    """Run Expansion RNN-Closest experiments and save per-n and summary CSVs."""
    if distribution not in DISTRIBUTIONS:
        raise ValueError(
            f"Unsupported distribution '{distribution}'. Choose from: {sorted(DISTRIBUTIONS)}"
        )
    if dimension < 1:
        raise ValueError(f"dimension must be >= 1, got {dimension}")
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")

    generator = DISTRIBUTIONS[distribution]
    counts = default_point_counts() if point_counts is None else list(point_counts)
    if not counts:
        raise ValueError("point_counts must contain at least one sample size")
    for n in counts:
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool):
            raise ValueError(f"point_counts values must be integers, got {n!r}")
        if n < 1:
            raise ValueError(f"point_counts values must be >= 1, got {n}")
    folder = output_dir or f"results_{distribution}_{dimension}d"
    os.makedirs(folder, exist_ok=True)

    all_results = []

    for n in counts:
        print(f"\n{'='*70}")
        print(f"{distribution.capitalize()} {dimension}D | Points: {n:,}")
        print(f"{'='*70}")

        dataset_results = []

        for it in range(1, trials + 1):
            X = generator(n, dimension)
            labels, runtime = expansion_rnn_plus_closest_clustering(X)
            metrics = calculate_cluster_metrics(labels)

            dataset_results.append({
                "dataset_name": f"{distribution}_{dimension}d_{n}",
                "distribution": distribution,
                "n_points": n,
                "dimension": dimension,
                "iteration": it,
                "runtime_seconds": runtime,
                **metrics,
                "total_clusters": metrics["num_clusters"] + metrics["num_outliers"],
                "outlier_pct": 100.0 * metrics["num_outliers"] / n,
            })

            print(f"  Iter {it}/{trials} | runtime = {runtime:.3f}s")

        df = pd.DataFrame(dataset_results)
        out_file = os.path.join(folder, f"{distribution}_{dimension}d_{n}.csv")
        df.to_csv(out_file, index=False, float_format="%.10f")
        print(f"Saved: {out_file}")

        all_results.append(df)

    summary = (
        pd.concat(all_results, ignore_index=True)
        .groupby(["dataset_name", "distribution", "n_points", "dimension"])
        .agg({
            "runtime_seconds": ["mean", "std", "min", "max"],
            "num_clusters": ["mean", "std"],
            "total_clusters": ["mean", "std"],
            "min_cluster_size": ["mean", "std"],
            "max_cluster_size": ["mean", "std", "max"],
            "avg_cluster_size": ["mean", "std"],
            "num_outliers": ["mean", "std"],
            "outlier_pct": ["mean", "std"],
        })
        .round(10)
    )

    summary_file = os.path.join(folder, f"{distribution}_{dimension}d_summary.csv")
    summary.to_csv(summary_file, float_format="%.10f")
    print(f"\nSaved summary: {summary_file}")
    return summary


def run_uniform_nd_experiments(d):
    """Backward-compatible wrapper for uniform N-D experiments."""
    return run_experiments(distribution="uniform", dimension=d)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Expansion RNN-Closest asymptotic clustering experiments."
    )
    parser.add_argument(
        "--distribution",
        choices=["uniform", "gaussian"],
        default="uniform",
        help="Point distribution to sample from (default: uniform).",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        choices=[2, 3],
        default=2,
        help="Euclidean embedding dimension (default: 2).",
    )
    parser.add_argument(
        "--all-settings",
        action="store_true",
        help="Run all four paper settings (uniform/gaussian in 2D and 3D).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100,
        help="Number of independent trials per sample size (default: 100).",
    )
    parser.add_argument(
        "--point-counts",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of sample sizes n (defaults to 10^3..10^7 paper schedule).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (or base directory when --all-settings is used).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.all_settings:
        for dist in ("uniform", "gaussian"):
            for dim in (2, 3):
                out_dir = (
                    os.path.join(args.output_dir, f"results_{dist}_{dim}d")
                    if args.output_dir
                    else None
                )
                run_experiments(
                    distribution=dist,
                    dimension=dim,
                    trials=args.trials,
                    point_counts=args.point_counts,
                    output_dir=out_dir,
                )
    else:
        run_experiments(
            distribution=args.distribution,
            dimension=args.dimension,
            trials=args.trials,
            point_counts=args.point_counts,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
