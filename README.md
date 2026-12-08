# Expansion RNN-Closest

Official companion code and verification suite for the manuscript *(currently under review at IEEE Access)*:

> **Asymptotic Convergence of Average Cluster Size under Reverse Nearest-Neighbor Dynamics in Euclidean Space**  
> Tarun Chebolu, Aditya Narayan Bhandari, and Alok Chauhan  
> School of Computer Science and Engineering, Vellore Institute of Technology, Chennai, India

---

## Scientific Overview

**Expansion RNN-Closest** (Algorithm 1 in the manuscript) is a parameter-free stochastic geometric procedure defined on the directed Euclidean 1-nearest-neighbor graph (1-NNG). Rather than optimizing a clustering objective or recovering ground-truth class labels, this repository studies the empirical asymptotic behavior of non-outlier component sizes as the sample size $n$ scales from $10^3$ to $10^7$.

Given a finite point set $X = \{x_i\}_{i=1}^n \subset \mathbb{R}^d$, each iteration proceeds as follows:

1. **1-NNG Construction:** Build a spatial index (`sklearn.neighbors.KDTree`, `leaf_size=30`) and query $k = 2$ neighbors (`indices[:, 1]`) to assign each vertex $i$ its nearest neighbor $NN(i) = \arg\min_{u \neq i} \|x_i - x_u\|_2$.
2. **Reverse Nearest-Neighbor (RNN) Map:** In one pass, construct predecessor lists $R(u) = \{i \mid NN(i) = u\}$.
3. **Random Seed & Recursive RNN Expansion:** Draw an unassigned `seed` uniformly at random from the remaining unassigned vertices, and recursively absorb all unassigned predecessors reachable via $R(\cdot)$ to form $C^*$.
4. **Closest-Point Augmentation & Singleton Handling:** Inspect $NN(\text{seed})$ **once** after expansion terminates; if still unassigned, add it to the cluster without exploring its own reverse neighbors ($C_{\text{final}}$). Components with $|C_{\text{final}}| = 1$ are labeled `-1` (singleton outliers); all others receive sequential cluster IDs (`0, 1, ...`).

**Complexity:** Expected $O(dn \log n)$ runtime in low dimensions (dominated by KD-tree construction and queries) and $O(nd + n)$ space.

---

## Experimental Protocol & Key Findings

Experiments span 4 settings—**Uniform** ($x_i \sim \mathcal{U}(1, 100)^d$) and **Standard Isotropic Gaussian** ($x_i \sim \mathcal{N}(0, 1)^d$) in $d \in \{2, 3\}$—across **37 sample sizes** ($10^3\text{–}10^4$ step $10^3$; $2\cdot 10^4\text{–}10^5$ step $10^4$; $2\cdot 10^5\text{–}10^6$ step $10^5$; $2\cdot 10^6\text{–}10^7$ step $10^6$), with $T = 100$ unseeded independent trials per $(d, n, \text{distribution})$.

At $n = 10^7$ (Manuscript Table 1), the run-level average non-outlier cluster size $\overline{A}$ stabilizes by dimension with shrinking inter-trial spread $\sigma_A \propto n^{-1/2}$:

| Setting | $n$ | $\overline{A}$ | $\sigma_A$ | $\overline{k_r}$ | $\overline{K_r}$ | $\overline{q_r}$ | $\overline{P_r}$ (%) | $\max_r M_r^{\max}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform $\mathbb{R}^2$ | $10^7$ | 2.6086 | 0.00050 | 3,575,777 | 4,247,868 | 672,091 | 6.72 | 18 |
| Uniform $\mathbb{R}^3$ | $10^7$ | 2.6517 | 0.00054 | 3,492,394 | 4,231,786 | 739,392 | 7.39 | 22 |
| Gaussian $\mathbb{R}^2$ | $10^7$ | 2.6085 | 0.00050 | 3,575,951 | 4,248,147 | 672,196 | 6.72 | 18 |
| Gaussian $\mathbb{R}^3$ | $10^7$ | 2.6519 | 0.00053 | 3,492,047 | 4,231,366 | 739,319 | 7.39 | 21 |

- $\overline{A}$, $\sigma_A$: Mean and sample standard deviation (`ddof=1`) of run-level average non-outlier cluster size $A_r$ (Eqs. 7–9).
- $\overline{k_r}$, $\overline{q_r}$, $\overline{K_r} = \overline{k_r} + \overline{q_r}$: Mean non-singleton clusters, singleton outliers, and total components.
- $\overline{P_r} = 100 \cdot \overline{q_r} / n$: Mean outlier percentage; $\max_r M_r^{\max}$: largest cluster observed across all $T$ trials.

---

## Repository Structure

```text
.
├── expansion_rnn_closest.py            # Algorithm 1, metrics, data generators, and CLI runner
├── tests/
│   └── test_expansion_rnn_closest.py   # Unit tests (Section II.D toy cases, Fig. 2 invariant, runner)
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License
├── .gitignore                          # Excludes local venv, caches, CSV outputs, and draft PDFs
└── README.md
```

---

## Environment Setup

The reference experiments in Section III.B used Python `3.13.5` with `numpy`, `pandas`, and `scikit-learn`. [requirements.txt](requirements.txt) specifies `numpy>=2.0.0`, `pandas>=2.2.0`, and `scikit-learn>=1.5.0` (verified on Python `3.13.13` with `numpy 2.5.5`, `pandas 3.1.2`, and `scikit-learn 1.9.1`).

```bash
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### Command-Line Interface

Run an individual paper setting (outputs written to `results_<distribution>_<dimension>d/` by default):

```bash
python expansion_rnn_closest.py --distribution uniform --dimension 2
python expansion_rnn_closest.py --distribution uniform --dimension 3
python expansion_rnn_closest.py --distribution gaussian --dimension 2
python expansion_rnn_closest.py --distribution gaussian --dimension 3
```

Run all four paper settings across all 37 sample sizes ($10^3$ to $10^7$, $T = 100$ trials each):

```bash
python expansion_rnn_closest.py --all-settings
```

> **Resource Note:** Running the full schedule up to $n = 10^7$ for $T = 100$ trials across all four configurations is compute-intensive. For a quick smoke run on smaller sample sizes:
>
> ```bash
> python expansion_rnn_closest.py --distribution uniform --dimension 2 --trials 5 --point-counts 1000 5000 --output-dir ./tmp_results
> ```

#### CLI Options

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--distribution` | `uniform`, `gaussian` | `uniform` | Point distribution to sample from (`U(1, 100)` or `N(0, 1)`) |
| `--dimension` | `2`, `3` | `2` | Euclidean embedding dimension |
| `--all-settings` | flag | `False` | Run all four paper settings (`uniform`/`gaussian` × `2D`/`3D`) |
| `--trials` | `int` | `100` | Number of independent trials $T$ per sample size |
| `--point-counts` | `int ...` | 37 sizes ($10^3\text{–}10^7$) | Custom list of sample sizes $n$ |
| `--output-dir` | `str` | `results_<dist>_<dim>d` | Output directory (or base directory when `--all-settings` is set) |

### Python API

You can also import [expansion_rnn_closest.py](expansion_rnn_closest.py) directly in Python:

```python
import numpy as np
from expansion_rnn_closest import (
    expansion_rnn_plus_closest_clustering,
    calculate_cluster_metrics,
    generate_uniform_nd,
    generate_gaussian_nd,
)

X = generate_uniform_nd(1000, 2)
labels, runtime_sec = expansion_rnn_plus_closest_clustering(X)
metrics = calculate_cluster_metrics(labels)
```

### Output Schema

Each run writes:
- **Per-$n$ trial logs** (`<distribution>_<dimension>d_<n>.csv`): `dataset_name`, `distribution`, `n_points`, `dimension`, `iteration`, `runtime_seconds`, `min_cluster_size`, `max_cluster_size`, `avg_cluster_size`, `num_clusters`, `num_outliers`, `total_clusters`, `outlier_pct`.
- **Aggregated summary** (`<distribution>_<dimension>d_summary.csv`): grouped by `["dataset_name", "distribution", "n_points", "dimension"]` with:
  - `runtime_seconds`: `mean`, `std`, `min`, `max`
  - `num_clusters`, `total_clusters`, `min_cluster_size`, `avg_cluster_size`, `num_outliers`, `outlier_pct`: `mean`, `std` (`ddof=1`)
  - `max_cluster_size`: `mean`, `std`, `max` ($\max_r M_r^{\max}$ in Table 1)

### Small Interactive Frontend

A dependency-free browser demo is available in [frontend/index.html](frontend/index.html). It animates the Section II.D toy cases and the closest-point augmentation invariant from Figure 2.

Start it from the repository root:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000/frontend/`.

---

## Verification & Unit Tests

Run the verification suite in [tests/test_expansion_rnn_closest.py](tests/test_expansion_rnn_closest.py):

```bash
python -m unittest discover -s tests -v
```

The test suite verifies:
- **Section II.D Toy Illustration (Figs. 5–9):** Exact cluster and outlier assignments for the 6-point set under Case 1 (seeds `A`, `E` $\to$ `{A,B,C}`, `{D,E,F}`) and Case 2 (seeds `F`, `C`, `A`, `D` $\to$ `{E,F}`, `{B,C}`, singleton outliers `A`, `D`).
- **Fig. 2 Closest-Point Augmentation Invariant:** Confirms `NN(seed)` added during augmentation does not expand its own reverse neighbors.
- **Metrics & Schedule Integrity:** `calculate_cluster_metrics` all-outlier fallback, 37-element `default_point_counts()` bounds/uniqueness, generator shapes/ranges, and end-to-end runner CSV & summary outputs.

### Reproducibility Note

For any fixed point set $X$, KD-tree tie-breaking order, and seed sequence $S_r$, Algorithm 1 is deterministic. In the Monte Carlo experiments, the RNG is intentionally left unseeded across trials so both $X_r$ and $S_r$ vary independently over $T = 100$ runs.

---

## Citation

If you use this code in your research, please cite the manuscript (to be updated with final IEEE Access DOI upon publication):

```bibtex
@article{chebolu2026expansion,
  author  = {Chebolu, Tarun and Bhandari, Aditya Narayan and Chauhan, Alok},
  title   = {Asymptotic Convergence of Average Cluster Size under Reverse Nearest-Neighbor Dynamics in Euclidean Space},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## License

The code in this repository is released under the [MIT License](LICENSE).

## Changelog

Project updates are recorded in [CHANGELOG.md](CHANGELOG.md).
