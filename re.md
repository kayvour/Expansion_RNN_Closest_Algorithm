

# Research Extension: Seed-Order Sensitivity in Reverse Nearest-Neighbor Dynamics

## 1. Background

The source paper, *Asymptotic Convergence of Average Cluster Size under Reverse Nearest-Neighbor Dynamics in Euclidean Space*, introduces the **Expansion RNN-Closest** procedure. It constructs a directed 1-nearest-neighbor graph, recursively expands components through reverse nearest-neighbor links, and then adds the seed’s nearest neighbor if that point remains unassigned.

Across the tested uniform and Gaussian point distributions in two and three dimensions, the paper reports that the average non-singleton component size stabilizes near 2.61 in 2D and 2.65 in 3D. These are empirical findings for the tested settings, not a proof of universal convergence.

An important property of the procedure is that the order in which seeds are selected can affect which points are assigned to each component. The paper addresses this by repeating experiments with randomized seed orders and reporting aggregate statistics.

## 2. Proposed Research Problem

**How does seed-selection order affect the component structure and observed average component size of Expansion RNN-Closest, and how does this sensitivity change as the number of points increases?**

The project will investigate whether the reported stability of the average component size is accompanied by stability in other structural properties, or whether different seed orders can produce substantially different component assignments despite similar averages.

## 3. Research Questions

1. How much does the seed order change the component sizes and memberships for a fixed point set?
2. Does seed-order sensitivity decrease as the number of points increases?
3. Does the sensitivity differ between uniform and Gaussian point distributions, or between 2D and 3D?
4. Are changes in the average non-singleton component size associated with changes in singleton-outlier proportion, maximum component size, or the full component-size distribution?

## 4. Proposed Methodology

### 4.1 Reproduce the baseline

Implement Expansion RNN-Closest according to the source paper and reproduce its baseline experiments for uniform and Gaussian point sets in 2D and 3D. Use the same component and outlier definitions as the source paper so that results are comparable.

### 4.2 Isolate seed-order effects

For each generated point set, run the algorithm multiple times using different randomized seed orders while keeping the point coordinates fixed. This separates variation caused by seed order from variation caused by generating a new point set.

### 4.3 Vary sample size and geometry

Test increasing point-set sizes and the two distributions and dimensions used in the source paper. The initial study should retain this scope; extensions to other dimensions or distributions can be considered after the baseline is reproduced.

### 4.4 Measure structural variation

Record the following for each run:

- Average non-singleton component size
- Number and proportion of singleton outliers
- Maximum component size
- Component-size distribution
- Variation in component membership across seed orders

Compare results across seed orders for the same point set, then compare the amount of variation across sample sizes, dimensions, and distributions.

## 5. Expected Contribution

The project will provide a more detailed characterization of the stochastic behavior of Expansion RNN-Closest by examining **seed-order sensitivity**, rather than only the average component size across randomized trials.

The expected output is an empirical analysis of whether increasing sample size is associated with reduced variation in component structure, and whether this behavior depends on the tested dimension or point distribution. The study will not assume in advance that seed-order sensitivity vanishes or that the observed average is a universal limit.

## 6. Scope and Limitations

The initial project will focus on the original Expansion RNN-Closest procedure and the source paper’s tested settings. It will not introduce a new clustering objective or evaluate clustering quality against ground-truth labels.

Any conclusions will be limited to the tested point distributions, dimensions, sample sizes, and seed-order sampling strategy. Establishing a formal convergence result would require a separate theoretical analysis.

## 7. Literature Review: Topics to Study

### A. Nearest-neighbor graphs

- Directed 1-nearest-neighbor graphs
- Reverse nearest neighbors and in-degree distributions
- Structural properties of nearest-neighbor graphs in Euclidean space

### B. Stochastic geometry

- Random point processes and random geometric structures
- Effects of point density and spatial dimension on nearest-neighbor relations
- Probabilistic analysis of local geometric graph properties

### C. Randomized graph procedures and order dependence

- Algorithms whose output depends on vertex or seed processing order
- Randomized traversal and component formation
- Measuring variability across randomized runs

### D. Component-size distributions and asymptotics

- Component-size distributions in geometric graphs
- Empirical convergence and finite-sample effects
- Distinguishing stability of an average from stability of an entire distribution

### E. Experimental methodology

- Repeated trials and variance estimation
- Separating randomness in input data from randomness in algorithm execution
- Reporting uncertainty and reproducibility in simulation-based studies

## 8. Working Title

**Seed-Order Sensitivity and Structural Variability in Reverse Nearest-Neighbor Dynamics**

