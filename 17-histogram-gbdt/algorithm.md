# How the trainer works

## Squared-error boosting

Initialize every prediction to the training mean. At a given boosting round, the residual for row $i$ is $r_i = y_i - f_i$. A leaf containing $N$ rows with residual sum $R$ adds $R/(N+\lambda)$, scaled by the learning rate. This is the minimizer of half squared error within the leaf plus an L2 penalty on its value.

The split score is the gain in the regularized objective, up to a common factor of one half.

$$
\frac{R_L^2}{N_L+\lambda}
+ \frac{R_R^2}{N_R+\lambda}
- \frac{(R_L+R_R)^2}{N_L+N_R+\lambda}.
$$

The trainer maintains a max-heap of candidate leaves. It expands the highest-gain leaf until it hits the leaf budget, and it screens every candidate against maximum depth and minimum child size. After growing a tree, it applies the tree to the training rows before calculating the next residuals.

## Binning and histogram subtraction

The bin mapper sorts finite values for each training feature, takes rank-based cuts, removes duplicate cuts and drops cuts at the feature maximum. It stores one byte per training value, with a missing bucket reserved only when NaNs are observed in that training feature. Constant columns are skipped unless they contain both finite and missing values.

A histogram stores the row count and residual sum per bin. A prefix scan considers each cut from left to right. In reference mode, every leaf being considered gets its own row scan. The optimization uses the fact that the children partition the parent:

$$
H_{\text{large}}[j,b] = H_{\text{parent}}[j,b] - H_{\text{small}}[j,b].
$$

If both children are eligible for split search, the trainer scans rows only for the smaller child. It then subtracts that histogram in place from the parent's buffer. If only one child is eligible, it builds that histogram directly. A derived bucket with a zero count gets an exact zero residual sum. Candidate histograms remain alive in the heap until they are expanded or discarded. This adds memory to the optimized mode.

For $p$ dense features, $B$ bins and children of sizes $m_s$ and $m_l$, rebuilding costs $O(p(m_s+m_l))$ bin updates. The optimized pair costs $O(pm_s+pB)$, in addition to the search both variants already perform. Its benefit depends on the child sizes, number of bins, memory layout and time spent in other stages. The reported row-feature update counter counts actual accumulator updates over active columns. It does not count histogram subtraction or split scanning.

## Routing NaNs

When a node contains missing values, each finite threshold is scored with the missing bucket on the right and on the left. Both directions include NaNs in child counts and apply the same minimum leaf size. One additional candidate puts all finite values on one side and all missing values on the other. For a node whose split feature has no missing rows, a NaN at prediction time follows the larger training child, with left preferred when the sizes tie.

The tree stores the raw feature threshold and a missing direction. A tree dump exposes each internal node as `(feature, threshold, missing_left, left_index, right_index)` and each leaf as `None`. A missing-only split uses a `None` threshold inside its internal-node tuple. Infinities in inputs are rejected. Finite values and NaNs are intentionally distinct, and zero is an ordinary finite value.

## Parallel work and numerical parity

Feature workers own disjoint bin columns during binning and disjoint histogram ranges during accumulation. Large split scans can also parallelize by feature. Feature-level winners are reduced in increasing feature order. Prediction and per-tree updates parallelize by row. Residual sums and sample partitioning preserve row order. Small work batches stay serial to avoid OpenMP region overhead.

Floating-point subtraction can round differently from direct accumulation. Gain comparisons keep the earlier candidate within a scale-relative tolerance. The winning split's priority is recomputed by visiting that feature's rows in order, so sibling priorities are comparable across modes. The benchmark compares every node's feature, threshold, direction and topology, then checks predictions at absolute and relative tolerances of $10^{-10}$. These checks apply to the measured runs and fixtures. Nearly tied floating-point objectives can still require extra care on other data or compilers.

## Profiling contract

The profile reports wall time in milliseconds for validation, binning, histogram builds, histogram subtraction, split scans, partitioning and boosting updates. The fit timer also includes unassigned work such as tree and heap allocation, candidate bookkeeping and Python API overhead. The profile's operation counters are collected even with timings disabled. The tests cover the original squared-error calculations, missing routing, byte capacity, tie order, repeatability and parity across both builder modes and thread counts.
