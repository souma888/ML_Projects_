#include "gbdt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace histgbdt {
namespace {

using Rows = std::vector<std::size_t>;
using Clock = std::chrono::steady_clock;

struct Bin {
    std::size_t count = 0;
    double residual = 0;
};

using Histogram = std::vector<Bin>;

struct Feature {
    std::vector<double> cuts;
    std::vector<std::uint8_t> bins;
    std::size_t offset = 0;
    bool has_missing = false;

    std::size_t missing_bin() const { return cuts.size() + 1; }
    std::size_t width() const { return missing_bin() + has_missing; }
};

struct BinnedData {
    std::vector<Feature> columns;
    std::vector<std::size_t> active;
    std::size_t width = 0;
};

struct Split {
    double gain = 0;
    std::size_t feature = 0;
    std::size_t bin = 0;
    bool missing_left = false;
};

struct Candidate {
    Split split;
    Rows rows;
    Histogram hist;
    int node;
    int depth;
};

class Phase {
public:
    Phase(bool enabled, double& ms) : elapsed_(enabled ? &ms : nullptr) {
        if (elapsed_) {
            start_ = Clock::now();
        }
    }

    ~Phase() {
        if (elapsed_) {
            *elapsed_ += std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
        }
    }

private:
    double* elapsed_;
    Clock::time_point start_;
};

template <typename Fn>
void parallel_for(std::size_t size, int threads, bool enough_work, const Fn& fn) {
#ifdef _OPENMP
    if (threads > 1 && enough_work && size > 1) {
        const auto end = static_cast<std::ptrdiff_t>(size);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t i = 0; i < end; ++i) {
            fn(static_cast<std::size_t>(i), omp_get_thread_num());
        }
        return;
    }
#else
    (void)threads;
    (void)enough_work;
#endif
    for (std::size_t i = 0; i < size; ++i) {
        fn(i, 0);
    }
}

void validate_features(const double* x, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        if (std::isinf(x[i])) {
            throw std::invalid_argument("X may contain NaN but must not contain infinity");
        }
    }
}

BinnedData make_bins(const double* x, std::size_t rows, std::size_t cols, const Params& params) {
    BinnedData data;
    data.columns.resize(cols);
    for (auto& feature : data.columns) {
        feature.bins.resize(rows);
        feature.cuts.reserve(params.max_bins - 1);
    }
    const bool enough_work = rows * cols >= 32768;
    const int workers = enough_work ? std::min(params.n_threads, static_cast<int>(cols)) : 1;
    std::vector<std::vector<double>> scratch(workers);
    for (auto& sorted : scratch) {
        sorted.reserve(rows);
    }

    parallel_for(cols, workers, enough_work, [&](std::size_t j, int worker) {
        auto& feature = data.columns[j];
        auto& sorted = scratch[worker];
        sorted.clear();
        for (std::size_t row = 0; row < rows; ++row) {
            const double value = x[row * cols + j];
            if (!std::isnan(value)) {
                sorted.push_back(value);
            }
        }
        feature.has_missing = sorted.size() != rows;
        std::sort(sorted.begin(), sorted.end());
        // Reserve a byte value for missing only when the feature needs it.
        const auto bins = std::min(
            sorted.size(), static_cast<std::size_t>(params.max_bins - feature.has_missing));
        for (std::size_t i = 1; i < bins; ++i) {
            const double cut = sorted[i * sorted.size() / bins - 1];
            if (cut < sorted.back() && (feature.cuts.empty() || cut > feature.cuts.back())) {
                feature.cuts.push_back(cut);
            }
        }
        for (std::size_t row = 0; row < rows; ++row) {
            const double value = x[row * cols + j];
            const auto bin = std::isnan(value) ? feature.missing_bin()
                : std::lower_bound(feature.cuts.begin(), feature.cuts.end(), value)
                    - feature.cuts.begin();
            feature.bins[row] = static_cast<std::uint8_t>(bin);
        }
    });

    for (std::size_t j = 0; j < cols; ++j) {
        auto& feature = data.columns[j];
        if (!feature.cuts.empty()
            || (feature.has_missing && feature.bins.end() != std::find(
                    feature.bins.begin(), feature.bins.end(), std::uint8_t{0}))) {
            feature.offset = data.width;
            data.width += feature.width();
            data.active.push_back(j);
        }
    }
    return data;
}

Histogram build_histogram(const BinnedData& data, const Rows& rows,
                          const std::vector<double>& residuals, const Params& params,
                          FitProfile& stats) {
    Phase phase(params.profile, stats.histogram_ms);
    Histogram hist(data.width);
    ++stats.histograms_built;
    stats.histogram_row_feature_updates += rows.size() * data.active.size();
    parallel_for(data.active.size(), params.n_threads, rows.size() * data.active.size() >= 16384,
                 [&](std::size_t index, int) {
        const auto& feature = data.columns[data.active[index]];
        auto* bins = hist.data() + feature.offset;
        for (const auto row : rows) {
            auto& bin = bins[feature.bins[row]];
            ++bin.count;
            bin.residual += residuals[row];
        }
    });
    return hist;
}

void subtract_histogram(Histogram& parent, const Histogram& child,
                        const Params& params, FitProfile& stats) {
    Phase phase(params.profile, stats.subtraction_ms);
    ++stats.histograms_subtracted;
    for (std::size_t i = 0; i < parent.size(); ++i) {
        parent[i].count -= child[i].count;
        parent[i].residual = parent[i].count == 0 ? 0 : parent[i].residual - child[i].residual;
    }
}

double leaf_score(double sum, std::size_t count, double l2) {
    return sum * (sum / (static_cast<double>(count) + l2));
}

bool improves(double gain, double best, double parent) {
    const double scale = std::max({std::abs(parent), std::abs(gain), std::abs(best)});
    // Subtraction changes rounding. Keep the earlier boundary for numerical ties.
    return gain - best > 128 * std::numeric_limits<double>::epsilon() * scale;
}

Split scan_feature(const Feature& feature, const Bin* hist, std::size_t j,
                   std::size_t count, double total, double parent, const Params& params) {
    const Bin missing = feature.has_missing ? hist[feature.missing_bin()] : Bin{};
    const auto min_leaf = static_cast<std::size_t>(params.min_samples_leaf);
    Split best;
    Bin prefix;
    for (std::size_t bin = 0; bin < feature.missing_bin(); ++bin) {
        if (hist[bin].count == 0 && bin < feature.cuts.size()) {
            continue;
        }
        prefix.count += hist[bin].count;
        prefix.residual += hist[bin].residual;

        const auto try_direction = [&](bool missing_left) {
            const auto n_left = prefix.count + (missing_left ? missing.count : 0);
            const auto n_right = count - n_left;
            if (n_left < min_leaf || n_right < min_leaf) {
                return;
            }
            const double left = prefix.residual + (missing_left ? missing.residual : 0);
            const double gain = leaf_score(left, n_left, params.l2)
                              + leaf_score(total - left, n_right, params.l2) - parent;
            if (improves(gain, best.gain, parent)) {
                const bool default_left = missing.count == 0 ? n_left >= n_right : missing_left;
                best = {gain, j, bin, default_left};
            }
        };
        try_direction(false);
        if (missing.count && bin < feature.cuts.size()) {
            try_direction(true);
        }
    }
    return best;
}

bool goes_left(const Feature& feature, std::size_t row, const Split& split) {
    const auto bin = feature.bins[row];
    return feature.has_missing && bin == feature.missing_bin()
        ? split.missing_left : bin <= split.bin;
}

Split best_split(const BinnedData& data, const Histogram& hist, const Rows& rows,
                 const std::vector<double>& residuals, double total,
                 const Params& params, FitProfile& stats) {
    Phase phase(params.profile, stats.split_scan_ms);
    ++stats.nodes_scanned;
    const auto parent = leaf_score(total, rows.size(), params.l2);
    std::vector<Split> options(data.active.size());
    parallel_for(data.active.size(), params.n_threads, data.width >= 4096,
                 [&](std::size_t index, int) {
        const auto feature = data.active[index];
        const auto& column = data.columns[feature];
        options[index] = scan_feature(column, hist.data() + column.offset, feature,
                                      rows.size(), total, parent, params);
    });
    Split best;
    for (const auto& split : options) {
        if (improves(split.gain, best.gain, parent)) {
            best = split;
        }
    }
    if (best.gain == 0) {
        return best;
    }

    // Rank competing leaves with a row-order sum independent of the histogram variant.
    Bin left;
    const auto& column = data.columns[best.feature];
    for (const auto row : rows) {
        if (goes_left(column, row, best)) {
            ++left.count;
            left.residual += residuals[row];
        }
    }
    const double gain = leaf_score(left.residual, left.count, params.l2)
                      + leaf_score(total - left.residual, rows.size() - left.count, params.l2)
                      - parent;
    best.gain = improves(gain, 0, parent) ? gain : 0;
    return best;
}

bool lower_priority(const Candidate& a, const Candidate& b) {
    if (a.split.gain != b.split.gain) {
        return a.split.gain < b.split.gain;
    }
    return a.node > b.node;
}

double tree_value(const HistogramGBDT::Tree& tree, const double* row) {
    std::size_t index = 0;
    while (tree[index].left >= 0) {
        const auto& node = tree[index];
        const double value = row[node.feature];
        const bool left = std::isnan(value) ? node.missing_left : value <= node.threshold;
        index = left ? node.left : node.right;
    }
    return tree[index].value;
}

HistogramGBDT::Tree grow_tree(const BinnedData& data, const std::vector<double>& residuals,
                              double root_sum, const Params& params, FitProfile& stats) {
    HistogramGBDT::Tree tree;
    std::vector<Candidate> pending;
    const auto can_search = [&](std::size_t count, int depth) {
        return data.width > 0 && depth < params.max_depth
            && count / 2 >= static_cast<std::size_t>(params.min_samples_leaf);
    };
    const auto add_node = [&](std::size_t size, double sum) {
        const auto index = static_cast<int>(tree.size());
        tree.emplace_back();
        tree.back().value = sum / (static_cast<double>(size) + params.l2);
        return index;
    };
    const auto enqueue = [&](int node, int depth, Rows rows, double sum, Histogram hist) {
        const auto split = best_split(data, hist, rows, residuals, sum, params, stats);
        if (split.gain > 0) {
            if (!params.histogram_subtraction) {
                Histogram{}.swap(hist);
            }
            pending.push_back({split, std::move(rows), std::move(hist), node, depth});
            std::push_heap(pending.begin(), pending.end(), lower_priority);
        }
    };

    add_node(residuals.size(), root_sum);
    if (params.max_leaves > 1 && can_search(residuals.size(), 0)) {
        Rows rows(residuals.size());
        std::iota(rows.begin(), rows.end(), std::size_t{0});
        auto hist = build_histogram(data, rows, residuals, params, stats);
        enqueue(0, 0, std::move(rows), root_sum, std::move(hist));
    }

    int leaves = 1;
    while (leaves < params.max_leaves && !pending.empty()) {
        std::pop_heap(pending.begin(), pending.end(), lower_priority);
        auto next = std::move(pending.back());
        pending.pop_back();
        const auto& column = data.columns[next.split.feature];

        Rows left;
        Rows right;
        double left_sum = 0;
        double right_sum = 0;
        {
            Phase phase(params.profile, stats.partition_ms);
            for (const auto row : next.rows) {
                if (goes_left(column, row, next.split)) {
                    left.push_back(row);
                    left_sum += residuals[row];
                } else {
                    right.push_back(row);
                    right_sum += residuals[row];
                }
            }
        }

        const int left_node = add_node(left.size(), left_sum);
        const int right_node = add_node(right.size(), right_sum);
        auto& node = tree[next.node];
        node.left = left_node;
        node.right = right_node;
        node.feature = next.split.feature;
        node.threshold = next.split.bin < column.cuts.size() ? column.cuts[next.split.bin]
            : std::numeric_limits<double>::infinity();
        node.missing_left = next.split.missing_left;
        ++stats.splits;
        ++leaves;
        if (leaves == params.max_leaves) {
            break;
        }

        const int depth = next.depth + 1;
        const bool search_left = can_search(left.size(), depth);
        const bool search_right = can_search(right.size(), depth);
        Histogram left_hist;
        Histogram right_hist;
        if (params.histogram_subtraction && search_left && search_right) {
            if (left.size() <= right.size()) {
                left_hist = build_histogram(data, left, residuals, params, stats);
                subtract_histogram(next.hist, left_hist, params, stats);
                right_hist = std::move(next.hist);
            } else {
                right_hist = build_histogram(data, right, residuals, params, stats);
                subtract_histogram(next.hist, right_hist, params, stats);
                left_hist = std::move(next.hist);
            }
        } else {
            if (search_left) {
                left_hist = build_histogram(data, left, residuals, params, stats);
            }
            if (search_right) {
                right_hist = build_histogram(data, right, residuals, params, stats);
            }
        }
        if (search_left) {
            enqueue(left_node, depth, std::move(left), left_sum, std::move(left_hist));
        }
        if (search_right) {
            enqueue(right_node, depth, std::move(right), right_sum, std::move(right_hist));
        }
    }
    return tree;
}

}  // namespace

HistogramGBDT::HistogramGBDT(Params params) : params_(params) {
    if (params.n_estimators < 1 || params.max_depth < 1 || params.max_leaves < 1
        || params.max_leaves > std::numeric_limits<int>::max() / 2
        || params.max_bins < 2 || params.max_bins > 256 || params.min_samples_leaf < 1
        || !std::isfinite(params.learning_rate) || params.learning_rate <= 0
        || params.learning_rate > 1 || !std::isfinite(params.l2) || params.l2 < 0
        || params.n_threads < 1 || params.n_threads > 64) {
        throw std::invalid_argument("invalid boosting parameters");
    }
    if (params.n_threads > 1 && !parallel_enabled()) {
        throw std::invalid_argument("n_threads > 1 requires a build with OpenMP");
    }
}

bool HistogramGBDT::parallel_enabled() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

void HistogramGBDT::fit(const double* x, const double* y, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("fit needs at least one row and feature");
    }
    FitProfile stats;
    {
        Phase phase(params_.profile, stats.validation_ms);
        validate_features(x, rows * cols);
        if (std::any_of(y, y + rows, [](double value) { return !std::isfinite(value); })) {
            throw std::invalid_argument("y must contain only finite values");
        }
    }
    const auto binned = [&] {
        Phase phase(params_.profile, stats.binning_ms);
        return make_bins(x, rows, cols, params_);
    }();
    const double initial = std::accumulate(y, y + rows, 0.0) / static_cast<double>(rows);
    if (!std::isfinite(initial)) {
        throw std::invalid_argument("y mean overflowed; rescale y");
    }

    std::vector<Tree> trees;
    trees.reserve(params_.n_estimators);
    std::vector<double> fitted(rows, initial);
    std::vector<double> residuals(rows);
    for (int round = 0; round < params_.n_estimators; ++round) {
        double root_sum = 0;
        {
            Phase phase(params_.profile, stats.update_ms);
            for (std::size_t row = 0; row < rows; ++row) {
                residuals[row] = y[row] - fitted[row];
                root_sum += residuals[row];
            }
        }
        auto tree = grow_tree(binned, residuals, root_sum, params_, stats);
        {
            Phase phase(params_.profile, stats.update_ms);
            parallel_for(rows, params_.n_threads, rows >= 8192, [&](std::size_t row, int) {
                fitted[row] += params_.learning_rate * tree_value(tree, x + row * cols);
            });
        }
        trees.push_back(std::move(tree));
    }

    n_features_ = cols;
    initial_ = initial;
    trees_ = std::move(trees);
    profile_ = stats;
}

void HistogramGBDT::predict(const double* x, double* out, std::size_t rows, std::size_t cols) const {
    if (trees_.empty()) {
        throw std::logic_error("fit the model before calling predict");
    }
    if (cols != n_features_) {
        throw std::invalid_argument("X feature count differs from fit");
    }
    validate_features(x, rows * cols);
    parallel_for(rows, params_.n_threads, rows >= 8192, [&](std::size_t row, int) {
        double prediction = initial_;
        for (const auto& tree : trees_) {
            prediction += params_.learning_rate * tree_value(tree, x + row * cols);
        }
        out[row] = prediction;
    });
}

}  // namespace histgbdt
