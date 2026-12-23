#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace histgbdt {

struct Params {
    int n_estimators = 100;
    double learning_rate = 0.1;
    int max_depth = 4;
    int max_leaves = 16;
    int max_bins = 64;
    int min_samples_leaf = 10;
    double l2 = 1.0;
    bool histogram_subtraction = true;
    int n_threads = 1;
    bool profile = false;
};

struct FitProfile {
    double validation_ms = 0;
    double binning_ms = 0;
    double histogram_ms = 0;
    double subtraction_ms = 0;
    double split_scan_ms = 0;
    double partition_ms = 0;
    double update_ms = 0;
    std::uint64_t histograms_built = 0;
    std::uint64_t histograms_subtracted = 0;
    std::uint64_t histogram_row_feature_updates = 0;
    std::uint64_t nodes_scanned = 0;
    std::uint64_t splits = 0;
};

class HistogramGBDT {
public:
    struct Node {
        int left = -1;
        int right = -1;
        std::size_t feature = 0;
        double threshold = 0;
        double value = 0;
        bool missing_left = false;
    };

    using Tree = std::vector<Node>;

    explicit HistogramGBDT(Params params);

    void fit(const double* x, const double* y, std::size_t rows, std::size_t cols);
    void predict(const double* x, double* out, std::size_t rows, std::size_t cols) const;
    static bool parallel_enabled();

    const FitProfile& profile() const { return profile_; }
    const std::vector<Tree>& trees() const { return trees_; }

private:
    Params params_;
    std::size_t n_features_ = 0;
    double initial_ = 0;
    std::vector<Tree> trees_;
    FitProfile profile_;
};

}  // namespace histgbdt
