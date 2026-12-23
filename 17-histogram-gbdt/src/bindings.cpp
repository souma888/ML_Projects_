#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>

#include "gbdt.hpp"

namespace py = pybind11;
using histgbdt::HistogramGBDT;
using histgbdt::Params;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_core, m) {
    py::class_<HistogramGBDT>(m, "HistogramGBDT")
        .def(py::init([](int n_estimators, double learning_rate, int max_depth,
                         int max_leaves, int max_bins, int min_samples_leaf, double l2,
                         bool histogram_subtraction, int n_threads, bool profile) {
                 return HistogramGBDT(
                     Params{n_estimators, learning_rate, max_depth, max_leaves,
                            max_bins, min_samples_leaf, l2, histogram_subtraction,
                            n_threads, profile});
             }),
             py::kw_only(), py::arg("n_estimators") = 100,
             py::arg("learning_rate") = 0.1, py::arg("max_depth") = 4,
             py::arg("max_leaves") = 16, py::arg("max_bins") = 64,
             py::arg("min_samples_leaf") = 10, py::arg("l2") = 1.0,
             py::arg("histogram_subtraction") = true, py::arg("n_threads") = 1,
             py::arg("profile") = false)
        .def_static("parallel_enabled", &HistogramGBDT::parallel_enabled)
        .def("fit",
             [](HistogramGBDT& model, const Array& x, const Array& y) -> HistogramGBDT& {
                 if (x.ndim() != 2 || y.ndim() != 1 || x.shape(0) != y.shape(0)) {
                     throw std::invalid_argument("expected X[n_rows, n_features] and y[n_rows]");
                 }
                 model.fit(x.data(), y.data(), x.shape(0), x.shape(1));
                 return model;
             },
             py::arg("X"), py::arg("y"), py::return_value_policy::reference_internal)
        .def("predict",
             [](const HistogramGBDT& model, const Array& x) {
                 if (x.ndim() != 2) {
                     throw std::invalid_argument("expected X[n_rows, n_features]");
                 }
                 py::array_t<double> out(x.shape(0));
                 model.predict(x.data(), out.mutable_data(), x.shape(0), x.shape(1));
                 return out;
             },
             py::arg("X"))
        .def("tree_structure", [](const HistogramGBDT& model) {
            py::list trees;
            for (const auto& tree : model.trees()) {
                py::list nodes;
                for (const auto& node : tree) {
                    if (node.left < 0) {
                        nodes.append(py::none());
                        continue;
                    }
                    py::object threshold = py::none();
                    if (std::isfinite(node.threshold)) {
                        threshold = py::float_(node.threshold);
                    }
                    nodes.append(py::make_tuple(node.feature, threshold, node.missing_left,
                                               node.left, node.right));
                }
                trees.append(nodes);
            }
            return trees;
        })
        .def_property_readonly("fit_profile", [](const HistogramGBDT& model) {
            const auto& stats = model.profile();
            return py::dict(
                py::arg("validation_ms") = stats.validation_ms,
                py::arg("binning_ms") = stats.binning_ms,
                py::arg("histogram_ms") = stats.histogram_ms,
                py::arg("subtraction_ms") = stats.subtraction_ms,
                py::arg("split_scan_ms") = stats.split_scan_ms,
                py::arg("partition_ms") = stats.partition_ms,
                py::arg("update_ms") = stats.update_ms,
                py::arg("histograms_built") = stats.histograms_built,
                py::arg("histograms_subtracted") = stats.histograms_subtracted,
                py::arg("histogram_row_feature_updates") = stats.histogram_row_feature_updates,
                py::arg("nodes_scanned") = stats.nodes_scanned,
                py::arg("splits") = stats.splits);
        });
}
