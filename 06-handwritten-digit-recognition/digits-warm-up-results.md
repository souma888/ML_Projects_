# Digit benchmark results

The RBF SVM had the highest mean validation macro F1. The gap to the random forest was about half a percentage point on these folds, so I'd rerun the comparison on a larger dataset before making much of the ordering.

## Five-fold validation

| Model | Mean macro F1 | Fold SD | Mean accuracy |
| --- | ---: | ---: | ---: |
| Most-frequent baseline | 0.0183 | 0.0000 | 0.1009 |
| Logistic regression | 0.9679 | 0.0073 | 0.9680 |
| Random forest | 0.9763 | 0.0081 | 0.9763 |
| RBF SVM | **0.9818** | 0.0040 | **0.9819** |

## Final check on 360 held-out images

| Metric | Score |
| --- | ---: |
| Accuracy | 0.9806 |
| Macro precision | 0.981 |
| Macro recall | 0.980 |
| Macro F1 | 0.9804 |
| Macro one-vs-rest ROC AUC | 0.9995 |
| Most-frequent baseline macro F1 | 0.0182 |

The SVM got 353 of 360 images right. It missed three of the 35 eights, two of which it called ones. Eight had the lowest recall (0.914). The notebook contains the confusion matrix, example mistakes and a pixel permutation plot.

The split was stratified by digit with seed 42. Scikit-learn 1.7.2 was used for this run. The dataset contains small grayscale images and no writer IDs, so the score estimates performance on similar images under this split.
