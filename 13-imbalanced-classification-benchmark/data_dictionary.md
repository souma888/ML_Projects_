# Data dictionary

## Anonymized credit-card transactions

One row represents one transaction. The original Machine Learning Group at ULB sample has 284,807 rows and 492 recorded frauds, collected over two days. This project uses a verified [TensorFlow-hosted mirror](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.zip) of the [publisher's Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Consult the original data card for reuse terms. The raw CSV is not redistributed.

| Field | Meaning | Role |
| --- | --- | --- |
| `Time` | Seconds since the first recorded transaction | Chronological split and time-block resampling. Excluded from model features. |
| `Amount` | Recorded transaction amount | Model input and holdout error-slice field |
| `V1`–`V28` | Published anonymized principal components | Model inputs. Original variables are unavailable. |
| `Class` | `1` marks fraud and `0` marks genuine activity | Target |

The archive SHA-256 is `afc4d82cd3fe3c984e68987fd4c03617b9293448b393c32a6c3b76f59ae7f3f3`. The code keeps the earliest row for exact repeated model input vectors. It retains the original CSV row index in the error review. Cardholder, merchant, and label-arrival timestamps are unavailable.

## Seeded rare-event simulation

One row represents a synthetic binary event opportunity. Independent Gaussian columns `x0`–`x7` are the model inputs. The event odds depend on `x0`, `x1`, and a thresholded interaction of `x2` and `x3`. Other features carry no generator signal. The fixed seed produces 16,000 rows, with roughly 2.7% positives. No prepared file is required.

The review decision is computed by comparing a frozen score to a cutoff estimated on the policy partition. A false alarm is a reviewed negative and a miss is an unreviewed positive.
