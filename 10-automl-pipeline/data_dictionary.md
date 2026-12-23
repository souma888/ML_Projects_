# Data dictionary

## UCI Wine

One row represents one wine sample, with 13 chemistry measurements. The target is one of three cultivars. The study uses scikit-learn's 178-row bundled copy of [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), published under CC BY 4.0. See [the original dataset record](https://doi.org/10.24432/C5PC7J).

## Seeded repeated-campaign fixture

One row represents an observation from one of 72 synthetic campaigns, with eight rows per campaign. The feature and group roles are explicit:

| Field | Meaning | Role |
| --- | --- | --- |
| `activity` | Gaussian activity measurement with deliberately missing values | Numeric model input |
| `tenure` | Positive simulated duration | Numeric model input |
| `channel` | Campaign-level channel category | Categorical model input |
| campaign ID | Shared synthetic campaign identifier | Grouping only in the main experiment |
| `campaign_code` | Same identifier represented as a category | Used only in the shortcut experiment |
| outcome | `low`, `medium`, or `high` from a noisy score with a campaign-level term | Target |

The latent campaign effect and generator noise are omitted from model inputs. Reports use the post-reset zero-based row number in both bundled datasets.
