# Data dictionary

The notebook reads the original archives without committing raw data. It validates both schemas and prints the archive SHA-256 hashes. The numerical preprocessing is fitted inside each training fold.

## White Wine Quality

One row is one white-wine sample. UCI publishes the input columns from physicochemical tests and the target from sensory assessments. This study uses the white wine file only. The group key is a fingerprint of the 11 input columns. There are no producer, wine lot, or acquisition-time fields available for the split. [Cortez et al., UCI Wine Quality, CC BY 4.0](https://doi.org/10.24432/C56S3T)

| Column | Meaning | Role |
| --- | --- | --- |
| `fixed acidity` | Fixed component of wine acidity | Numeric input |
| `volatile acidity` | Volatile component of wine acidity | Numeric input |
| `citric acid` | Citric acid measurement | Numeric input |
| `residual sugar` | Sugar remaining after fermentation | Numeric input |
| `chlorides` | Chloride measurement | Numeric input |
| `free sulfur dioxide` | Free sulfur dioxide | Numeric input |
| `total sulfur dioxide` | Total sulfur dioxide | Numeric input |
| `density` | Wine density | Numeric input |
| `pH` | Acidity measured on the pH scale | Numeric input |
| `sulphates` | Sulphate measurement | Numeric input |
| `alcohol` | Alcohol measurement | Numeric input |
| `quality` | Published sensory score on a 0–10 scale. The study treats it as an ordinal numeric target. | Target |

## Spambase

One row is one email. The archive provides computed features and a spam label. It has no raw message text, sender ID, or timestamp in the feature table. The group key excludes the target and the two inputs marked below. [Hopkins et al., UCI Spambase, CC BY 4.0](https://doi.org/10.24432/C53G6X)

| Columns | Meaning | Role |
| --- | --- | --- |
| `word_freq_*` | Percentage of message words matching the named token | 48 published columns. The model uses 46. |
| `char_freq_*` | Percentage of the message's characters matching the named symbol | Six numeric inputs |
| `capital_run_length_average` | Average length of an uninterrupted capital-letter sequence | Numeric input |
| `capital_run_length_longest` | Length of the longest capital-letter sequence | Numeric input |
| `capital_run_length_total` | Total length of the capital-letter sequences | Numeric input |
| `word_freq_george`, `word_freq_650` | Token frequencies identified by UCI as collection-specific signals | Excluded from the input and group key |
| `spam` | `1` denotes spam and `0` legitimate mail | Target |

The six character columns are `char_freq_;`, `char_freq_(`, `char_freq_[`, `char_freq_!`, `char_freq_$`, and `char_freq_#`.

## Simulations and generated fields

| Column or array | Meaning |
| --- | --- |
| `customer` | Simulated customer ID. Some IDs first appear after the prediction cutoff. |
| `week`, `observed_at` | Week of the simulated event and timestamp of the available features |
| `risk_input` | Numeric feature observed at prediction time |
| `event` | Simulated binary outcome |
| `label_ready_week` | Week the label becomes available. Training for the start of a cutoff week uses earlier labels only. |
| `late_review_flag`, `review_ready_week` | Outcome-derived feature and its later availability week. Used only for the intentionally invalid comparison. |
| Random-label control arrays | Independent normal inputs and balanced shuffled labels. Their rows are simulated and unrelated to the public data. |
| `source row` in error tables | Zero-based index in the original input CSV, kept only for review |
| `closest dev distance` | Distance to the nearest development input after development-only scaling, divided by the square root of the feature count |
