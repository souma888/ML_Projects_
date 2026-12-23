# Data dictionary

The [IBM Telco Customer Churn CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) has 7,043 rows and 21 columns. One row describes a fictional customer. [IBM's sample documentation](https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn) defines churn as departure in the last month. The upstream repository lists [Apache-2.0](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE). This project links to the CSV and does not redistribute it.

The notebook checks the source SHA-256 against `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.

| Source column | Meaning | Role |
| --- | --- | --- |
| `customerID` | Unique identifier within the sample | Verify uniqueness. Excluded from models and profile key. |
| `gender` | Recorded category, Female or Male | Audit grouping. Excluded in the primary policy and restored in the sensitivity model. |
| `SeniorCitizen` | IBM's binary senior-citizen indicator | Model input and secondary intersectional audit field. |
| `Partner` | Whether a partner is recorded | Categorical input |
| `Dependents` | Whether dependents are recorded | Categorical input |
| `tenure` | Months as a customer | Numeric input |
| `PhoneService` | Whether phone service is present | Categorical input |
| `MultipleLines` | Multiple phone lines, single line, or no phone service | Categorical input |
| `InternetService` | Internet service type or no service | Categorical input |
| `OnlineSecurity` | Online security add-on status | Categorical input |
| `OnlineBackup` | Online backup add-on status | Categorical input |
| `DeviceProtection` | Device protection add-on status | Categorical input |
| `TechSupport` | Technical support add-on status | Categorical input |
| `StreamingTV` | Television streaming status | Categorical input |
| `StreamingMovies` | Movie streaming status | Categorical input |
| `Contract` | Month-to-month, one-year, or two-year contract | Categorical input |
| `PaperlessBilling` | Whether paperless billing is used | Categorical input |
| `PaymentMethod` | Recorded bill payment method | Categorical input |
| `MonthlyCharges` | Recorded monthly charge amount | Numeric input |
| `TotalCharges` | Recorded cumulative charge amount | Converted to numeric. Blank cells remain missing until fold-local imputation. |
| `Churn` | Recorded last-month departure, Yes or No | Binary target mapped to 1 or 0 |

The exact-profile key fingerprints the primary inputs after converting `TotalCharges` to numeric. It does not include identifiers, recorded gender, or the outcome. "No internet service" and "No phone service" stay explicit categories. The raw CSV has no observation timestamp and no verified timeline for when individual account fields became available.

Notebook case reviews use the zero-based source row rather than the customer ID. "Female minus Male" means left-minus-right across the exact labels in the sample. These labels cannot represent groups missing from the file or establish a customer's gender identity.
