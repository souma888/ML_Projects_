# Explainability and Fairness Study

**Can a churn model rank customers usefully under a limited review budget, and where do its errors fall across recorded groups?**

I use the fictional [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d) and compare two otherwise matched policies: one excludes recorded gender and one includes it. The experiment treats a flagged customer as a simulated review case. One row is one customer, and the target is recorded departure in the last month.

[Executed notebook](explainability_fairness_study.ipynb) · [Detailed results](results.md) · [Data dictionary](data_dictionary.md) · [Offline tests](test_audit.py)

## Method

1. Audit missing charges, duplicate profiles, target conflicts, charge correlations and group distributions. Reserve separate group-aware partitions for model fitting, threshold selection, and final scoring.
2. Compare a prior, untuned logistic regression, and a nine-setting nested search across logistic regression, random forest, and histogram boosting. Fit imputation, encoding, and scaling inside the folds.
3. Freeze a cutoff on development data for a 25% review budget. Compare the policies on ranking, calibration, recall, false-positive rates and review volume, then stress the decision at 15% and 35% budgets.
4. Explain the fitted scores with exact linear SHAP and raw-feature sampled Shapley paths. Compare them with held-out single and joint permutation importance. Review 20 individual errors, explain two extreme cases locally, and audit recorded gender × senior-citizen groups.

## Results

| Check | What the holdout showed |
| --- | --- |
| Model ranking | Random forest reached **0.651 AP** with gender excluded and **0.648** with it included. Untuned logistic regression scored **0.625**. |
| Review volume | The policy picked for 25% on development flagged **26.4%** of holdout customers without gender. Holdout recall was **57.9%**. |
| Gender recall gap | Female minus Male was **-1.6 pp** for the primary policy, with a paired profile-bootstrap interval of **[-11.2 pp, +7.7 pp]**. |
| Effect of restoring gender | The recall gap moved by **+1.5 pp** [-1.5 pp, +4.6 pp]. The data do not establish the direction of this change. |
| Explaining the score | Contract led the selected forest by sampled probability attribution and held-out permutation importance. Tenure led the logistic comparator's log-odds attribution. |

![Subgroup gaps and profile-bootstrap intervals for the two policies.](figures/subgroup_gaps.png)

*The signed gaps use Female minus Male. Intervals quantify holdout sampling variability for the fitted policies.*

![Two reference-aware explanation methods ranked different features highest.](figures/attribution_comparison.png)

*The left panel uses log odds for logistic regression. The right panel uses churn probability for the selected model. The units and fitted models differ.*

![Precision–recall, ROC, calibration and primary confusion matrix on the holdout.](figures/holdout_diagnostics.png)

## Limitations

- The CSV is a fictional, cross-sectional sample without a verified feature-availability timeline. It cannot establish future prediction, intervention benefit, or real-world retention outcomes.
- The recorded gender categories are limited to those in the CSV. Removing that column leaves other information available to the model. Wide intervals and a small observed gap leave room for uncertainty.
- Interventional explanations depend on their reference population and can produce feature combinations that would be uncommon in practice. Permutation importance measures model reliance under a specific perturbation.
- Intersectional counts are smaller. This update uses a new grouped analysis of a previously studied data source. Independent replication would require another source.

## Run the study

From the repository root, install the [dependencies](../requirements.txt) and start Jupyter:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Run all notebook cells on a CPU. It downloads the CSV if missing, verifies its SHA-256, and writes `artifacts/metrics.json` plus the two fitted `joblib` bundles. To run offline, place [the IBM CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) at `data/raw/Telco-Customer-Churn.csv` in the project folder.

```powershell
python -m pip install -r 14-explainability-fairness-study/requirements-test.txt
python -m pytest 14-explainability-fairness-study/test_audit.py -q
```

The tests use synthetic fixtures and run offline. The notebook also verifies that both exported bundles reproduce the original scores and review flags.
