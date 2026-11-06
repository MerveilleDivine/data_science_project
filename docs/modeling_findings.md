# Results and interpretation

**Mervine Muganguzi | KTU Data Science Project | 6 November 2026**

The prespecified comparison uses 3,539 development students and the same 885 held-out students for every classifier. Set A contains eight enrollment fields; set B adds six first-semester fields. Settings were selected on development set A and retained for B. No settings were selected from holdout results.

## Holdout performance

| Classifier | Information set | Macro-F1 | Balanced accuracy | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Majority baseline | A | 0.222 | 0.333 | 0.499 |
| Logistic regression | A | 0.505 | 0.514 | 0.538 |
| Logistic regression | B | 0.645 | 0.649 | 0.692 |
| Random forest | A | 0.497 | 0.508 | 0.525 |
| Random forest | B | 0.654 | 0.659 | 0.698 |


Both enrollment classifiers have higher observed macro-F1 than the majority baseline (H1). This is a comparison of scores in the held-out sample; no uncertainty interval was specified for the baseline contrast. A baseline that always predicts Graduate achieves about 50% accuracy but zero recall for Dropout and Enrolled. Macro-F1 exposes that limitation.

## Added first-semester information

| Algorithm | Macro-F1 gain (B - A) | Paired 95% interval |
| --- | ---: | --- |
| Logistic regression | 0.140 | [0.104, 0.178] |
| Random forest | 0.157 | [0.120, 0.193] |


Both paired comparisons show higher macro-F1 with semester-one fields (H2), under the common settings selected for each algorithm. The 1,000 bootstrap samples resample the same held-out rows for A and B within each true class. The percentile intervals condition on the fitted models and observed class counts. They exclude training-sample variability, model-selection uncertainty, and changes across institutions or cohorts.

## Errors and interpretation

With set B, logistic regression recalls 61.6% of Dropout, 53.5% of Enrolled, and 79.6% of Graduate students. Enrolled remains the hardest class by recall.

With set B, random forest recalls 63.0% of Dropout, 55.3% of Enrolled, and 79.4% of Graduate students. Enrolled remains the hardest class by recall.

The set-B forest has a macro-F1 about 0.009 higher than set-B logistic regression. The protocol did not specify an uncertainty comparison between algorithms, so this small difference does not establish a reliable winner.

In development data, dropout is 88.13% (475/539) in the 0-25% semester-one pass-rate band and 11.76% (260/2,210) in the >75-100% band (H3). Students with no enrolled units are kept separate: 41.10% (60/146) have a Dropout label. These are descriptive associations, not causal effects or predictive scores.

Validation permutation importance describes how the fitted models use fields. Settings were selected using these folds, and correlated fields can share importance. Fold standard deviations in the figure describe variation across the five folds; they are not confidence intervals.

## Scope of the conclusion

First-semester fields contain additional retrospective predictive information in this historical Portalegre dataset. Individual withdrawal dates and verified semester-one enrollment status are absent. Some records can therefore reflect a withdrawal that has already occurred. The analysis cannot establish a live early-warning benefit, causal effects, future-cohort performance, or performance at KTU. Enrolled is a status at nominal course duration, not an eventual lifetime outcome.

The recorded predictions and primary numerical results are preserved. Rechecking them or rebuilding the presentation does not create a new independent holdout evaluation.
