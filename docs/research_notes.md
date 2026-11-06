# Research notes

Source review begun 3 November 2026; project status updated 6 November 2026.

This focused source review informs the project plan. The evidence comes from original studies, the official dataset record, and official method documentation. The findings below are separated from the project design choices.

## Evidence and implications

| Source | Evidence checked | Implication for this project |
| --- | --- | --- |
| UCI dataset record [1] | Three recorded outcomes, public attribution license, and enrollment plus semester variables. | Retain all outcomes, cite the dataset, and distinguish information sets. |
| Martins et al. (2021) [2], abstract only | Enrollment-based models were tested; identifying a minority outcome remained difficult. | Compare with an interpretable model and inspect every class. The abstract informs the qualitative context; numerical benchmark values are not used. |
| Realinho et al. (2022) [3], full descriptor | The records cover 2008/09-2018/19 at Portalegre. Dropout can include transfers. The authors identify semester performance among influential predictors. | Bound interpretation to this dataset and compare information availability explicitly. The information-set comparison addresses the project research question. |
| Kapoor and Narayanan (2023) [4] | Leakage can inflate reported predictive performance; their taxonomy considers several routes to leakage. | Review both validation procedures and whether inputs exist at the intended prediction time. |
| scikit-learn [5,6] | Pipelines isolate fitted transformations; classification metrics describe different kinds of errors. | Fit preprocessing within folds and use macro-F1 with per-class diagnostics. |
| IBM CRISP-DM [7] | The lifecycle has six iterative phases. | Keep an explicit planning structure and record outputs at each stage. |

## Findings from the downloaded file

The unmodified CSV has 4,424 rows and 37 columns: 36 candidate features and one outcome. Counts are 1,421 Dropout, 794 Enrolled, and 2,209 Graduate. The audit found no empty cells or exact duplicate rows. There are coded unknown/blank values in parental fields. The attendance header contains a trailing tab. These are measurements of the downloaded file, not model results.

The 2022 descriptor refers to 35 attributes, while the current UCI record and downloaded file have 36 predictors plus the outcome. The analysis uses the 37-column downloaded snapshot and records its checksum. The attribute-count discrepancy is noted without assuming its cause.

## Methodological choices and limitations

The core comparison uses eight intake fields and six additional semester-one fields. This compact scope is a project decision. Payment, debt, scholarship, and macroeconomic fields are excluded because their exact recording times are not established by the snapshot. A high association with the outcome would not, by itself, prove leakage.

The absence of dated withdrawals or semester-one enrollment status prevents constructing a verified end-of-semester risk set. Therefore the second information set supports a retrospective comparison, not a validated live alert system. A stratified random split measures within-dataset generalization; it does not establish future-cohort performance.

Modeling and the fixed holdout comparison are complete. The measured H1/H2 results are reported in `modeling_findings.md` and notebook 02. H3 is described using development data in notebook 01. The studies above motivate the design; their results are not substitutes for this project's measurements.

## References

1. Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89>. Dataset record: <https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>. License: CC BY 4.0. Accessed 3 November 2026.
2. Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). *Early Prediction of Student's Performance in Higher Education: A Case Study*. WorldCIST 2021, pp. 166-175. <https://doi.org/10.1007/978-3-030-72657-7_16>. Evidence used: publisher abstract.
3. Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). *Predicting Student Dropout and Academic Success*. Data, 7(11), 146. <https://doi.org/10.3390/data7110146>. Dataset descriptor. Open-access copy: <https://pdfs.semanticscholar.org/6f6b/c57232d584b79fca7852c41f77b103ca9929.pdf>.
4. Kapoor, S., & Narayanan, A. (2023). *Leakage and the reproducibility crisis in machine-learning-based science*. Patterns, 4(9), 100804. <https://doi.org/10.1016/j.patter.2023.100804>.
5. scikit-learn. *Common pitfalls and recommended practices*. <https://scikit-learn.org/stable/common_pitfalls.html>. Accessed 3 November 2026.
6. scikit-learn. *Metrics and scoring: quantifying the quality of predictions*. <https://scikit-learn.org/stable/modules/model_evaluation.html>. Accessed 3 November 2026.
7. IBM. *SPSS Modeler CRISP-DM Guide*, introduction. <https://www.ibm.com/docs/en/SS3RA7_18.5.0/pdf/ModelerCRISPDM.pdf>. Accessed 3 November 2026.
8. scikit-learn. *Nested versus non-nested cross-validation*. <https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html>. Accessed 3 November 2026.
