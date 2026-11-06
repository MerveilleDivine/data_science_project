# Project design and analysis protocol

**Mervine Muganguzi | KTU Data Science Project**

Design recorded 3 November 2026; methods and status reconciled 6 November 2026. This document describes the completed analysis and its original hypotheses. The machine-readable freeze record is `outputs/modeling/frozen_protocol.json`; results and interpretation are in `modeling_findings.md`. The final report and presentation are provided separately from the code repository.

## Title and objective

**Predicting Student Dropout and Academic Success: Enrollment Data versus First-Semester Performance**

This project investigates how well student outcomes can be predicted using information available at enrollment and how the addition of first-semester records changes predictive performance. The individual project covers planning, public-data acquisition, preparation, exploration, modeling, visualization, and interpretation.

The central question is: **How well do enrollment variables distinguish the three recorded outcomes, and what additional predictive information is provided by first-semester performance?**

## Data source and context

The source is UCI dataset 697 [1], compiled from student records at the Polytechnic Institute of Portalegre, Portugal. The dataset descriptor covers entrants from 2008/09 to 2018/19 [3]. Each row represents a student. The target is the status at the nominal end of the course: `Dropout`, `Enrolled`, or `Graduate`. The source definition of dropout includes changes of institution or field; it is not restricted to leaving higher education permanently [3].

The downloaded CSV contains 4,424 students, 36 candidate features, and one target column. Its class counts are 1,421 Dropout (32.12%), 794 Enrolled (17.95%), and 2,209 Graduate (49.93%). The file has no empty cells or exact duplicate rows. Unknown/blank parental responses are encoded as categories. Raw bytes and their SHA-256 checksum are retained. The dataset license is CC BY 4.0.

## Questions, hypotheses, and expected results

| ID | Original hypothesis | Assessment |
| --- | --- | --- |
| H1 | Enrollment-based classifiers achieve higher macro-F1 than a majority-class baseline. | Compare logistic regression and random forest with a training-majority dummy classifier; use the reserved holdout for the final comparison. |
| H2 | Adding first-semester records increases macro-F1 for the same classification algorithm and settings. | Compare information sets A and B on identical students and folds; retain the same chosen hyperparameters for each paired comparison. |
| H3 | Lower first-semester pass rates are associated with a higher recorded dropout proportion. | Summarize fixed pass-rate bands on development data with group sizes and pointwise 95% Wilson intervals. |

H1 and H2 were specified before predictive modeling. Their completed holdout comparisons appear in `modeling_findings.md`. H1 is assessed by observed score differences; no inferential interval was specified for its baseline comparison. H2 uses the paired intervals defined below. H3 is an exploratory development-data association and does not establish causation or the timing of withdrawal.

The original expectation was that enrollment data would provide some predictive information and that first-semester grades and approved-unit counts might improve the comparison. The smaller `Enrolled` class was expected to remain difficult to distinguish because it represents students still studying without completion at the nominal duration. These expectations were informed by the source studies [2,3]; they are kept distinct from the measured results.

## Information sets

| Set | Fields | Interpretation |
| --- | --- | --- |
| A: enrollment core | Application mode; application order; course; daytime/evening attendance; previous qualification; previous qualification grade; admission grade; age at enrollment. | Eight fields used for the enrollment-based comparison. |
| B: enrollment plus semester one | Set A plus semester-one counts of credited units, enrolled units, evaluations, approved units, units without evaluations, and the average grade. | Fourteen fields used for a retrospective information-gain comparison. |

The evaluation field counts **evaluations**, not distinct evaluated modules. No second-semester fields enter either model. Debt, tuition payment, scholarship, and macroeconomic fields are excluded because the snapshot does not establish their exact recording times. The remaining family and demographic variables are retained in the source file but excluded from this compact comparison.

The selected scope makes the comparison easier to explain and reproduce. It does not imply that excluded fields are inherently irrelevant or that a strong outcome association proves leakage.

## Data processing and exploratory analysis

1. Verify the source checksum and schema. Preserve all original values.
2. Standardize headers, including the attendance header's trailing tab and the source spelling `Nacionality`.
3. Audit empty cells, duplicates, ranges, category codes, and zero values. Parental qualification code 34 and occupation code 99 retain their unknown/blank meaning.
4. Reserve the stratified 20% holdout before feature-outcome exploration. Use development data for numeric summaries, outcome plots, grade and age comparisons, and pass-rate analysis.
5. Treat nominal codes as categories and one-hot encode them. Standardize numeric inputs for logistic regression using training-fold means and standard deviations. Fit all learned transformations within the training folds [5].

The exploratory pass rate is approved units divided by enrolled units. It is undefined for zero enrolled units; those students form a separate group. The fixed bands are [0,0.25], (0.25,0.50], (0.50,0.75], and (0.75,1]. Zero grades remain recorded values.

## Models and validation protocol

The models are a majority-class dummy classifier, multinomial logistic regression, and a random forest. The dummy classifier predicts the most frequent training label. Logistic regression provides a linear comparison, while the forest allows nonlinear relationships and interactions.

The split contains 3,539 development rows and 885 holdout rows, with seed 2026. Five stratified validation folds are stored as row-index assignments and reused for both information sets. The fixed split measures performance within this dataset, rather than across future cohorts.

Hyperparameters were selected using enrollment set A on development folds. For logistic regression, the grid is C in {0.1, 1, 10} and class_weight in {None, balanced}, with solver lbfgs and max_iter 2000. For the random forest, n_estimators is 300; max_depth is in {8, 16, None}; min_samples_leaf is in {1, 3, 5}; and class_weight is in {None, balanced}. All random model settings use seed 2026. Nominal encoding uses handle_unknown='ignore'.

The configuration with the highest mean validation macro-F1 was retained for each algorithm. A tie is resolved by the smaller validation standard deviation and then the first configuration in the recorded grid order. The same selected configuration is applied to sets A and B. H2 therefore measures the addition of fields under common model settings, rather than separately optimized pipelines. The paired comparison is performed for both logistic regression and random forest.

Validation scores support parameter selection; they are not treated as unbiased final performance estimates [8]. After configurations and analysis choices were frozen, the prespecified models were fitted on the complete development set and evaluated on the holdout. The holdout did not guide feature selection, tuning, or threshold changes. Reproducing the recorded calculations or regenerating figures does not create a new independent test sample.

The main score is macro-F1. Supporting results are balanced accuracy, per-class precision/recall/F1, a confusion matrix, and overall accuracy. Undefined precision/F1 is assigned zero and reported explicitly. For H2, a descriptive 95% interval for each holdout macro-F1 difference uses 1,000 paired bootstrap samples, stratified by the true class, with seed 2026. Both information sets use the same sampled rows; the interval does not account for training-sample variability.

Permutation importance uses validation data, with three permutations per field in each of the five folds. The same folds also selected settings, so these importance estimates are exploratory. Correlated features can share or mask importance. Feature importance describes the fitted model's behavior rather than causes of dropout.

## Mathematical foundations

- Standardization uses z = (x - training mean) / training standard deviation.
- Multinomial logistic regression uses p(y=k | x) = exp(w_k^T x + b_k) / sum_j exp(w_j^T x + b_j), with three classes. Coefficients are fitted using regularized cross-entropy.
- A random forest combines decision trees fitted to bootstrap samples and random candidate feature subsets. Its class probability is the mean of the individual trees' probabilities.
- For each class k, precision is TP_k / (TP_k + FP_k), recall is TP_k / (TP_k + FN_k), and F1 is 2TP_k / (2TP_k + FP_k + FN_k).
- Macro-F1 is (F1_Dropout + F1_Enrolled + F1_Graduate) / 3. Balanced accuracy is the mean of the three class recalls.
- Wilson intervals quantify pointwise uncertainty around the observed dropout proportions within each pass-rate band; they do not adjust for confounding or multiple comparisons.

## Project planning: CRISP-DM

| Phase | Project output | Progress |
| --- | --- | --- |
| Business understanding | Research question, scope, and evaluation criteria | Defined |
| Data understanding | Source review, audit, and development-data visualizations | Completed |
| Data preparation | Preserved source, field policy, fixed split/folds, and fitted preprocessing pipelines | Completed |
| Modeling | Baseline, logistic regression, and forest comparisons | Completed |
| Evaluation | Class errors, paired uncertainty, and holdout comparison | Completed |
| Deployment | Reproducible GitHub analysis, separate final report, and class presentation | Deliverables prepared; course upload and live presentation remain |

CRISP-DM is iterative [7]. In this project, deployment consists of making the analysis reproducible and communicating its findings. The analysis package records the completed data and modeling stages. The final report follows a standard academic structure because no lecturer template was supplied. The presentation is prepared for 7-10 minutes. The report remains outside the code repository.

## Risks and limits

The data are historical and drawn from one institution. Results cannot establish performance at KTU or among current students. Neither individual outcome dates nor cohort identifiers are available for a valid future-cohort test. Semester-one records may reflect a withdrawal that already occurred, so set B provides a retrospective comparison rather than evidence of prospective early-warning value. `Enrolled` is an observed status, not an eventual outcome. Upstream source cleaning has already occurred; this project reports its own audit separately.

## Assessment and submission

| Criterion | Weight | Evidence |
| --- | --- | --- |
| Documentation | 20% | Source, context, attribution, data dictionary, and project plan |
| Report | 30% | Hypotheses, expected results, CRISP-DM, sequential methods, and visualizations |
| Methods explanation | 20% | Purpose and mathematical foundations of preprocessing, models, and metrics |
| Interpretation | 20% | Class errors, uncertainty, findings, and limitations |
| GitHub | 10% | Code, README, dependencies, and reproducible outputs |

The final report filename is `mervine_muganguzi_final_project.pdf`. It will include the GitHub repository URL. The report itself will be submitted separately and excluded from the repository. References are listed in `research_notes.md`.
