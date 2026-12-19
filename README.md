# Predicting student dropout and academic success

Mervine Muganguzi · Kaunas University of Technology

I compared predictions made at enrollment with predictions that also use first-semester results. The dataset covers 4,424 students at the Polytechnic Institute of Portalegre in Portugal. Each record has one of three outcomes at the end of the usual course duration: Dropout, Enrolled or Graduate.

## Results

Both models improved with semester results. Most of the random forest’s gain in correct predictions came from graduates. Of the 153 additional correct classifications, 105 were graduates, 31 were students who dropped out and 17 were still enrolled.

| Model | Enrollment (A) | With semester results (B) | Gain in macro-F1 (95% interval) |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.505 | 0.645 | 0.140 [0.104, 0.178] |
| Random forest | 0.497 | 0.654 | 0.157 [0.120, 0.193] |

The majority baseline scored 0.222. I selected settings on eight enrollment variables using five folds of the 3,539 development records. I kept those settings fixed when adding six semester variables. The intervals come from 1,000 paired bootstrap samples of the same 885 test students, stratified by outcome.

![Test macro-F1 by model and feature set](outputs/modeling/figures/holdout_macro_f1.png)

## Which students did both models miss?

Of 564 test students who passed more than 75% of their units, 67 dropped out. Both semester models missed [58 of those 67 cases](outputs/dropout_analysis/shared_misses.csv).

That observation led to a separate experiment. I used the 2,210 development students in the same pass band and ranked them by dropout score. If staff could review 20% of records, adding semester results would put 127 dropout cases on the list, up from 104. Among students who passed every unit, the count fell from 40 to 30.

![Change in dropout cases identified when adding semester results at four review capacities](outputs/dropout_analysis/review_capacity.png)

Dots show the original folds. Each line spans the results of 20 alternative five-fold splits. The [analysis notes](docs/dropout_analysis.md) explain the selection rules, comparison groups and limits. The dataset has no withdrawal dates, so we cannot tell whether students were still attending when semester results became available.

## Where to start

1. Open `notebooks/01_data_audit_and_exploration.ipynb` to see the data checks and dropout rates.
2. Open `notebooks/02_modeling_and_evaluation.ipynb` to compare the models and inspect their errors.
3. Run `python check_predictions.py` from this folder to fit the four selected models and compare their predictions with the saved labels. This skips the parameter search.
4. See `src/dropout_analysis.py` for the follow-up experiment. The results are in `outputs/dropout_analysis/`.

## Reproduce the results

Use Python 3.12 from the repository root. Activate a virtual environment and run:

```bash
python -m pip install -r requirements.txt
python -m src.modeling --verify
python -m src.dropout_analysis
python -m unittest discover -s tests -v
```

The verification command checks the recorded predictions, input files, model settings and bootstrap intervals. The next command regenerates the [exploratory tables and figure](outputs/dropout_analysis/).

To repeat the full search over 24 configurations, run `python -m src.modeling --rerun` after installing the dependencies. This replaces the local results and uses the same test students. Run `python -m jupyterlab` to open the notebooks.

## Project files

| Path | Contents |
| --- | --- |
| `notebooks/01_data_audit_and_exploration.ipynb` | Executed initial exploration with explanations and charts |
| `notebooks/02_modeling_and_evaluation.ipynb` | Executed modeling, evaluation, and interpretation |
| `src/dropout_analysis.py` | Paired errors, course comparisons and review lists |
| `src/modeling.py` | Reproducible search, matched comparisons, importance, and final evaluation |
| `outputs/modeling/` | Frozen protocol, search results, predictions, metrics, and figures |
| `src/project_data.py` | Loading, audit, feature policy, and fixed split |
| `data/raw/data.csv` | Unmodified public source data |
| `data/raw/source_metadata.json` | Source, attribution, license, access date, and checksum |
| `data/splits/split_manifest.json` | Reproducible development and holdout indices |
| `data/splits/development_cv_folds.csv` | Five fixed stratified validation-fold assignments |
| `docs/analysis_plan.md` | Questions, hypotheses, methods, and work stages |
| `docs/research_notes.md` | Source review and implications for the project |
| `docs/data_dictionary.csv` | All 37 definitions, units/scales, observed ranges, codes, and field policies |
| `docs/source_codebook.md` | Readable source category mappings and metadata qualifications |
| `docs/modeling_findings.md` | Measured findings, uncertainty, class errors, and interpretation |
| `tests/` | Recorded-run integrity and failure-case checks |
| `outputs/` | Reproducible audit tables and development-data charts |

## Dataset attribution

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89>.

Dataset page: <https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>. The dataset is distributed under **CC BY 4.0**. Source values are unchanged; column names are normalized when loaded. Full references appear in `docs/research_notes.md`.
