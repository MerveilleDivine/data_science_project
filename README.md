# Student Dropout and Academic Success

**Mervine Muganguzi | KTU Data Science Project | Started 3 November 2026; updated 6 November 2026**

This project compares student outcome predictions using eight enrollment fields with predictions that also include six first-semester performance fields. The outcomes are `Dropout`, `Enrolled`, and `Graduate` at the nominal end of a course.

## Research and results

The completed analysis uses 3,539 development students and 885 held-out students. Five fixed development folds select settings on enrollment set A. Each algorithm retains those settings for set B, so the paired comparisons isolate the added fields under common settings.

| Classifier | A: enrollment macro-F1 | B: enrollment plus semester one macro-F1 | Paired gain and descriptive 95% interval |
| --- | ---: | ---: | --- |
| Logistic regression | 0.505 | 0.645 | 0.140 [0.104, 0.178] |
| Random forest | 0.497 | 0.654 | 0.157 [0.120, 0.193] |

The majority baseline scores 0.222. Both algorithms improve after adding semester-one records, while Enrolled remains the hardest outcome by recall. The paired bootstrap intervals condition on these fitted models and observed class counts. Individual withdrawal dates are absent, so the additional-information comparison is retrospective.

![Holdout macro-F1 comparison](outputs/modeling/figures/holdout_macro_f1.png)

The notebooks, source, fixed splits, predictions, numerical records, field definitions, and integrity tests are included. The final report and presentation are distributed separately for course submission.

## Open the project

The project supports Python 3.12.x with the package versions in `requirements.txt`. Verification accepts Python patch-version differences within 3.12; the numerical package versions must match the pins. Clone or extract the complete folder before opening the notebooks. Byte-preserving Git attributes protect the recorded checksums on Windows and other platforms.

From the project folder, create a virtual environment. On Windows, select Python 3.12 explicitly:

```bat
py -3.12 -m venv .venv
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
```

Activate the environment on Windows:

```bat
.venv\Scripts\activate
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the packages and launch Jupyter:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `notebooks/01_data_audit_and_exploration.ipynb` and run its cells in order. The dataset is included, so the notebook can run without downloading it again.

Then open `notebooks/02_modeling_and_evaluation.ipynb`. It verifies and displays the completed experiment, explains the pipelines, and regenerates the result figures. It does not train models when opened or run.

Verify the recorded numerical results, including the paired bootstrap intervals:

```bash
python -m src.modeling --verify
python -m unittest discover -s tests -v
```

The primary experiment record is protected by `outputs/modeling/run_manifest.json`. Verification checks its files, source/data/split hashes, protocol, runtime versions, and agreement with the saved predictions. A missing or changed primary file stops reuse with an explicit error. Notebook-generated tables and charts can be rebuilt from the verified record.

To deliberately reproduce the complete computation, use `python -m src.modeling --rerun`. This replaces the local modeling outputs and uses the same fixed holdout; it does not create a new independent evaluation. The included original run has been preserved through this documentation and code review. Its historical source fingerprint is retained, while the manifest separately records the reviewed implementation and the independent numerical checks. The `holdout_evaluated: false` field in the original freeze file describes the moment before evaluation; the manifest records the completed run status.

## Project files

| Path | Contents |
| --- | --- |
| `notebooks/01_data_audit_and_exploration.ipynb` | Executed initial exploration with explanations and charts |
| `notebooks/02_modeling_and_evaluation.ipynb` | Executed modeling, evaluation, and interpretation |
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

## Evaluation rules

Use identical rows and validation folds for both information sets. Fit transformations inside each cross-validation training fold. Select settings using enrollment set A on development data and retain them for set B. Evaluate the frozen comparisons on the holdout once. Tuning scores are model-selection scores; the holdout provides final evaluation. Macro-F1 is the main score, with per-class recall, precision, F1, and a confusion matrix.

The semester-one comparison is retrospective. Dropout dates and semester-one enrollment status are unavailable, so this file cannot validate a live early-warning system.

## Dataset attribution

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89>.

Dataset page: <https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>. The dataset is distributed under **CC BY 4.0**. Source values are unchanged; column names are normalized when loaded. Full references appear in `docs/research_notes.md`.

## Course submission

The final report is named `mervine_muganguzi_final_project.pdf` and includes this repository link. The report is submitted separately and excluded from Git. The presentation is prepared for 7-10 minutes. No lecturer template was supplied; the report follows a standard academic structure aligned with the published assessment criteria.

The final report, slide deck, speaking script, and personal defense guide are deliberately stored outside this code repository. Delivery to the course platform and the live class presentation remain student actions.
