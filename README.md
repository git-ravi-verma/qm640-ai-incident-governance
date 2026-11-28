# QM640 — AI Incident Risk Theme Classification

Reproducible research code for the QM640 capstone study. The workflow uses a human-reviewed sample of 270 public AI incident/event records and explores whether text features from incident titles and descriptions can classify nine approved primary risk themes.

> **Research limitation:** This is an exploratory, cross-sector study. The dataset is not a representative sample of banking incidents. There is no independent external test set. Model outputs are not suitable for autonomous risk decisions or production deployment.

## Repository structure

```text
qm640-ai-incident-governance/
├── data/
│   └── included_270.csv
├── src/
│   └── run_nested_cv.py
├── outputs/                 # created when the script runs
├── requirements.txt
└── README.md
```

## Dataset

`data/included_270.csv` contains the modelling subset with these fields:

| Field | Description | Use |
|---|---|---|
| `ID` | Unique incident/event record identifier | Audit and traceability |
| `Stream` | Evidence stream label | Descriptive context only; excluded from model features |
| `Title` | Public incident/event title | Text feature |
| `Description` | Public incident/event description | Text feature |
| `Primary_Theme` | Human-approved primary risk theme (T1–T9) | Target label |

The source workbook is **GenAI & Agentic AI Security Incidents v2.0.0**, Zenodo record: https://zenodo.org/records/20248676. Review the source record's licence and attribution requirements before redistributing the data. The CSV included here is a curated subset with human review labels; retain its provenance and do not present it as the complete source dataset.

## Research questions addressed by this code

- **RQ3:** Can text classification predict the human-approved primary risk theme better than a majority-class baseline?
- The workflow also produces class-level metrics and record-level out-of-fold predictions to support error analysis.

The code does not test the RQ2 association between evidence stream and theme; that analysis is documented separately in the capstone materials.

## Methods

1. Validate required columns, unique IDs and class support.
2. Use only `Title` and `Description` as model inputs. `Stream`, severity, CVSS and framework tags are not model predictors, reducing target leakage.
3. Build a scikit-learn pipeline with word-level TF-IDF, English stop-word removal, sublinear term frequency, L2 normalization and a 20,000-feature cap.
4. Compare class-weighted Logistic Regression and class-weighted Linear SVM.
5. Tune `C ∈ {0.1, 1, 10}`, `ngram_range ∈ {(1,1), (1,2)}` and `min_df ∈ {1,2}` using inner 2-fold stratified CV and macro-F1.
6. Estimate performance using outer 3-fold stratified CV repeated five times. Each outer test fold is excluded from its corresponding inner hyperparameter search.
7. Compare against a majority-class baseline fitted on each outer training fold.
8. Report accuracy, macro-F1, weighted-F1, class-level precision/recall/F1, tuning choices and out-of-fold predictions.

Repeated CV folds are dependent resamples, not independent experiments. Do not use the standard deviation across folds/repeats as a formal confidence interval or claim statistical superiority between models without a suitable paired analysis.

## Run locally

Python 3.10–3.12 is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/run_nested_cv.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/run_nested_cv.py
```

Optional arguments:

```bash
python src/run_nested_cv.py --input data/included_270.csv --output-dir outputs --seed 640
```

## Outputs

The script creates:

- `outputs/nested_cv_results.xlsx` — model summary, repeat metrics, class metrics, out-of-fold predictions, tuning choices and method/audit details.
- `outputs/metrics_summary.csv` — compact model comparison.
- `outputs/class_metrics.csv` — class-level metrics.

The first run can take several minutes because hyperparameter tuning is repeated inside each outer fold.

## Interpretation and responsible use

- Macro-F1 is the primary comparison metric because it gives each class equal weight despite class imbalance.
- Weighted-F1 and accuracy are supplementary; they can obscure weak performance on rare classes.
- Rare themes have very small support, so class-level estimates are unstable.
- Human-approved labels are the target, not an objective ground truth for all possible incidents.
- The model is an exploratory triage aid only. A qualified reviewer must verify source evidence and make every risk classification/control decision.
- Risk-to-control mappings in the broader capstone are design hypotheses, not proof that a control was absent or ineffective in any incident.

## Important result reconciliation before submission

This clean reference implementation was executed against the included 270-record CSV. With seed 640 and the dependency environment used for the check, it produced Linear SVM accuracy 0.5793 and macro-F1 0.3952; Logistic Regression accuracy 0.5770 and macro-F1 0.3905. These are close to, but do **not** exactly reproduce, the values currently reported in the presentation (Linear SVM accuracy 0.5822, macro-F1 0.3985; Logistic Regression accuracy 0.5689, macro-F1 0.3897). Therefore, do not describe this code as the exact source of the presentation numbers until you reconcile the difference. Either identify and restore the original fold assignments / tuning configuration, or update the presentation and report from a single final run of this repository. Never change code or outputs simply to force agreement.

## Reproducibility note

The random seed defaults to `640`. Scikit-learn and dependency versions can affect exact numeric results. Run the script and compare its output to the reported capstone metrics before claiming exact reproduction. If metrics differ, document the software versions, seed and methodology used; do not manually edit outputs to force a match.

## Citation

Dataset: GenAI & Agentic AI Security Incidents v2.0.0. Zenodo. https://zenodo.org/records/20248676

This repository supports an academic capstone project. Cite the original dataset and relevant methods literature in any downstream use.
