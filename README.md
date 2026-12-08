# SMRA Class 4 · Exploratory data analysis and Cox PH regression

| Part | Who | Folder |
|---|---|---|
| **Lab** (together in class) | lecturer + everybody | `1_Lab/` |
| **Exercise** (in class, on your own) | everybody | `2_Exercise/exercise.ipynb` |
| **Assignment 3** (homework, 8 points) | everybody, own dataset | `3_Assignment/assignment.ipynb` |

## Lab notebooks

| Notebook | Content |
|---|---|
| `00_Choose_your_dataset.ipynb` | **First:** browse the course datasets (incl. the SMRA Data Explorer) and choose yours in Moodle |
| `01_Data_quality.ipynb` | **Then**, on real hard-drive data (`LAB-HDFAIL`): a checklist of questions to the data (table, time, operation, amount of data) - one section and one figure per question |
| `02_Survival_EDA.ipynb` | target and features, hypotheses; A the target alone (Kaplan-Meier, hazard over age, Weibull & co.); B the features without the target (one feature, feature vs. feature); C the features against the target (one feature, subgroups) |
| `03_Cox_model.ipynb` | split first, penalizer, warnings, selection, PH assumption, interpretation, prediction, use for maintenance |
| `helpers.py` | helper functions of the lab notebooks (data loading, plots, hierarchy view) |

## Start

Open the repository in a **GitHub Codespace** (environment installs automatically), open a notebook
and select the kernel `.venv`.

## Submission

Set `DATASET_ID` in the assignment notebook to your dataset from the Moodle choice, run
*Restart & Run All*, then commit and push. The last push before the due date counts.
