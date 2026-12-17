# Credit Allocation Risk Optimizer

[![Tests](https://github.com/dancmartin11/credit-allocation-risk-optimizer/actions/workflows/tests.yml/badge.svg)](https://github.com/dancmartin11/credit-allocation-risk-optimizer/actions/workflows/tests.yml)

| At a glance | |
| --- | --- |
| **Question** | Which mortgages should a lender fund each month under a fixed budget and a cap on projected delinquency? |
| **Data** | Freddie Mac Single-Family Loan-Level annual samples for 2017, 2019 and 2022 (downloaded locally, not redistributed) |
| **Method** | PySpark cohorts, FICO benchmark against Random Forest and Linear SVM risk scores, SciPy mixed-integer allocation, 12 monthly decisions replayed on held-out 2022 loans |
| **Result** | USD 10.99 million expected contribution, about USD 2.90 million more than risk-capped greedy, within budget and cap every month |
| **Status** | Academic study complete (December 2026). Decision support only, not an automated credit approval system |

This project tests how a lender can choose whole mortgages under a fixed funding budget and a cap on projected delinquency. It uses Freddie Mac loan histories to estimate the probability of reaching 60 or more days past due within 12 months and replays 12 monthly allocation decisions on the held-out 2022 sample.

PySpark joins origination and servicing records and builds one row per eligible loan. The notebook compares a FICO score-band benchmark, a Random Forest, and a Linear SVM, then uses SciPy mixed-integer optimization to select loans. It measures how the funded portfolio changes when the risk cap, risk model, or cost assumptions change.

## Results

At the 4.5% projected delinquency cap and a USD 200 million budget per month, the optimizer delivered **USD 10.99 million in expected contribution**, about **USD 2.90 million more than risk-capped greedy** under the same assumptions. Both policies stayed within the budget and the cap in every month.

| Policy | Loans funded | Principal funded | Expected contribution | Projected delinquency | Observed delinquency | Months above cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Margin first | 7,786 | USD 2.109B | USD 2.98M | 13.11% | 1.80% | 11 |
| Risk-capped greedy | 5,184 | USD 1.415B | USD 8.08M | 4.45% | 0.44% | 0 |
| Whole-loan optimizer | 5,196 | USD 1.520B | USD 10.99M | 4.46% | 0.31% | 0 |

Projected delinquency is weighted by funded principal. Observed delinquency uses funded principal with a known outcome, which covered 99.64% of the optimizer's allocation. Contribution is a one-year scenario estimate based on opening balances and assumed costs.

The Linear SVM led the ranking on the development split and in 2022, where its average precision was 0.0311. Its mean calibrated probability was 8.21% against 1.22% observed across labeled test loans. The notebook recommends a shadow pilot with Credit Risk and Treasury to validate probabilities on recent applications while continuing the existing approval process. The evidence comes from previously originated mortgages that Freddie Mac acquired or guaranteed. Evaluating access to credit would require records for declined and withdrawn applications.

## Reproduce the notebook

Use Python 3.12 and JDK 17 or 21. Download the Freddie Mac annual standard samples and place `sample_2017.zip`, `sample_2019.zip`, and `sample_2022.zip` in `data/raw/`. See the [data instructions](data/README.md).

Run the following commands from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[notebooks]'
.\.venv\Scripts\python.exe -m ipykernel install --user --name credit-allocation-risk-optimizer --display-name "Python (Credit Allocation Risk Optimizer)"
```

On macOS or Linux, use `python3.12 -m venv .venv` to create the environment and `.venv/bin/python` for the two install commands.

Make Java available to the notebook kernel through `JAVA_HOME` or `PATH`. If your editor inherits a different Java installation, put the absolute path to the JDK root on a single line in `.venv/java-home.txt`. The notebook reads that file before starting Spark. On Windows, the path should point to the folder containing `bin\java.exe`.

Open the [Credit Portfolio Allocation notebook](notebooks/01_credit_portfolio_allocation.ipynb) from the repository, select the project kernel, and run all cells in order. The notebook extracts the input files into `data/interim/` and writes `cohort_2017.csv`, `cohort_2019.csv`, and `cohort_2022.csv` under `data/processed/`. Raw data and local outputs are excluded from Git. The notebook contains the metrics, policy replay, and sensitivity charts.

## Project documentation

- [Design decisions](docs/decisions.md) explains the choices behind the cohorts, models, allocation policies, and shadow pilot.
- [Methodology](docs/methodology.md) records the eligibility and outcome rules, model settings, contribution formula, and results.
