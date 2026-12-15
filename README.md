# Credit Allocation Risk Optimizer

---

This project evaluates how a lender can allocate a fixed budget across eligible mortgages while balancing expected portfolio contribution and delinquency risk.

The development notebook uses PySpark to audit Freddie Mac origination and monthly performance records and build loan-level tables. It explores the five decision-time risk features in the 2017 training cohort, then compares a credit-score-limit benchmark with a Random Forest on a chronological development split. See [data provenance](data/README.md), [design decisions](docs/decisions.md), and [methodology](docs/methodology.md).

## Run the development notebook

Use Python 3.12 and set `JAVA_HOME` to a JDK 17 or 21 installation. Place the 2017 and 2019 archives under `data/raw/` as described in the data instructions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[notebooks]'
.\.venv\Scripts\python.exe -m ipykernel install --user --name credit-allocation-risk-optimizer --display-name "Python (Credit Allocation Risk Optimizer)" --env JAVA_HOME $env:JAVA_HOME
```

Open [the notebook](notebooks/01_credit_portfolio_allocation.ipynb), select the project kernel, and run all cells. The project virtual environment can also run the notebook with a compatible JDK on `PATH` or through `JAVA_HOME`. If your editor inherits a different Java version, save the path to your JDK 17 or 21 in the local, Git-ignored `.venv/java-home.txt` file. For example, from PowerShell:

```powershell
$jdk = 'C:\path\to\your\jdk-21'
Set-Content -LiteralPath '.\.venv\java-home.txt' -Value $jdk -Encoding utf8
```

The notebook reads this setting before creating Spark on each fresh run. The notebook produces `data/processed/cohort_2017.csv` and `data/processed/cohort_2019.csv`.

The baseline comparison uses January–June 2019. The second half of 2019 is reserved for calibration and 2022 is reserved for final evaluation. Model comparison and portfolio allocation are in development.
