# Design decisions


This log records the rationale for consequential changes. The 2017 Spark ingestion and cohort checks passed. The model comparison, allocation backtest, and operational design below describe the next stages.

## Define the decision around a portfolio of eligible loans

A credit manager needs to decide which whole loans to fund with limited capital and how much additional contribution a higher delinquency limit would buy. The prototype reselects loans from a historical pool of funded mortgages purchased or guaranteed by Freddie Mac. We observe how those loans performed after the decision date. This population supports comparison within a previously underwritten pool. Evaluating access to credit for rejected applicants or transferring the policy to vehicle leasing requires additional evidence from those populations. [Freddie Mac dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)

Keep eligibility and allocation distinct in the business process. Underwriting establishes which requests qualify. The optimizer selects a combination of eligible loans using the available budget, risk capacity, and proposed economics. A qualified request can remain pending when another portfolio uses the available capital more effectively.

## Use Spark for the loan-month transformation

The three proposed vintages contain 6,966,038 monthly performance records and 150,000 origination rows before cohort filters. July 2026 Release 47 defines the positional schema for the headerless files. A dedicated reader in `src/credit_portfolio_allocation/ingestion.py` makes that mapping reusable and gives us one place to validate source layout changes. Keep the notebook focused on experiment configuration, visible data checks, and interpretation. Use Spark for joins and loan-month aggregation, then score the smaller loan-level table with local Python models. [Freddie Mac Release 47 disclosure changes](https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf)

The 2017 sample gives ingestion a known reference of 50,000 origination rows and 2,837,053 performance rows. Full loan-month keys and date coverage were independently audited for the 2017, 2019, and 2022 archives. The size of the performance data justifies using Spark for the transformation. Any speed claim requires a measured comparison.

## Align the cohorts to the decision date

Use first reporting month as the observable decision anchor. Start with loans whose first reporting month falls within their vintage year. Some 2017-vintage loans first appear in 2020, so vintage alone would let later outcomes enter the training period. Train on 2017, develop on 2019, and test on 2022. Scheduled follow-up for the restricted 2017 cohort ends by December 2018, and follow-up for the restricted 2019 cohort ends by December 2020.

## Start with a 12-month, 60-days-past-due outcome

Freddie Mac reports 30–59, 60–89, and 90–119 days past due as separate monthly buckets. The proposed 60+ threshold captures arrears that progress beyond the first reported delinquency bucket while still recording them earlier than a 90+ threshold. The 12-month horizon aligns the risk measure with the contribution estimate used in the allocation. Both are project choices. Before freezing the target, compare 30+, 60+, and 90+ event counts in development data and confirm which threshold reflects the stakeholder's risk objective. A borrower who reaches 60 days past due can later cure, so downstream event costs need independent assumptions. [Freddie Mac general user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

The 2017 development audit found 1,528 observed 30+ events, 335 observed 60+ events, and 182 observed 90+ events among 45,314 known outcomes. Keep 60+ as the primary benchmark and retain 30+ and 90+ for sensitivity checks. The small event count makes calibration and how we report uncertainty consequential.

## Preserve disclosed feature values and the candidate pool

Decode the field-specific FICO, debt-to-income, and loan-to-value placeholders to null and preserve other numeric values. The development audit found 1,704 missing debt-to-income values in 2017 and 31 in 2019, and a maximum original loan-to-value of 194% in 2017. Freddie Mac specifies separate loan-to-value ranges for eligible refinance cases. Fit imputation and scaling on the training cohort during model development. Export the compact loan-level tables as local CSV files with an explicit feature list and the outcome kept as a separate column. Retain candidates with unresolved follow-up so the allocation pool reflects information available at the decision date.

## Compare models on the decision they support

Use the credit-score-limit policy as the simple business benchmark. Keep Random Forest as the course-covered classifier, calibrated linear SVM as the outside-course comparison, and histogram-based gradient boosting as the portfolio challenger. The lab used Random Forest, and the course covers gradient boosting as a family. This supports the required same-category academic comparison while allowing a separate portfolio candidate.

Use the same decision-time feature information, cohorts, and allocation assumptions. Boosting is a strong candidate for interactions among credit score, debt-to-income, and loan-to-value, while a linear SVM tests the value of a simpler decision boundary. Select the operational model using probability calibration and allocation results alongside ranking quality. A sequence model would become a better-motivated experiment for a later servicing decision with pre-decision payment histories. [Tabular modeling benchmark](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html)

## Explore risk features before fitting

Use the 2017 training cohort to inspect feature distributions and the relationship between each feature and observed delinquency. Keep all eligible cases in the distribution summaries and use known outcomes for event rates. Show support and event counts in quantile groups and for unavailable values. The FICO gradient supports a score-limit benchmark. Differences in observed event rates for disclosed and unavailable DTI justify testing an indicator, with coverage checked again during development. The observed ranges support preserving recorded LTV and considering feature scaling when fitting a linear SVM.

## Establish baselines before calibrating

Fit the FICO benchmark in five training quantile limits to make the business rule inspectable and keep support in each limit. Use the overall 2017 event rate as a fallback for missing scores. Fit the Random Forest on the five decision-time features with median imputation and missingness indicators learned during training. Use 200 trees and require 25 observations per leaf as reproducible starting settings. The minimum leaf size pools more observations into each local estimate.

Compare the baselines on January–June 2019 and reserve July–December 2019 for calibration. These are disjoint loan cohorts within a retrospective development exercise. Keep 2022 for evaluation after model and policy choices are frozen. Use average precision to assess ranking and Brier score and mean predicted risk to assess probability accuracy.

## Use scenario contribution and a portfolio-level cap

Expected contribution combines the margin before the event with the probability-weighted incremental cost if delinquency occurs. The structure follows expected-value reasoning and is consistent with profit-based credit scoring research. The cost of reaching 60 days past due is a scenario input. Stress funding margins and event costs before drawing a policy recommendation. [Verbraken et al., profit-based credit scoring](https://doi.org/10.1016/j.ejor.2014.04.001)

Select whole loans to maximize contribution under a cash budget and an exposure-weighted portfolio cap. A higher-risk loan can be feasible alongside lower-risk loans. Sweep the cap while holding the candidate pool, budget, economics, and scores fixed. Report the best contribution at each limit, how the funded mix changes, and the subsequently observed outcomes. Compare the optimizer with a greedy policy using the same inputs to isolate the value of optimization.

## Bring the active book and application queue into production planning

The first backtest treats each monthly pool as a separate historical allocation. The production design carries forward outstanding loans, existing arrears, repayments, exits, and approved commitments. Treasury supplies the funding available after existing commitments and cash needs. Credit Risk supplies the portfolio capacity, including expected deterioration in the active book and borrower or segment concentration limits. Monitor both arrears dollars and percentages because funding additional lower-risk loans can lower the percentage while delinquent dollars rise. [Basel credit risk management principles](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/cri/10) · [Basel liquidity risk principles](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/lqy/10)

Use a daily decision queue for the operational design. New eligible requests join pending requests that are still valid. Authorized reviewers approve the recommendation, defer within the response window, or decline. Approved requests reserve capacity until funding or expiry. Funding transfers the exposure from reserved to active. Evaluation at this cadence requires application timestamps, status history, commitments, and disbursements.

## Organize notebook cells around one operation

Keep one notebook for the submission. Put each section heading and subheading in a standalone Markdown cell, followed by a separate cell for explanatory prose where needed. Within a section, give each operation a focused cell. For example, resolve and validate the repository root together, define experiment settings in the next cell, and configure local Java separately from starting Spark. Use blank lines between distinct statements and keep each output near the calculation it explains.

## Review at each milestone

Before each commit, review this log and the methodology against the code and available outputs. Record any material decision change, its evidence, and its effect on later stages. Replace planned checks with verified results as they become available.
