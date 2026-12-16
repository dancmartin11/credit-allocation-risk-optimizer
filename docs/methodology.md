# Methodology

## Historical decision and source data

The replay asks which previously originated mortgages a lender would select at each month's first reports under a fixed funding budget and a cap on projected 12-month delinquency. First report is the observable acquisition-time anchor. The opening unpaid principal balance supplies the proposed funding amount. PySpark reads the headerless Release 47 annual standard samples and joins origination and performance records by loan identifier. [Freddie Mac dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [General user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

| Vintage | Origination rows | Performance rows | Eligible loans | Known outcomes | 60+ events | Known-outcome event rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2017 | 50,000 | 2,837,053 | 45,370 | 45,314 | 335 | 0.74% |
| 2019 | 50,000 | 1,977,122 | 45,355 | 45,277 | 1,494 | 3.30% |
| 2022 | 50,000 | 2,151,863 | 45,748 | 45,597 | 556 | 1.22% |

The source audit found unique loan-month keys, valid reporting months, and matching origination and performance identifiers within each vintage. The cohort exports store one row per eligible loan, sorted by decision month and loan ID. See the [data instructions](../data/README.md) and [cohort test](../tests/test_cohorts.py).

## Eligibility, follow-up, and features

A candidate must first appear within its vintage year, have a positive opening balance, have no recorded zero-balance exit at that report, and have a reported delinquency status of `00` or `01` (current or 30–59 days past due). Each eligible loan enters the replay in its first reporting month.

Follow-up begins in the next calendar month and includes month 12. Use reports through the first recorded exit. A numeric status of `02` or higher establishes the 60+ event even if a loan later cures or another month is missing. Twelve numeric months below the threshold establish a non-event. A verified voluntary payoff (zero-balance code `01`) with numeric coverage through the payoff month also supports a non-event. Histories that establish neither outcome remain unlabeled. Codes such as `RA` and unavailable statuses do not provide numeric evidence of delinquency. The 2017, 2019, and 2022 cohorts contained 56, 78, and 151 unresolved outcomes, respectively. [Freddie Mac delinquency status definitions](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

The five origination features are Classic FICO, debt-to-income ratio (DTI), loan-to-value ratio (LTV), original unpaid principal balance, and contract interest rate. Decode FICO `9999` and DTI/LTV `999` to missing values. Keep other disclosed numeric values and retain percentage-point units in the feature tables. Use the first-report balance for allocation and reporting dates and servicing codes for eligibility and labels.

Training exploration uses all eligible 2017 loans for feature distributions and known outcomes for event rates. Quantile groups preserve ties, with a separate group for unavailable values. The lowest FICO band had a 1.98% observed event rate and the highest band had a 0.27% rate. DTI was unavailable for a group with 1.65% observed delinquency, compared with 0.70% where it was available. These are unadjusted comparisons.

## Model development and held-out evaluation

| Stage | Decision months | Known outcomes | Events | Role |
| --- | --- | ---: | ---: | --- |
| Training | January–December 2017 | 45,314 | 335 | Fit preprocessing and base models |
| Model selection | January–June 2019 | 20,067 | 326 | Compare rankings and select the primary score |
| Calibration | July–December 2019 | 25,210 | 1,168 | Fit one sigmoid mapping per base score |
| Held-out evaluation | January–December 2022 | 45,597 | 556 | Evaluate fixed risk estimates and replay the allocation policies |

These are retrospective splits by decision month. The scheduled 2017 follow-up closes by December 2018, and the 2019 follow-up closes by December 2020. The two 2019 subsets have disjoint loans and can have overlapping follow-up periods.

- **FICO score limits.** Define up to five bands from training FICO quantiles and use the observed training event rate in each band. Assign missing FICO the overall 2017 event rate.
- **Random Forest.** Fit median imputation with missingness indicators on the five training features, followed by a 200-tree classifier with 25 minimum observations per leaf and seed 0.
- **Linear SVM.** Fit median imputation with missingness indicators and standard scaling on the training features, then fit `LinearSVC` with `C=1.0` and `dual=False`. Use the signed margin for ranking. The SVM led model selection with average precision 0.03124 at a 1.62% event prevalence.
- **Calibration.** Standardize each model's one-dimensional base score and fit a separate logistic sigmoid on the calibration subset. Use the raw FICO and Random Forest probabilities and the signed SVM margin as inputs to their respective calibrators. Score every eligible 2022 loan and use the labeled subset for metrics. [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)

Average precision evaluates ranking against a rare-event baseline equal to the event rate. Brier score is mean squared probability error. Calibration charts compare the mean predicted rate with observed event frequency in groups. The observed 2022 event rate was 1.21938%.

| 2022 risk estimate | Average precision | Brier score | Mean predicted risk |
| --- | ---: | ---: | ---: |
| FICO score limits, calibrated | 0.02390 | 0.01357 | 4.96% |
| Random Forest, calibrated | 0.02855 | 0.01662 | 7.05% |
| Linear SVM, calibrated | 0.03107 | 0.01924 | 8.21% |
| Constant calibration rate | 0.01219 | 0.01321 | 4.63% |

The raw FICO and Random Forest estimates had Brier scores of 0.01199 and 0.01202 and mean predictions of 0.74% and 1.57%, respectively. Both had higher Brier error after recalibration. The higher event prevalence in the calibration vintage (4.63%) is relevant to interpreting the gap. The allocation replay keeps the SVM reference selected on the first half of 2019.

## Contribution and whole-loan allocation

For loan $i$, let $a_i$ be the opening principal, $r_i$ its contract interest rate as a decimal, and $p_i$ its estimated 12-month event probability. With annual funding rate $f$, annual servicing rate $s$, and incremental event cost rate $k$ as a fraction of principal, expected one-year contribution is $V_i$.

$$
m_i = a_i(r_i - f - s), \qquad c_i = a_i k, \qquad V_i = m_i - p_i c_i.
$$

The reference scenario assumes 3.5% funding cost, 0.25% servicing cost, and a 15% incremental event cost. It holds opening balances fixed throughout the year. Actual balance runoff, prepayment cash flows, recoveries, fees, funding commitments, and discounting are outside this approximation. For contribution using observed outcomes, substitute the observed 0/1 event for $p_i$ and sum over loans with known outcomes. [Verbraken et al., profit-based credit scoring](https://doi.org/10.1016/j.ejor.2014.04.001)

Choose binary funding decisions $x_i$ for each month's candidates. With a funding budget $B$ and projected delinquency cap $R$, solve

$$
\max_{x_i \in \{0,1\}} \sum_i x_i V_i
\qquad
\text{subject to} \qquad
\sum_i x_i a_i \le B, \qquad
\sum_i x_i a_i(p_i - R) \le 0.
$$

The reference budget is USD 200 million per month, with a 4.5% cap. The budget resets each month in the replay. Margin first sorts positive pre-event contribution per dollar and enforces the budget. Risk-capped greedy sorts positive expected contribution per dollar and accepts a loan when the running allocation stays within both limits. The whole-loan optimizer solves the binary problem with SciPy `milp`, a two-second limit per solve, and a 0.5% relative gap tolerance. It checks the returned selection against the constraints and the greedy objective in unscaled dollars, using a one-cent tolerance. The reference replay reported all 12 solutions within solver tolerance, with a maximum reported gap of 0.367%. [SciPy mixed-integer linear programming](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)

## Replay metrics and sensitivity

Annual summaries add monthly dollar totals before computing ratios.

| Metric | Calculation |
| --- | --- |
| Budget utilization | Funded principal divided by total available budget |
| Projected delinquency | Sum of predicted probability times funded principal, divided by all funded principal |
| Observed delinquency | Funded principal with a known event, divided by funded principal with a known outcome |
| Outcome coverage | Funded principal with a known outcome, divided by all funded principal |
| Expected contribution | Sum of scenario contribution using predicted probabilities across all funded loans |
| Contribution using observed outcomes | Sum of scenario contribution using event indicators among funded loans with known outcomes |

An empty allocation has zero deployment and contribution and undefined delinquency rates. The cap test checks each month's projected rate. At the reference cap, the optimizer funded 5,196 loans (USD 1.520B), used 63.31% of the total budget, and produced USD 10.99M expected contribution and USD 20.37M contribution using known outcomes. The risk-capped greedy policy returned USD 8.08M and USD 16.53M, respectively. Both stayed within the monthly limits. Margin first used 87.87% of the budget, generated USD 38.48M contribution using known outcomes, and crossed the projected cap in 11 months.

| Projected cap | Funded principal | Expected contribution | Observed delinquency |
| --- | ---: | ---: | ---: |
| 2.5% | USD 239.84M | USD 0.67M | 0.16% |
| 3.5% | USD 1,052.30M | USD 4.61M | 0.21% |
| 4.5% | USD 1,519.54M | USD 10.99M | 0.31% |
| 5.5% | USD 1,662.50M | USD 14.73M | 0.36% |
| 6.5% | USD 1,719.21M | USD 16.68M | 0.28% |

The cap sweep holds scores, monthly pools, budget, and economics fixed. The score sensitivity runs apply the same allocator and reference cap to all three calibrated models. Changing the probability estimate changes both modeled contribution and cap feasibility, so that comparison also reports funded principal and observed delinquency.

With the SVM and reference cap held fixed, expected contribution was USD 14.21M at a 10% event cost, USD 7.71M at a 20% event cost, and USD 4.12M when the funding rate rose to 4.0% with the reference 15% event cost.

## Shadow pilot and scope

The notebook proposes a monthly recommendation for Credit Risk and Treasury to review alongside existing approvals. A pilot would join dated application and underwriting records with servicing balances, delinquency, recoveries, and Treasury commitments. The dashboard would track deployment, modeled contribution, projected and observed delinquency, coverage, and cap sensitivity. Reviewers would have access to risk concentrations, exceptions, and the reasons for overrides.

Live decisions would need to account for active loans, outstanding commitments, cash availability, and risk already in the book. Revalidate calibration by period and segment before applying a live cap. Evaluating access to credit requires application records across funded, declined, and withdrawn cases. Estimating realized lender profit requires actual cash flows and costs.
