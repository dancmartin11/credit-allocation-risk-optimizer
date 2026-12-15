# Methodology

## Decision and data

The Credit Allocation Risk Optimizer compares how a fixed budget can be allocated across whole, eligible mortgages while controlling 12-month delinquency risk. The first release is a historical backtest. Its evidence applies to loans that were funded and subsequently purchased or guaranteed by Freddie Mac.

Join the annual standard sample's origination row to its monthly performance records using the disclosed loan identifier. The first reporting month is the observable decision anchor. Reporting begins with Freddie Mac acquisition, so the anchor measures a simulated acquisition-time decision. [Freddie Mac dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [General user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

| Vintage | Role | Origination rows | Performance rows | First reported within vintage year |
| --- | --- | ---: | ---: | ---: |
| 2017 | Train | 50,000 | 2,837,053 | 45,399 |
| 2019 | Development | 50,000 | 1,977,122 | 45,380 |
| 2022 | Held-out test | 50,000 | 2,151,863 | 45,801 |

These are source-audit counts before applying eligibility and outcome rules. The three archives had matching origination and performance identifiers within each vintage, unique loan-month keys, and valid reporting months. The 2017 archive also passed the PySpark ingestion and cohort checks. See [data provenance](../data/README.md) for obtaining the archives.

## Candidate pool and decision-time inputs

For a monthly run, start with loans whose first reporting month falls in that month and within their vintage year. Apply the proposed eligibility checks at the anchor, including positive outstanding principal, an interpretable servicing status below 60 days past due, and an active loan at the anchor. The 2017 filter excludes 29 loans with a recorded exit at the anchor, leaving 45,370 candidates. Use each candidate once. Preserve later servicing records for outcome construction. Assess label availability separately so gaps or exits observed later cannot influence which candidates a simulated decision was allowed to see.

| Input | Planned use |
| --- | --- |
| Classic FICO score | Origination credit profile |
| Original debt-to-income ratio | Debt burden relative to income |
| Original loan-to-value ratio | Original loan size relative to collateral value |
| Original unpaid principal balance | Original loan size as a risk feature |
| Original interest rate | Contract pricing as a risk feature and input to the contribution scenario |
| Outstanding principal at the decision month | Proposed funding amount in dollars and weight in the portfolio risk cap |
| First-payment month and report month | Timing checks, decision anchor, and outcome window |
| Subsequent delinquency and zero-balance codes | Outcome and follow-up classification |

Read headerless Release 47 files with explicit positional schemas in PySpark. Preserve disclosed status codes as strings and convert documented missing-value sentinels before fitting. Audit missingness and feature distributions using development data. Use training data to fit any imputation, scaling, or feature transformations. [Freddie Mac Release 47 disclosure changes](https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf)

## Outcome and point-in-time split

The proposed target is whether a loan has at least one monthly report at 60 or more days past due in the **12 months after** the decision month. Under the proposed rule, the decision month is excluded and month 12 is included. Numeric status `02` means 60–89 days past due and higher numeric codes indicate greater delinquency. Treat `RA` (real estate owned acquisition) and unavailable statuses as unknown monthly evidence. A qualifying numeric report through the first recorded exit still establishes a positive outcome. [Freddie Mac delinquency status definitions](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

- A qualifying report establishes a positive outcome, including a loan that later cures.
- A fully observed window with no qualifying report supports a negative outcome.
- A voluntary payoff ends exposure. Under the proposed rule, a loan with verified follow-up through payoff and no prior qualifying event can be classified as negative. Report early payoffs separately for interpretation.
- A missing report, unavailable status, or unexplained termination that prevents us from ruling out an event produces an unknown outcome. Report the count and reason. Track outcome coverage for each selected portfolio and assess how unknown outcomes could affect the observed risk estimate.

Compare 30+, 60+, and 90+ on development cohorts before locking the target. Keep the 12-month horizon consistent when comparing the thresholds so the event definition is the variable that changes. For example, a loan with a December 2017 decision month has a January–December 2018 outcome window. Allow scheduled training follow-up to close before validation begins and scheduled development follow-up to close before testing starts.

The 2017 audit found 45,314 known outcomes among 45,370 eligible loans. With the same candidate set and horizon, there were 1,528 observed 30+ events (3.372%), 335 observed 60+ events (0.739%), and 182 observed 90+ events (0.402%). The 30+ variant can include persistent arrears in loans already in the 30–59 bucket at the decision date.

Spark matched the independent audit for the 60+ target: 335 positives, 42,776 negatives with complete follow-up, 2,203 negatives with verified voluntary payoff, and 56 unknowns. A synthetic Spark fixture also verified the decision-month cutoff, month 12 inclusion, payoff with and without gaps, and the treatment of reports after a recorded exit.

## Risk estimates and model evaluation

Fit credit-score-band rates on training data for the business benchmark, with a documented fallback for sparse bands. Fit Random Forest, linear SVM, and histogram-based gradient boosting with the same decision-time feature information. Fit preprocessing and base models on the training cohort. Use disjoint development data for choices that require tuning and for fitting probability calibration. An SVM margin is converted to a probability using calibration fitted independently of base-model training. Complete model, calibration, and policy selection before scoring the 2022 holdout. [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)

Report average precision alongside event prevalence, Brier score, and a calibration plot. In funded portfolios, also compare principal-weighted predicted and observed delinquency. Document the support for any subgroup or period comparison so sparse groups are visible. Show global drivers and a representative loan-level explanation so the credit manager can distinguish the model's estimate from the optimizer's selection criteria.

## Contribution and whole-loan allocation

All dollar amounts use the same currency, decision date, and 12-month horizon. Let $a_i$ be exposure at the decision date, $p_i$ the estimated probability of the delinquency event, $m_i$ the contribution before the incremental event cost, and $c_i$ the assumed incremental cost in dollars if that event occurs. Estimate $m_i$ from interest income less scenario funding and routine servicing costs. Document assumptions about balances, payoff, and cash timing, and keep those costs distinct from $c_i$.

$$
\operatorname{E}[\text{contribution}_i] = m_i - p_i c_i
$$

With USD 1,200 of pre-event contribution, a 4% event probability, and a USD 5,000 event-cost assumption, expected contribution is USD 1,000. These numbers illustrate the formula. The experiment will evaluate the recommendation across documented cost and margin scenarios. For an outcome-based backtest estimate, replace $p_i$ in the cost term with the observed event indicator and keep the same economic assumptions for all policies. [Profit-based consumer credit scoring](https://doi.org/10.1016/j.ejor.2014.04.001)

Let $x_i$ be 1 if loan $i$ is funded and 0 otherwise, $B$ the available budget, and $r$ the maximum projected principal-weighted delinquency rate. Solve:

$$
\max_{x_i \in \{0,1\}} \sum_i x_i(m_i-p_i c_i)
$$

$$
\sum_i x_i a_i \le B, \qquad
\sum_i x_i a_i p_i \le r \sum_i x_i a_i.
$$

A USD 200,000 allocation across equal USD 100,000 exposures at 1% and 3% predicted risk has a 2% projected rate. The numerator measures exposure linked to the delinquency event. The contribution calculation uses $c_i$ to measure dollars of incremental cost. For an empty allocation, report zero deployment and contribution and an undefined delinquency rate.

## Policy backtest and decision output

1. Compare the score-band, Random Forest, calibrated SVM, and boosting estimates with a fixed allocation method and common scenarios.
2. Hold the risk estimates, pool, budget, and economics fixed and compare the greedy rule with the whole-loan optimizer.
3. Re-solve at each cap. A looser cap expands the feasible set, so the maximized modeled contribution can increase or stay flat. The funded mix, number of loans, capital deployed, and subsequent observed outcomes can move differently.
4. Report count funded, capital deployed, utilization, forecast and outcome-based scenario contribution, projected and observed delinquency, and observed outcome coverage. Use a risk–return chart and strategy table to show the additional contribution gained from each cap change.
5. Verify the solver on a hand-calculated portfolio, including an infeasible large loan, a mixed-risk selection, and an empty allocation. Stress funding margin and delinquency cost before recommending a policy.

## Operational extension

Use a dated opening-book snapshot with outstanding balances, arrears, repayments, restructures, exits, and undisbursed commitments. An **already 60+ or reaches 60+ over the next 12 months** measure includes currently delinquent balances once and adds the modeled risk of new events among the rest of the active book. Include the proposed new loans and report overdue balances and concentration alongside the combined rate. Apply an absolute exposure or loss limit where the business specifies one so adding lower-risk volume cannot hide increasing delinquent dollars. [Basel credit risk management](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/cri/10)

Compute available disbursement capacity from cash, expected collections, committed funding, scheduled outflows, existing commitments, and the minimum cash buffer. Apply the remaining annual origination budget as an additional constraint and test more conservative collection and funding scenarios. For example, an USD 8 million opening book with USD 150,000 of delinquency-event exposure and USD 2 million of new funding has a USD 200,000 combined limit at a 2% cap if all USD 2 million is deployed. The proposed new loans can therefore consume up to USD 50,000 of projected exposure under that scenario. [Basel liquidity risk management](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/lqy/10)

Register applications when they arrive. Requests enter the decision queue after documentation and eligibility checks. Each daily run sees newly ready and still-valid pending requests, the latest book snapshot, and current Treasury capacity. Approved offers reserve capacity until disbursement, cancellation, or expiry. Funded requests move to the active book and the reservation is settled once. Store the decision timestamp, application version, model and policy version, reason, and reviewer or override for audit. Hold or decline decisions follow the applicable response window and review policy.

The Freddie Mac prototype supplies monthly mortgage histories for historical allocation. An operating vehicle-lease system would validate its own risk model, costs, and decisions using timestamped applicant, underwriting, servicing, collections, funding, and disbursement records. Begin with historical replay or scoring alongside existing decisions, and assess model drift, subgroup outcomes where coverage supports measurement, and portfolio performance before using recommendations to influence approvals.
