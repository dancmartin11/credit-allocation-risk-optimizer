# Design decisions

## Simulate allocation at first report

The historical sample contains mortgages that had already been originated and were later acquired or guaranteed by Freddie Mac. The first monthly report supplies a consistent date and outstanding principal for a simulated acquisition decision. Restricting each loan to a first report within its vintage year prevents late-reporting loans from introducing later periods into the earlier cohorts. Underwriting establishes eligibility. The allocation policy uses the budget and available risk capacity to choose which eligible loans to fund. [Freddie Mac dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)

## Use Spark for loan-month processing

The three annual archives contain 150,000 origination records and 6,966,038 monthly performance records before filtering. PySpark reads the headerless files with explicit Release 47 field positions, joins records by loan ID, and aggregates the histories into compact loan-level tables. Local Python handles model fitting and optimization after that reduction. The feature preparation preserves disclosed values, including original LTV above 100%, and decodes the documented FICO, DTI, and LTV missing-value sentinels. [Freddie Mac Release 47 disclosure changes](https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf)

## Set the target to 60 or more days past due within 12 months

The 2017 audit counted 1,528 events at 30+ days past due, 335 at 60+, and 182 at 90+ among 45,314 known outcomes. The 60+ threshold captures reported arrears beyond the first delinquency band while retaining more events than the 90+ threshold. Twelve months aligns the outcome with the one-year contribution scenario. A loan can cure after reaching 60+, so the event remains distinct from default and the associated cost stays a scenario input. [Freddie Mac general user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

Eligibility uses only the first report. The outcome uses the following 12 months, through the first recorded exit. Keep unresolved loans eligible for scoring and allocation because their future coverage would be unknown at decision time. Use known outcomes to fit and evaluate the risk models, and report principal coverage when comparing funded portfolios.

## Select the primary ranking on development data

The FICO benchmark gives the credit team a rule it can inspect and supplies context for evaluating the two classifiers. The Random Forest captures nonlinear relationships among the five origination features. The Linear SVM provides a second ranking based on a scaled linear margin. The base models were fit on 2017 loans, and the January to June 2019 comparison selected the SVM for the reference policy by average precision (0.03124 versus 0.02841 for Random Forest and 0.02574 for FICO).

## Fit calibration separately and check it on a later vintage

Each base score received its own sigmoid mapping fitted to July to December 2019 outcomes. The model selection and calibration subsets use disjoint 2019 decision months in a retrospective study. Both precede the 2022 evaluation. This design tests whether probability estimates transfer to a later portfolio. [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)

Observed prevalence was 4.63% in the calibration cohort and 1.22% in 2022. The SVM retained the strongest 2022 ranking, but its calibrated mean of 8.21% overstated average risk. The raw Random Forest averaged 1.57% and had a lower Brier score than its calibrated version. Keep the SVM as the benchmark ranking for this replay and compare it with the forest on recent, fully observed loans before relying on either probability forecast to enforce a live cap.

## Compare discrete loan policies under the same economics

Use outstanding principal at first report as the funding amount and risk weight. Estimate one-year contribution from interest income less funding, servicing, and the probability-weighted cost of delinquency. The budget is USD 200 million per month and the reference risk cap is 4.5% of funded principal. The cap is a portfolio constraint, so a higher-risk loan can be feasible when combined with lower-risk loans. Sweep the cap with scores and costs fixed, then vary the risk estimates or cost assumptions to see how each changes the selected portfolio. [Verbraken et al., profit-based credit scoring](https://doi.org/10.1016/j.ejor.2014.04.001)

Compare the mixed-integer allocator with a margin-first rule that uses a budget and a greedy rule that uses both the budget and the cap. Risk-capped greedy is also the solver fallback. The implementation rechecks selected loans against both limits in dollars and uses the greedy selection when the solver candidate fails the feasibility or objective check. Record the solver status and reported gap to show how closely the returned allocation approaches the bound.

## Start with a monthly shadow pilot

Credit Risk and Treasury would review a monthly recommendation alongside the current approval process. The proposed dashboard would show funded principal, budget utilization, expected contribution, projected and observed delinquency, outcome coverage, and the cap sweep. It would also surface commitments, exposure concentrations, solver exceptions, and overrides for review. Store the data cutoff, model version, calibration mapping, policy inputs, and review decision with each run.

A live policy would also need the active book, cash needs, available funding, and outstanding commitments. Record who reviewed or overrode a decision and why. Use current applicant and servicing data to evaluate coverage, probability error, and approval patterns across segments with sufficient authorized data. Assessing credit access requires observing declined and withdrawn applications as well as funded loans.
