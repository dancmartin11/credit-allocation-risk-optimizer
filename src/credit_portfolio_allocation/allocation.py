'''
Estimate contribution and allocate whole loans within monthly limits.
'''

# Import required libraries
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def prepare_allocation_inputs(df_loans: pd.DataFrame, *, probabilities: pd.Series, funding_rate: float, servicing_rate: float, event_cost_rate: float) -> pd.DataFrame:
    '''
    Build one-year contribution scenarios from rates expressed as decimals.
    
    Args:
        df_loans: DataFrame containing loan information.
        probabilities: Series containing delinquency probabilities.
        funding_rate: Annual funding rate.
        servicing_rate: Annual servicing rate.
        event_cost_rate: Annual event cost rate.
    Returns:
        DataFrame containing allocation inputs.
    '''

    # Check if the portfolio probabilities align with the candidate loans
    exposure = df_loans['decision_exposure_usd']
    if not exposure.gt(0).fillna(False).all():
        raise ValueError('Every candidate must have positive anchor exposure.')
    if not probabilities.between(0, 1).fillna(False).all():
        raise ValueError('Every candidate needs a delinquency probability from 0 to 1.')
    if df_loans['original_interest_rate_pct'].isna().any():
        raise ValueError('Every candidate needs a disclosed interest rate for this scenario.')

    # Calculate the margin rate
    margin_rate = df_loans['original_interest_rate_pct'].div(100) - funding_rate - servicing_rate
    df_inputs = df_loans.assign(
        predicted_probability = probabilities,
        pre_event_contribution_usd = exposure.mul(margin_rate),
        event_cost_usd = exposure.mul(event_cost_rate),
        expected_contribution_usd = exposure.mul(margin_rate - probabilities * event_cost_rate)
        )
     
    return df_inputs


def allocate_greedy(exposure: np.ndarray, value: np.ndarray, risk_excess: np.ndarray, *, budget_usd: float, enforce_risk: bool) -> np.ndarray:
    '''
    Fund positive-value loans in descending value per dollar when feasible.
    
    Args:
        exposure: Array containing loan exposure.
        value: Array containing loan value.
        risk_excess: Array containing loan risk excess.
        budget_usd: Budget in USD.
        enforce_risk: Whether to enforce risk.
    Returns:
        Array containing selected loans.
    '''
    selected = np.zeros(len(exposure), dtype = bool)
    spent_usd = 0.0
    total_risk_excess = 0.0

    for position in np.argsort(-value / exposure, kind = 'stable'):
        if value[position] <= 0:
            break

        proposed_spend = spent_usd + exposure[position]
        proposed_risk = total_risk_excess + risk_excess[position]

        if proposed_spend <= budget_usd and (not enforce_risk or proposed_risk <= 0):
            selected[position] = True
            spent_usd = proposed_spend
            total_risk_excess = proposed_risk

    return selected


def optimize_whole_loans(exposure: np.ndarray, expected_value: np.ndarray, risk_excess: np.ndarray, *, budget_usd: float, time_limit_seconds: float, relative_gap: float) -> tuple[np.ndarray, str, float]:
    '''
    Maximize scenario contribution and return the selection and solver audit.
    
    Args:
        exposure: Array containing loan exposure.
        expected_value: Array containing loan expected value.
        risk_excess: Array containing loan risk excess.
        budget_usd: Budget in USD.
        time_limit_seconds: Time limit in seconds.
        relative_gap: Relative gap.
    Returns:
        Tuple containing selected loans, solver status and gap.
    '''
    # Check the fallback greedy selection for feasibility
    fallback = allocate_greedy(exposure, expected_value, risk_excess, budget_usd = budget_usd, enforce_risk = True)
    scale = 1_000_000
    result = milp(
        # Minimize the negative expected value
        c = -expected_value / scale,
        integrality = np.ones(len(exposure), dtype = int),
        bounds = Bounds(0, 1),
        constraints = LinearConstraint(np.vstack((exposure, risk_excess)) / scale, [-np.inf, -np.inf], [budget_usd / scale, 0],),
        options = {'time_limit': time_limit_seconds, 'mip_rel_gap': relative_gap}
        )
    # Use the fallback greedy selection as the initial candidate
    selected = fallback
    # Set the status to the fallback greedy selection
    status = 'Greedy fallback'

    # If the solver found a feasible solution, use it
    if result.x is not None:
        candidate = result.x > 0.5
        candidate_value = expected_value[candidate].sum()
        # Recheck the rounded binary portfolio in unscaled dollars.
        if exposure[candidate].sum() <= budget_usd + 0.01 and risk_excess[candidate].sum() <= 0.01 and candidate_value >= expected_value[fallback].sum() - 0.01:
            selected = candidate
            status = 'Within solver tolerance' if result.status == 0 else 'Feasible incumbent'

    dual_bound = getattr(result, 'mip_dual_bound', None)
    contribution = expected_value[selected].sum()
    gap = float('nan')
    if dual_bound is not None and np.isfinite(dual_bound) and contribution > 0:
        gap = max(0.0, (-dual_bound * scale - contribution) / contribution)

    return selected, status, gap


def replay_monthly_portfolios(df_scored: pd.DataFrame, *, budget_usd: float, cap: float, policies: tuple[str, ...], time_limit_seconds: float, relative_gap: float) -> pd.DataFrame:
    '''
    Replay monthly candidate pools and record dollar and outcome totals.
    
    Args:
        df_scored: DataFrame containing scored loans.
        budget_usd: Budget in USD.
        cap: Risk cap.
        policies: List of policies to replay.
        time_limit_seconds: Time limit in seconds.
        relative_gap: Relative gap.
    Returns:
        DataFrame containing replayed portfolios.
    '''
    rows = []

    for month, df_month in df_scored.groupby('decision_month', sort = True):
        # The source order is stable by month and loan ID, including when scores tie
        exposure = df_month['decision_exposure_usd'].to_numpy()
        probability = df_month['predicted_probability'].to_numpy()
        expected = df_month['expected_contribution_usd'].to_numpy()
        pre_event = df_month['pre_event_contribution_usd'].to_numpy()
        risk_excess = exposure * (probability - cap)

        for policy in policies:
            status = 'Heuristic'
            gap = float('nan')

            if policy == 'Margin first':
                selected = allocate_greedy(exposure, pre_event, risk_excess, budget_usd = budget_usd, enforce_risk = False)
            elif policy == 'Risk-capped greedy':
                selected = allocate_greedy(exposure, expected, risk_excess, budget_usd = budget_usd, enforce_risk = True)
            elif policy == 'Whole-loan optimizer':
                selected, status, gap = optimize_whole_loans(exposure, expected, risk_excess, budget_usd = budget_usd, time_limit_seconds = time_limit_seconds, relative_gap = relative_gap)
            else:
                raise ValueError(f'Unknown allocation policy: {policy}')

            df_funded = df_month.loc[selected]
            # Filter the funded loans for known delinquencies
            df_known = df_funded.loc[df_funded['delinquency_label'].notna()]
            # Calculate the deployed exposure
            deployed = float(exposure[selected].sum())
            # Calculate the predicted exposure
            predicted_exposure = float((exposure[selected] * probability[selected]).sum())
            # Get the observed delinquency labels
            observed = df_known['delinquency_label']
            rows.append({
                'decision_month': month,
                'policy': policy,
                'risk_cap': cap,
                'budget_usd': budget_usd,
                'funded_loans': int(selected.sum()),
                'known_funded_loans': len(df_known),
                'deployed_usd': deployed,
                'known_funded_usd': df_known['decision_exposure_usd'].sum(),
                'predicted_event_exposure_usd': predicted_exposure,
                'observed_event_exposure_usd': df_known['decision_exposure_usd'].mul(observed).sum(),
                'expected_contribution_usd': expected[selected].sum(),
                'observed_scenario_contribution_usd': (df_known['pre_event_contribution_usd'] - df_known['event_cost_usd'].mul(observed)).sum(),
                'budget_breach': deployed > budget_usd + 0.01,
                'cap_breach': predicted_exposure - cap * deployed > 0.01,
                'solver_status': status,
                'solver_relative_gap': gap,
                })

    return pd.DataFrame(rows)


def summarize_portfolios(df_monthly: pd.DataFrame, *, group_by: list[str]) -> pd.DataFrame:
    '''
    Aggregate dollar-weighted risks, utilization and outcome coverage.
    
    Args:
        df_monthly: DataFrame containing monthly portfolios.
        group_by: List of columns to group by.
    Returns:
        DataFrame containing summarized portfolios.
    '''
    # Aggregate the monthly portfolios
    df_summary = df_monthly.groupby(group_by, sort = False, as_index = False).agg(
        funded_loans = ('funded_loans', 'sum'),
        known_funded_loans = ('known_funded_loans', 'sum'),
        budget_usd = ('budget_usd', 'sum'),
        deployed_usd = ('deployed_usd', 'sum'),
        known_funded_usd = ('known_funded_usd', 'sum'),
        predicted_event_exposure_usd = ('predicted_event_exposure_usd', 'sum'),
        observed_event_exposure_usd = ('observed_event_exposure_usd', 'sum'),
        expected_contribution_usd = ('expected_contribution_usd', 'sum'),
        observed_scenario_contribution_usd = ('observed_scenario_contribution_usd', 'sum'),
        budget_breach_months = ('budget_breach', 'sum'),
        cap_breach_months = ('cap_breach', 'sum'),
        max_solver_gap = ('solver_relative_gap', 'max')
        )
    
    # Calculate the utilization and projected risk
    deployed = df_summary['deployed_usd'].where(df_summary['deployed_usd'].gt(0))
    known = df_summary['known_funded_usd'].where(df_summary['known_funded_usd'].gt(0))
    df_summary['utilization'] = df_summary['deployed_usd'].div(df_summary['budget_usd'])
    df_summary['projected_risk'] = df_summary['predicted_event_exposure_usd'].div(deployed)
    # Calculate the observed risk known
    df_summary['observed_risk_known'] = df_summary['observed_event_exposure_usd'].div(known)
    # Calculate the outcome balance coverage
    df_summary['outcome_balance_coverage'] = df_summary['known_funded_usd'].div(deployed)

    return df_summary

