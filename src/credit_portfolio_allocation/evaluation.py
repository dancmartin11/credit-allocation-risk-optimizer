'''
Evaluate probability predictions against aligned loan outcomes.
'''

# Import required libraries
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def summarize_probability_predictions(*, outcomes: pd.Series, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    '''
    Summarize ranking and probability error on a shared set of loans.

    Args:
        outcomes: Known binary delinquency outcomes indexed by validation row.
        predictions: Model names mapped to probabilities on the same rows
            and in the same order.

    Returns:
        One metric row per model. Columns ending in pct use percentages.

    Raises:
        ValueError: If any prediction index differs from the outcome index.
    '''
    observed_pct = outcomes.mean() * 100
    rows = []

    for model_name, probabilities in predictions.items():
        # The metrics compare values by position, so verify the loan order first
        if not probabilities.index.equals(outcomes.index):
            raise ValueError(f'{model_name} predictions must align with the outcomes.')

        rows.append({
            'model': model_name,
            'average_precision': average_precision_score(outcomes, probabilities),
            'brier_score': brier_score_loss(outcomes, probabilities),
            'mean_predicted_pct': probabilities.mean() * 100,
            'observed_pct': observed_pct
            })

    return pd.DataFrame(rows).set_index('model')

def summarize_calibration(*, outcomes: pd.Series, probabilities: pd.Series, quantile_count: int | None = None) -> pd.DataFrame:
    '''
    Summarize predicted and observed delinquency by probability group.

    Args:
        outcomes: Known binary outcomes indexed by validation row.
        probabilities: Delinquency probabilities from 0 to 1 on the same rows.
        quantile_count: Target number of quantile groups. None groups by
            each distinct predicted probability.

    Returns:
        Group means in percent, loan counts, and event counts.

    Raises:
        ValueError: If the inputs are empty, misaligned, or out of range.
    '''
    if not probabilities.index.equals(outcomes.index):
        raise ValueError('Calibration probabilities must align with the outcomes.')

    if probabilities.empty or not probabilities.between(0, 1).fillna(False).all():
        raise ValueError('Calibration requires nonempty probabilities between 0 and 1.')

    if not outcomes.isin([0, 1]).all():
        raise ValueError('Calibration requires known binary outcomes.')

    probability_group = probabilities

    # Quantiles give continuous scores similar support per group
    if quantile_count is not None and probabilities.nunique() > 1:
        probability_group = pd.qcut(probabilities, q = quantile_count, duplicates = 'drop')

    df_scores = pd.DataFrame({
        'predicted_pct': probabilities.mul(100),
        'event': outcomes
        })

    df_groups = df_scores.groupby(probability_group, observed = True).agg(
        predicted_pct = ('predicted_pct', 'mean'),
        loans = ('event', 'size'),
        events = ('event', 'sum')
        ).reset_index(drop = True)
    
    df_groups['observed_pct'] = df_groups['events'].div(df_groups['loans']).mul(100)

    return df_groups