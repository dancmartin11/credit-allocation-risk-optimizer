'''
Transparent credit score benchmark for delinquency prediction.
'''

# Import required libraries
import pandas as pd


def fit_score_limits(df_training: pd.DataFrame, *, limit_count: int) -> tuple[tuple[float, ...], pd.DataFrame, float]:
    '''
    Estimate 60+ delinquency rates in training-only FICO limits.

    Args:
        df_training: Historical training rows with FICO and known outcomes.
        limit_count: Target number of limits from training score quantiles.

    Returns:
        limit boundaries, observed limit counts and rates, and the overall
        training event rate used when a score or its limit rate is unavailable.

    Raises:
        ValueError: If fewer than two limits are requested or training has
            no usable score and outcome pairs.
    '''
    if limit_count < 2:
        raise ValueError('Use at least two score limits.')

    df_known = df_training.dropna(subset = ['delinquency_label'])
    known_scores = df_known['fico_score'].dropna()
    if known_scores.empty:
        raise ValueError('Score limits require training loans with a FICO score and outcome.')

    quantiles = [position / limit_count for position in range(1, limit_count)]
    cut_points = known_scores.quantile(quantiles).drop_duplicates().tolist()

    # Open-ended outer limits can score a future FICO outside the training range
    boundaries = (-float('inf'), *cut_points, float('inf'))
    score_limit = pd.cut(df_known['fico_score'], bins = boundaries, labels = False)
    
    df_limits = df_known.groupby(score_limit)['delinquency_label'].agg(loan_count = 'size', delinquent_loans = 'sum', event_rate = 'mean')
    df_limits.index.name = 'score_limit'
    df_limits.insert(0, 'fico_above', [boundaries[int(limit)] for limit in df_limits.index])
    df_limits.insert(1, 'fico_through', [boundaries[int(limit) + 1] for limit in df_limits.index])

    training_event_rate = float(df_known['delinquency_label'].mean())
    
    return boundaries, df_limits, training_event_rate


def score_limit_probabilities(fico_scores: pd.Series, *, boundaries: tuple[float, ...], limit_rates: pd.Series, training_event_rate: float) -> pd.Series:
    '''
    Map FICO scores to training limit rates with a portfolio-rate fallback.
    
    Args:
        fico_scores: FICO scores to map to training limit rates.
        boundaries: limit boundaries, used to define the bins.
        limit_rates: Training limit rates, used to map the scores to the limits.
        training_event_rate: Training event rate, used as a fallback for scores outside the training range.

    Returns:
        Probabilities of delinquency for each FICO score.
    '''
    
    # Map FICO scores to training limit rates with a portfolio-rate fallback
    score_limit = pd.cut(fico_scores, bins = boundaries, labels = False)

    return score_limit.map(limit_rates).fillna(training_event_rate)