'''
Transparent credit score benchmark for delinquency prediction.
'''

# Import required libraries
import pandas as pd


def fit_score_bands(df_training: pd.DataFrame, *, band_count: int) -> tuple[tuple[float, ...], pd.DataFrame, float]:
    '''
    Estimate 60+ delinquency rates in training-only FICO bands.

    Args:
        df_training: Historical training rows with FICO and known outcomes.
        band_count: Target number of bands from training score quantiles.

    Returns:
        Band boundaries, observed band counts and rates, and the overall
        training event rate used when a score or its band rate is unavailable.

    Raises:
        ValueError: If fewer than two bands are requested or training has
            no usable score and outcome pairs.
    '''
    if band_count < 2:
        raise ValueError('Use at least two score bands.')

    df_known = df_training.dropna(subset = ['delinquency_label'])
    known_scores = df_known['fico_score'].dropna()
    if known_scores.empty:
        raise ValueError('Score bands require training loans with a FICO score and outcome.')

    quantiles = [position / band_count for position in range(1, band_count)]
    cut_points = known_scores.quantile(quantiles).drop_duplicates().tolist()

    # Open-ended outer bands can score a future FICO outside the training range
    boundaries = (-float('inf'), *cut_points, float('inf'))
    score_band = pd.cut(df_known['fico_score'], bins = boundaries, labels = False)
    
    df_bands = df_known.groupby(score_band)['delinquency_label'].agg(loan_count = 'size', delinquent_loans = 'sum', event_rate = 'mean')
    df_bands.index.name = 'score_band'
    df_bands.insert(0, 'fico_above', [boundaries[int(band)] for band in df_bands.index])
    df_bands.insert(1, 'fico_through', [boundaries[int(band) + 1] for band in df_bands.index])

    training_event_rate = float(df_known['delinquency_label'].mean())
    
    return boundaries, df_bands, training_event_rate


def score_band_probabilities(fico_scores: pd.Series, *, boundaries: tuple[float, ...], band_rates: pd.Series, training_event_rate: float) -> pd.Series:
    '''
    Map FICO scores to training band rates with a portfolio-rate fallback.
    
    Args:
        fico_scores: FICO scores to map to training band rates.
        boundaries: Band boundaries, used to define the bins.
        band_rates: Training band rates, used to map the scores to the bands.
        training_event_rate: Training event rate, used as a fallback for scores outside the training range.

    Returns:
        Probabilities of delinquency for each FICO score.
    '''
    
    # Map FICO scores to training band rates with a portfolio-rate fallback
    score_band = pd.cut(fico_scores, bins = boundaries, labels = False)

    return score_band.map(band_rates).fillna(training_event_rate)