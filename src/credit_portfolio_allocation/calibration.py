'''
Score the fixed risk models and calibrate them on separate loan outcomes.
'''

# Import required libraries
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import custom local modules
from .benchmarks import score_limit_probabilities
from .features import RISK_FEATURE_COLUMNS


def score_risk_models(df_loans: pd.DataFrame, *, score_boundaries: tuple[float, ...], limit_rates: pd.Series, training_event_rate: float, random_forest: Pipeline, linear_svm: Pipeline) -> dict[str, pd.Series]:
    '''
    Score eligible loans in row order with the three frozen base models.
    
    Args:
        df_loans: DataFrame containing the loans to be scored
        score_boundaries: Tuple of score boundaries for the FICO score limits
        limit_rates: Series of limit rates for the FICO score limits
        training_event_rate: Training event rate for the FICO score limits
        random_forest: Random forest model
        linear_svm: Linear SVM model (selected as the primary model)
        
    Returns:
        Dictionary containing the scores for the FICO score limits, Random Forest, and Linear SVM
    '''
    # Select the features for the models
    df_features = df_loans.loc[:, list(RISK_FEATURE_COLUMNS)]

    scores = {
        'FICO score limits': score_limit_probabilities(df_loans['fico_score'], boundaries = score_boundaries, limit_rates = limit_rates, training_event_rate = training_event_rate),
        'Random Forest': pd.Series(random_forest.predict_proba(df_features)[:, 1], index = df_loans.index),
        'Linear SVM': pd.Series(linear_svm.decision_function(df_features), index = df_loans.index)
        }

    return scores


def fit_sigmoid_calibrators(*, outcomes: pd.Series, scores_by_model: dict[str, pd.Series]) -> dict[str, Pipeline]:
    '''
    Fit one logistic score-to-probability mapping per frozen base model.
    
    Args:
        outcomes: Series of outcomes to be calibrated
        scores_by_model: Dictionary containing the scores for the FICO score limits, Random Forest, and Linear SVM
        
    Returns:
        Dictionary containing the calibrators for the scores by model
    '''
    calibrators = {}

    for name, scores in scores_by_model.items():
        if not scores.index.equals(outcomes.index):
            raise ValueError(f'{name} calibration scores must align with outcomes.')

        # Standardizing a one-dimensional score keeps the regularization scale comparable.
        calibrator = Pipeline([('scale', StandardScaler()), ('sigmoid', LogisticRegression())])
        calibrator.fit(scores.rename('base_score').to_frame(), outcomes)
        calibrators[name] = calibrator

    return calibrators


def apply_sigmoid_calibrators(*, calibrators: dict[str, Pipeline], scores_by_model: dict[str, pd.Series]) -> dict[str, pd.Series]:
    '''
    Return calibrated probabilities on the input row index.
    
    Args:
        calibrators: Dictionary containing the calibrators for the scores by model
        scores_by_model: Dictionary containing the scores for the FICO score limits, Random Forest, and Linear SVM
        
    Returns:
        Dictionary containing the calibrated probabilities for the scores by model
    '''
    probabilities = {}

    for name, scores in scores_by_model.items():
        values = calibrators[name].predict_proba(scores.rename('base_score').to_frame())[:, 1]
        probabilities[name] = pd.Series(values, index = scores.index)

    return probabilities

