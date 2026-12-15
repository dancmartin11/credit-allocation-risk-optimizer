'''
Prepare decision-time features for the mortgage risk models.
'''

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

RISK_FEATURE_COLUMNS = (
    'fico_score',
    'origination_dti_pct',
    'original_ltv_pct',
    'original_upb_usd',
    'original_interest_rate_pct'
    )


def prepare_risk_features(df_cohort: DataFrame) -> DataFrame:
    '''
    Decode disclosed missing values and cast origination features.

    Args:
        df_cohort: One row per eligible loan with raw origination fields.

    Returns:
        The same loans with numeric risk features. Ratios and rates are in percentage points, and original principal is in USD.
    '''
    # Freddie Mac uses field-specific placeholders for values it cannot disclose
    return df_cohort.withColumns({
        'fico_score': F.nullif(F.col('credit_score_raw'), F.lit('9999')).cast('int'),
        'origination_dti_pct': F.nullif(F.col('origination_dti_raw'), F.lit('999')).cast('double'),
        'original_ltv_pct': F.nullif(F.col('original_ltv_raw'), F.lit('999')).cast('double'),
        'original_upb_usd': F.col('original_upb_raw').cast('double'),
        'original_interest_rate_pct': F.col('original_interest_rate_raw').cast('double')
    })