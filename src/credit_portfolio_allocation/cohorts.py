'''
Define the decision-time mortgage cohort and its subsequent outcome.
'''

# Import required libraries
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def select_candidates(df_origination: DataFrame, df_performance: DataFrame, *, vintage: int) -> DataFrame:
    '''
    Select eligible loans using their first reported month.

    Args:
        df_origination: Origination fields with one row per loan ID.
        df_performance: Performance fields with one row per loan and month.
        vintage: Calendar year in which the decision month must fall.

    Returns:
        One row per eligible loan with origination fields, decision month, and outstanding principal in USD at that month.
    '''
    df_first_report = (
        df_performance.groupBy('loan_id')
        .agg(
            F.min(
                F.struct('report_month', 'current_upb_raw', 'delinquency_code', 'zero_balance_code')
                ).alias('first_report'))
        .select(
            'loan_id',
            F.col('first_report.report_month').alias('decision_month'),
            F.col('first_report.current_upb_raw')
            .try_cast('decimal(18,2)')
            .alias('decision_exposure_usd'),
            F.col('first_report.delinquency_code').alias('decision_delinquency_code'),
            F.col('first_report.zero_balance_code').alias('decision_exit_code')
            )
        )

    # Restrict after finding the first report so late acquisitions cannot
    # enter an earlier decision cohort.
    df_eligible = (
        df_first_report
        .filter(
            (F.year('decision_month') == vintage)
            & (F.col('decision_exposure_usd') > 0)
            & F.col('decision_delinquency_code').isin('00', '01')
            & (F.coalesce(F.trim('decision_exit_code'), F.lit('')) == ''),
            )
        .drop('decision_exit_code')
        )

    return df_origination.join(df_eligible, on = 'loan_id', how = 'inner')


def label_candidates(df_candidates: DataFrame, df_performance: DataFrame, *, delinquency_days: int = 60, horizon_months: int = 12) -> DataFrame:
    '''
    Label reported delinquency in the months after the decision.

    Args:
        df_candidates: Eligible loans with one decision month per loan ID.
        df_performance: Unique loan-month rows with month-start reporting dates.
        delinquency_days: Start of the 30+, 60+, or 90+ reporting bucket.
        horizon_months: Number of months after the decision month to include.

    Returns:
        All candidates with a 1 for an observed event, 0 for a verified
        non-event, or null when follow-up cannot establish the outcome.
        A status field records the evidence behind the label.

    Raises:
        ValueError: If the threshold or horizon is outside the supported range.
    '''
    if delinquency_days not in (30, 60, 90):
        raise ValueError('Delinquency days must be 30, 60, or 90.')
    if horizon_months < 1:
        raise ValueError('The outcome horizon must be at least one month.')

    threshold_bucket = delinquency_days // 30
    loan_window = Window.partitionBy('loan_id')
    df_follow_up = (
        df_performance
        .join(
            df_candidates.select('loan_id', 'decision_month'),
            on = 'loan_id',
            how = 'inner'
            )
        .filter(
            (F.col('report_month') > F.col('decision_month'))
            & (F.col('report_month') <= F.add_months('decision_month', horizon_months))
            )
        .withColumn(
            'delinquency_bucket',
            F.when(
                F.col('delinquency_code').rlike('^[0-9]{2}$'),
                F.col('delinquency_code').cast('int')
                )
            )
        .withColumn(
            'first_exit',
            F.min(F.when(
                F.length(F.trim('zero_balance_code')) > 0,
                F.struct('report_month', 'zero_balance_code'),
            )).over(loan_window)
            )
        # A later update can describe a terminated loan. Only reports through the first exit belong to its observation period
        .filter(
            F.col('first_exit').isNull()
            | (F.col('report_month') <= F.col('first_exit.report_month')),
            )
        )

    df_outcomes = df_follow_up.groupBy('loan_id').agg(
        F.count('delinquency_bucket').alias('observed_numeric_months'),
        F.max('delinquency_bucket').alias('max_delinquency_bucket'),
        F.max(F.when(
            F.col('first_exit.zero_balance_code') == '01',
            F.months_between('first_exit.report_month', 'decision_month').cast('int'))
              ).alias('payoff_month')
        )

    df_labeled = (
        df_candidates
        .join(df_outcomes, on = 'loan_id', how = 'left')
        .withColumn(
            'observed_numeric_months',
            F.coalesce('observed_numeric_months', F.lit(0))
            )
        .withColumn(
            'outcome_status',
            F.when(F.col('max_delinquency_bucket') >= threshold_bucket, 'observed_delinquency')
            .when(F.col('observed_numeric_months') == horizon_months, 'complete_follow_up')
            .when(F.col('observed_numeric_months') == F.col('payoff_month'), 'voluntary_payoff')
            .otherwise('unknown_follow_up')
            )
        )

    return df_labeled.select(
        *df_candidates.columns,
        'observed_numeric_months',
        'outcome_status',
        F.when(F.col('outcome_status') == 'observed_delinquency', 1)
        .when(F.col('outcome_status').isin('complete_follow_up', 'voluntary_payoff'), 0
              ).alias('delinquency_label')
        )
