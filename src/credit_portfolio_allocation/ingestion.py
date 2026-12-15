'''
Read Freddie Mac's Release 47 standard sample files.
'''

# Open required libraries
from pathlib import Path
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType


def _read_release_file(spark: SparkSession, path: Path, *, field_count: int) -> DataFrame:
    '''
    Helper function to read a headerless disclosure file with an explicit positional schema.
    
    Args:
        spark: SparkSession object.
        path: Path object.
        field_count: The number of fields in the release file.

    Returns:
        The DataFrame containing the release file data.
    '''
    schema = StructType([StructField(f'field_{position:02d}', StringType()) for position in range(1, field_count + 1)])
    
    return spark.read.csv(
        path.resolve(strict = True).as_uri(),
        schema = schema,
        sep = '|',
        header = False,
        quote = '',
        mode = 'FAILFAST'
    )


def read_origination(spark: SparkSession, path: Path) -> DataFrame:
    '''
    Read loan identifiers and selected characteristics from origination.
    
    Args:
        spark: SparkSession object.
        path: Path object.

    Returns:
        The DataFrame containing the origination data.
    '''
    df_origination_raw = _read_release_file(spark, path, field_count = 31)

    # Fields are mapped in the Freddie Mac data dictionary
    return df_origination_raw.select(
        F.trim('field_20').alias('loan_id'),
        F.trim('field_01').alias('credit_score_raw'),
        F.trim('field_02').alias('first_payment_month_raw'),
        F.trim('field_10').alias('origination_dti_raw'),
        F.trim('field_11').alias('original_upb_raw'),
        F.trim('field_12').alias('original_ltv_raw'),
        F.trim('field_13').alias('original_interest_rate_raw')
    )


def read_performance(spark: SparkSession, path: Path) -> DataFrame:
    '''
    Read monthly reporting dates, balances, and disclosed status codes.
    
    Args:
        spark: SparkSession object.
        path: Path object.

    Returns:
        The DataFrame containing the performance data.
    '''
    df_performance_raw = _read_release_file(spark, path, field_count = 35)

    return df_performance_raw.select(
        F.trim('field_01').alias('loan_id'),
        F.to_date(F.concat(F.trim('field_02'), F.lit('01')), 'yyyyMMdd').alias('report_month'),
        F.trim('field_03').alias('current_upb_raw'),
        F.trim('field_04').alias('delinquency_code'),
        F.trim('field_09').alias('zero_balance_code')
    )