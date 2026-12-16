'''
Build reproducible loan-level modeling tables from standard sample archives.
'''

# Import required libraries
import csv
from pathlib import Path
from zipfile import ZipFile

# Import spark modules
from pyspark.sql import DataFrame, SparkSession

# Import custom local modules
from .cohorts import label_candidates, select_candidates
from .features import prepare_risk_features
from .ingestion import read_origination, read_performance


def start_local_spark() -> SparkSession:
    '''
    Start the laptop-sized Spark session used for sample preprocessing.
    
    Returns:
        SparkSession: The Spark session
    '''
    return (
        SparkSession.builder
        .master('local[2]')
        .appName('Credit portfolio allocation')
        .config('spark.ui.enabled', 'false')
        .config('spark.ui.showConsoleProgress', 'false')
        .config('spark.sql.shuffle.partitions', '8')
        .getOrCreate()
    )


def build_vintage_cohort(spark: SparkSession, *, raw_dir: Path, interim_dir: Path, vintage: int, delinquency_days: int, horizon_months: int) -> DataFrame:  
    '''
    Extract the two sample files and build the eligible, labeled cohort.
    
    Returns:
        DataFrame: The cohort
    '''
    sample_dir = interim_dir / str(vintage)
    with ZipFile(raw_dir / f'sample_{vintage}.zip') as archive:
        origination_path = Path(archive.extract(f'sample_orig_{vintage}.txt', path = sample_dir))
        performance_path = Path(archive.extract(f'sample_perf_{vintage}.txt', path = sample_dir))

    df_origination = read_origination(spark, origination_path)
    df_performance = read_performance(spark, performance_path)
    df_candidates = select_candidates(df_origination, df_performance, vintage = vintage)

    return label_candidates(df_candidates, df_performance, delinquency_days = delinquency_days, horizon_months = horizon_months)


def export_model_cohort(df_cohort: DataFrame, *, output_path: Path, columns: tuple[str, ...]) -> None:
    '''
    Write an ordered loan-level CSV without materializing it in driver memory.
    
    Returns:
        None: No return value, the function writes the cohort to a CSV file
    '''
    output_path.parent.mkdir(parents = True, exist_ok = True)
    temporary_path = output_path.with_suffix('.csv.tmp')
    df_export = prepare_risk_features(df_cohort).select(*columns)
    df_export = df_export.orderBy('decision_month', 'loan_id')

    # Keep the last complete export available until the replacement finishes
    with temporary_path.open('w', encoding = 'utf-8', newline = '') as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(df_export.toLocalIterator())

    temporary_path.replace(output_path)

