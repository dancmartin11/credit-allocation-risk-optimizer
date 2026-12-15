"""Check the boundaries of the decision cohort and delinquency label."""

import unittest

from pyspark.sql import SparkSession

from credit_portfolio_allocation.cohorts import label_candidates, select_candidates


class CohortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = (
            SparkSession.builder
            .master('local[2]')
            .appName('Credit allocation cohort test')
            .config('spark.ui.enabled', 'false')
            .config('spark.ui.showConsoleProgress', 'false')
            .config('spark.sql.shuffle.partitions', '4')
            .getOrCreate()
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_eligibility_and_outcome_boundaries(self) -> None:
        df_performance = self.spark.sql("""
            SELECT
                loan_id,
                report_month,
                '100000.00' AS current_upb_raw,
                delinquency_code,
                zero_balance_code
            FROM VALUES
                ('cured', DATE '2017-01-01', '00', NULL),
                ('cured', DATE '2017-03-01', '02', NULL),
                ('cured', DATE '2017-04-01', '00', NULL),
                ('paid', DATE '2017-01-01', '00', NULL),
                ('paid', DATE '2017-02-01', '00', NULL),
                ('paid', DATE '2017-03-01', '00', '01'),
                ('gap_at_payoff', DATE '2017-01-01', '00', NULL),
                ('gap_at_payoff', DATE '2017-03-01', '00', '01'),
                ('month_twelve', DATE '2017-01-01', '00', NULL),
                ('month_twelve', DATE '2018-01-01', '02', NULL),
                ('late_first_report', DATE '2018-01-01', '00', NULL),
                ('already_delinquent', DATE '2017-01-01', '02', NULL),
                ('already_delinquent', DATE '2017-02-01', '00', NULL),
                ('anchor_exit', DATE '2017-01-01', '00', '01'),
                ('no_follow_up', DATE '2017-01-01', '00', NULL),
                ('reo_only', DATE '2017-01-01', '00', NULL),
                ('reo_only', DATE '2017-02-01', 'RA', NULL),
                ('reported_after_sale', DATE '2017-01-01', '00', NULL),
                ('reported_after_sale', DATE '2017-02-01', '00', '15'),
                ('reported_after_sale', DATE '2017-03-01', '02', NULL)
            AS records(loan_id, report_month, delinquency_code, zero_balance_code)
            UNION ALL
            SELECT
                'outside_window',
                add_months(DATE '2017-01-01', CAST(id AS INT)),
                '100000.00',
                CASE WHEN id = 13 THEN '03' ELSE '00' END,
                NULL
            FROM range(14)
        """)
        df_origination = df_performance.select('loan_id').distinct()
        df_candidates = select_candidates(df_origination, df_performance, vintage = 2017)
        df_labeled = label_candidates(df_candidates, df_performance)

        labels = {
            row.loan_id: (row.delinquency_label, row.outcome_status)
            for row in df_labeled.collect()
        }

        self.assertEqual(labels, {
            'cured': (1, 'observed_delinquency'),
            'paid': (0, 'voluntary_payoff'),
            'gap_at_payoff': (None, 'unknown_follow_up'),
            'month_twelve': (1, 'observed_delinquency'),
            'no_follow_up': (None, 'unknown_follow_up'),
            'outside_window': (0, 'complete_follow_up'),
            'reo_only': (None, 'unknown_follow_up'),
            'reported_after_sale': (None, 'unknown_follow_up'),
        })


if __name__ == '__main__':
    unittest.main()
