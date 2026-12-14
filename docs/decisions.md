# Design decisions

Use PySpark to aggregate monthly loan histories into loan-level modeling rows.

Start with the audited 2017 sample so ingestion has a known row-count check.

Use chronological cohorts to reflect how a portfolio manager would apply a model to later loans. Require the training outcome window to close before validation begins, and apply the same rule between validation and testing.