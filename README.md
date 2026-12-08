# Batch Feature Engineering for Retail

[Русская версия](README_RU.md) · [Russian notebook](notebooks/retail_batch_feature_pipeline_RU.ipynb) · [English notebook](notebooks/retail_batch_feature_pipeline_EN.ipynb)

## Business objective

The project builds a dated customer feature snapshot for analytics and downstream scoring. Customer, session, event, and order data are combined into one row per customer. The feature calculation uses events before the snapshot date.

## Feature specification

The snapshot grain is customer and calculation date. Features use only the history available before that date.

## Data and evaluation design

Four PostgreSQL tables were inspected. The source contains **17,846 customers**, **37,699 sessions**, **239,089 events**, and **10,652 orders**. The key checks found no duplicates at each table's native grain. Events inherit customer identity through their session. The source history runs from January 2024 into late October or early November 2025, but the example snapshot uses only events, sessions, and orders strictly before the chosen date.

## Pipeline design

1. **Source checks.** Verify keys and relationships and align time types. Convert order amounts to a numeric field for aggregation.
2. **Window calculations.** Aggregate events, sessions, and orders separately to control multiplicity. Funnel ratios use the corresponding counts, while purchase recency uses the available pre-cutoff history.
3. **Customer-level assembly.** Join aggregates onto the set of customers eligible on the snapshot date. The output has an explicit customer grain and documented feature windows.
4. **Batch integration.** The companion DAG describes the scheduled workflow. Connection settings in the local notebook are read from environment variables. The example configuration contains placeholders.

## Deliverable

The notebook builds a feature mart **as of September 1, 2025** for users registered before that date. It aggregates activity over **7- and 30-day windows** and calculates purchase recency from the available history before the cutoff.

| Family | Example features |
| --- | --- |
| Events | Product views, add-to-cart events, and funnel conversion |
| Sessions | Session counts and 30-day average duration |
| Orders | Purchase frequency, monetary aggregates, and time since last purchase |

The snapshot contains **17,292 rows and 19 columns**. The customer–date key is unique and the feature table contains no missing values.

The notebook covers source verification and snapshot construction. The repository also includes the related DAG and query.

The notebooks include saved aggregate results from the original runs. Source records and private environment details are omitted.

## Interpretation

The deliverable is a data preparation workflow. A recurring production run should check row counts and customer-key uniqueness and define how late-arriving events are handled. The DAG was not executed against production infrastructure as part of portfolio preparation.

**Tools.** PostgreSQL, SQLAlchemy, SQL, pandas, and Airflow.

## Running the batch pipeline

The entry point is the `batch_features` DAG. In Airflow, configure the `ecommerce_db` PostgreSQL connection, the `s3_features` storage connection, and the date variables `batch_features_run_date` and `batch_features_customer_cutoff_date`. The DAG reads source tables from the `public` schema, builds customer features through `calculate_batch_features.py`, and uploads the resulting file to S3. The `.env.example` template applies to the notebook connection.

## Project materials

- [Analysis notebook](notebooks/retail_batch_feature_pipeline_EN.ipynb)
- [dags/batch_features.py](dags/batch_features.py)
- [dags/sql/users.sql](dags/sql/users.sql)
