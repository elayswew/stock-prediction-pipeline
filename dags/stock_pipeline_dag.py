"""Airflow DAG: run the pipeline every weekday after the US market closes.

Each stage is its own task so a failure is retried (with exponential backoff)
and rerun from that stage, without repeating the stages that already succeeded.
"""
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT_DIR = "{{ var.value.get('stock_pipeline_dir', '/opt/stock-prediction-pipeline') }}"
RUN = f"cd {PROJECT_DIR} && python -m stock_pipeline.run"

default_args = {
    "owner": "elayne",
    "retries": 3,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=30),
}

with DAG(
    dag_id="stock_price_pipeline",
    description="yfinance -> data-quality checks -> PySpark features -> model",
    schedule="30 22 * * 1-5",  # 22:30 UTC, after the 4pm ET close
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args=default_args,
    tags=["stocks", "spark"],
) as dag:
    ingest = BashOperator(task_id="ingest", bash_command=f"{RUN} ingest")
    quality = BashOperator(task_id="quality_checks", bash_command=f"{RUN} quality --run-date {{{{ ds }}}}")
    features = BashOperator(task_id="spark_features", bash_command=f"{RUN} features")
    train = BashOperator(task_id="train_and_predict", bash_command=f"{RUN} train --run-date {{{{ ds }}}}")

    ingest >> quality >> features >> train
