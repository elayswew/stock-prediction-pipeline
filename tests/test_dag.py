"""Checks the Airflow DAG parses. Skipped when Airflow isn't installed (it is heavy, so CI
for the pipeline itself doesn't need it)."""
from pathlib import Path

import pytest

pytest.importorskip("airflow")


def test_dag_loads_with_four_chained_tasks():
    from airflow.models.dagbag import DagBag

    bag = DagBag(dag_folder=str(Path(__file__).resolve().parents[1] / "dags"))
    assert bag.import_errors == {}
    dag = bag.dags["stock_price_pipeline"]
    order = ["ingest", "quality_checks", "spark_features", "train_and_predict"]
    assert [t.task_id for t in dag.tasks] == order
    for up, down in zip(order, order[1:]):
        assert dag.get_task(up).downstream_task_ids == {down}
    assert all(t.retries == 3 for t in dag.tasks)
