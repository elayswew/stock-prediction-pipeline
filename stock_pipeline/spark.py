from pyspark.sql import SparkSession


def get_spark(app_name: str = "stock-pipeline") -> SparkSession:
    """Local Spark session. The same code runs on a cluster by changing the master."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
