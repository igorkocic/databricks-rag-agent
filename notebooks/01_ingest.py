# Databricks notebook source
# MAGIC %pip install -U -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------
import pathlib, sys
sys.path.append("../src")
from core import chunk
from databricks.vector_search.client import VectorSearchClient

dbutils.widgets.text("schema", "main.rag_demo")
dbutils.widgets.text("endpoint", "rag_demo")
dbutils.widgets.text("embedding_model", "databricks-gte-large-en")
schema, endpoint = dbutils.widgets.get("schema"), dbutils.widgets.get("endpoint")
table, index = f"{schema}.chunks", f"{schema}.chunks_index"

# COMMAND ----------
rows = [r for p in sorted(pathlib.Path("../data").glob("*.md")) for r in chunk(p.name, p.read_text())]
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
spark.sql(f"CREATE TABLE IF NOT EXISTS {table} (id STRING, source STRING, text STRING) "
          "TBLPROPERTIES (delta.enableChangeDataFeed = true)")
# replaces the contents; change data feed lets the index sync only the differences
spark.createDataFrame(rows).select("id", "source", "text").write.insertInto(table, overwrite=True)

# COMMAND ----------
client = VectorSearchClient()
if not client.endpoint_exists(endpoint):
    client.create_endpoint_and_wait(name=endpoint, endpoint_type="STANDARD")
if client.index_exists(endpoint, index):
    client.get_index(endpoint, index).sync()
else:
    client.create_delta_sync_index_and_wait(
        endpoint_name=endpoint, index_name=index, source_table_name=table, primary_key="id",
        pipeline_type="TRIGGERED", embedding_source_column="text",
        embedding_model_endpoint_name=dbutils.widgets.get("embedding_model"))
