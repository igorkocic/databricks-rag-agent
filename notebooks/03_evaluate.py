# Databricks notebook source
# MAGIC %run ./02_agent

# COMMAND ----------
import json, pathlib
from core import cites_expected
from mlflow.genai.scorers import Correctness, RetrievalGroundedness, Safety, scorer


@scorer
def cites_source(outputs, expectations):
    return cites_expected(outputs, expectations["source"])


cases = [json.loads(line) for line in pathlib.Path("../data/questions.jsonl").read_text().splitlines()]
data = [{"inputs": {"question": c["question"]},
         "expectations": {"expected_response": c["expected"], "source": c["source"]}} for c in cases]
results = mlflow.genai.evaluate(data=data, predict_fn=ask,
                                scorers=[Correctness(), RetrievalGroundedness(), Safety(), cites_source])
print(results.metrics)
