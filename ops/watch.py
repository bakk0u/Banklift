"""Optional feature drift diagnostic separate from the decision gate."""

import os

os.environ["DO_NOT_TRACK"] = "1"
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

d = pd.read_parquet("data/bank.parquet")[
    ["age", "previous", "prior_recent", "days_since"]
]
r = Report([DataDriftPreset()]).run(
    reference_data=d.iloc[16000:20000], current_data=d.iloc[-1000:]
)
r.save_json("ops/drift.json")
