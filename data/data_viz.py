import pandas as pd
import json

df = pd.read_csv("data/loan_data.csv")

sample = (
    df.iloc[0]
      .drop(["LoanID", "Default"])
      .to_dict()
)

print(json.dumps(sample, indent=2))