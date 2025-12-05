# training/data_prep.py
import pandas as pd
import json
from tqdm import tqdm

# Example CSV columns: question,response,source
CSV_PATH = "../data/raw_profiles.csv"
OUT_JSONL = "../data/train.jsonl"

def csv_to_jsonl(csv_path, out_jsonl):
    df = pd.read_csv(csv_path)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            q = str(row.get("question", "")).strip()
            a = str(row.get("response", "")).strip()
            if len(q) < 5 or len(a) < 3:
                continue
            rec = {"instruction": q, "response": a}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Wrote:", out_jsonl)

if __name__ == "__main__":
    csv_to_jsonl(CSV_PATH, OUT_JSONL)
