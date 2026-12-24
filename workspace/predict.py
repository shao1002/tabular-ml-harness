"""用存好的模型預測：python predict.py --input 檔案.csv --output 檔案.csv [--model best|baseline]
輸入是和訓練資料相同欄位的 CSV（不需要答案欄），一列或多列都可以。Excel 存的中文檔若讀不出來，加 --encoding cp950。"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "experiments")]
from protocol import task, typed  # noqa: E402


def predict(raw, model="best"):
    """raw 是全部當文字讀進來的資料表；回傳識別欄、機率、照門檻的判斷。"""
    kind, pick, key = json.loads((ROOT / "models/schema.json").read_text(encoding="utf-8")), json.loads((ROOT / "selection.json").read_text(encoding="utf-8")), task()["columns"]["id"]
    if key not in raw.columns:
        raw = raw.copy()
        raw[key] = [str(i) for i in range(1, len(raw) + 1)]
    lost = [c for c in kind if c not in raw.columns]
    if lost:
        sys.exit(f"輸入缺少欄位：{', '.join(lost)}")
    p = joblib.load(ROOT / f"models/{model}_model.joblib").predict_proba(typed(raw[list(kind)], kind)[0])[:, 1]
    t = pick["threshold"] if model == "best" else pick["baseline_threshold"]
    return pd.DataFrame({key: raw[key], "probability": p, "prediction": (p >= t).astype(int)})


def main():
    warnings.filterwarnings("ignore")
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True); a.add_argument("--output", required=True)
    a.add_argument("--model", choices=["best", "baseline"], default="best")
    a.add_argument("--encoding", default="utf-8-sig"); a.add_argument("--sep", default=",")
    o = a.parse_args()
    predict(pd.read_csv(o.input, dtype=str, encoding=o.encoding, sep=o.sep), o.model).to_csv(o.output, index=False)


if __name__ == "__main__":
    main()
