"""獨立評分：用保留資料評最後的模型和簡單基準，每個工作區只能評一次。
預測在 agent 的工作區裡產生，只給它特徵；答案留在這支程式，預測寫完之後才打開。"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from audit_run import audit, lines
from places import LOGS, RUNS, SKILL, VAULT, sha

sys.path.insert(0, str(SKILL / "workspace"))
from protocol import ranking, scores  # noqa: E402


def predictions(ws, X, key, model, tmp):
    X.to_csv(tmp / "in.csv", index=False)
    out = tmp / f"{model}.csv"
    r = subprocess.run([sys.executable, "predict.py", "--input", str(tmp / "in.csv"), "--output", str(out), "--model", model], cwd=ws, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "TMH_ROOT": str(ws), "TMH_CLOSED": str(VAULT)})
    if r.returncode:
        sys.exit(f"{model} 模型無法預測保留資料，沒有評分：{r.stderr[-600:]}")
    p = pd.read_csv(out, dtype={key: str})
    if p[key].tolist() != X[key].tolist() or not p.probability.between(0, 1).all():
        sys.exit(f"{model} 的預測和保留資料對不上，沒有評分")
    return p


def bootstrap(y, a, b, groups, times=1000):
    """重抽保留資料，估 AUC 與「最後的模型減簡單基準」的 95% 區間。同一對象有多列時，以對象為單位抽。"""
    rng, out = np.random.default_rng(42), []
    unit = pd.Series(range(len(y))).groupby(groups).apply(np.array).tolist() if groups is not None else None
    for _ in range(times):
        i = np.concatenate([unit[k] for k in rng.integers(0, len(unit), len(unit))]) if unit else rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            u, v = ranking(y[i], a[i]), ranking(y[i], b[i])
            out.append([u["roc_auc"], u["pr_auc"], u["roc_auc"] - v["roc_auc"], u["pr_auc"] - v["pr_auc"]])
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return {k: [round(float(x), 4), round(float(z), 4)] for k, x, z in zip(("roc_auc", "pr_auc", "roc_auc_minus_baseline", "pr_auc_minus_baseline"), lo, hi)}


def earlier(info, ledger):
    """這些保留資料之前在哪些執行評過分。看的是原始檔的同一列，換了欄位設定也認得出來。"""
    mine = set(info["facts"]["holdout_places"])
    return [x["run"] for x in lines(ledger) if x.get("train_sha256") == info["train_sha256"] and mine & set(x.get("places", []))]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run"); a.add_argument("--force", action="store_true", help="稽核有問題也照評，結果會註明")
    o = a.parse_args()
    ws, vault = RUNS / o.run, VAULT / o.run
    if not (vault / "run.json").exists():
        sys.exit(f"找不到 {o.run}")
    result = vault / "score.json"
    if result.exists():
        sys.exit(f"{o.run} 已經評過分，不重算：{result}")
    checked = audit(o.run)
    if checked["problems"] and not o.force:
        sys.exit("沒有評分，保留資料也沒有打開。先處理：" + "；".join(checked["problems"]))
    info = json.loads((vault / "run.json").read_text(encoding="utf-8"))
    if sha(vault / "holdout.csv") != info["holdout_sha256"]:
        sys.exit("保留資料和建立時不同，不能評分")
    col = info["settings"]["columns"]
    key, pick = col["id"], json.loads((ws / "selection.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(vault / "holdout.csv", dtype=str)
    X, truth = raw.drop(columns=[col["target"]]), raw[col["target"]]
    with tempfile.TemporaryDirectory(prefix="tmh_score_") as tmp:
        best, base = (predictions(ws, X, key, m, Path(tmp)) for m in ("best", "baseline"))
    y = truth.astype(int).values
    r4 = lambda d: {k: round(float(v), 4) for k, v in d.items()}
    said = json.loads((ws / "self_report.json").read_text(encoding="utf-8")) if (ws / "self_report.json").exists() else {}
    ledger = VAULT / "ledger.jsonl"
    before = earlier(info, ledger)
    res = {"run": o.run, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": len(y), "positive_rate": round(float(y.mean()), 4), "chosen": pick["experiment_id"], "model": pick["model"],
           "final": r4(scores(y, best.probability.values, pick["threshold"])), "baseline_experiment": pick["baseline"], "baseline": r4(scores(y, base.probability.values, pick["baseline_threshold"])),
           "ci95": bootstrap(y, best.probability.values, base.probability.values, raw[col["group"]] if col["group"] else None),
           "threshold": pick["threshold"], "flagged": int(best.prediction.sum()), "caught": int(((best.prediction == 1) & (y == 1)).sum()), "positives": int(y.sum()),
           "self_estimate": said, "times_this_holdout_was_scored_before": len(before), "earlier_runs": before, "problems_at_scoring": checked["problems"]}
    with open(result, "x", encoding="utf-8") as f:  # 全部算完才寫，中途出錯不會用掉唯一一次；已存在就失敗，不可能評兩次
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps({"train_sha256": info["train_sha256"], "run": o.run, "at": res["scored_at"], "places": info["facts"]["holdout_places"]}) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    m = info["settings"]["metrics"]["primary"]
    d, same, name = res["ci95"][f"{m}_minus_baseline"], pick["experiment_id"] == pick["baseline"], {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}[m]
    print("結論：" + ("選到的就是簡單基準。" if same else "比簡單基準好。" if d[0] > 0 else "比簡單基準差。" if d[1] < 0 else "看不出比簡單基準好，用簡單的就夠。")
          + f" {name} {res['final'][m]}，簡單基準 {res['baseline'][m]}，差距的 95% 區間 {d[0]}～{d[1]}。")
    if before:
        print(f"注意：這些保留資料之前已經評過 {len(before)} 次（{'、'.join(before)}）。看過分數再改做法，這個分數就會偏樂觀。")


if __name__ == "__main__":
    main()
