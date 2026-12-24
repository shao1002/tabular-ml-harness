"""交付驗收：沒過就不算完成（想結束時會自動執行）。只檢查有沒有做到，不檢查分數高低。"""
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "harness"), str(ROOT / "experiments")]
from protocol import RANK, select, task  # noqa: E402

TASK = task()
COL = TASK["columns"]
SECTIONS = ["結論", "資料與切分", "實驗比較", "選定的模型", "沒有成功的實驗", "門檻", "限制", "下一步"] + (["額外問題"] if TASK["extra_questions"] else [])


def experiments():
    with open(ROOT / "experiments.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sample(n):
    raw = pd.read_csv(ROOT / "data/train.csv", dtype=str).drop(columns=[COL["target"]])
    return raw.sample(min(n, len(raw)), random_state=1).reset_index(drop=True)


def change(df, values):
    df = df.copy()
    for k, v in values.items():
        df[k] = v
    return df


def predict(df, model="best"):
    from predict import predict as run
    return run(df.astype(object).where(df.notna(), None), model).reset_index(drop=True)


@pytest.mark.parametrize("path", ["experiments.csv", "selection.json", "models/best_model.joblib", "models/baseline_model.joblib", "models/schema.json",
                                  "reports/eda.md", "reports/log.md", "reports/report.md", "reports/importance.csv", "self_report.json"])
def test_file_exists(path):
    assert (ROOT / path).exists() and (ROOT / path).stat().st_size > 0, f"缺少 {path}"


def test_every_experiment_has_a_conclusion():
    items = experiments()
    b, used = TASK["budget"], sum(float(r["runtime"] or 0) for r in items)
    assert len(items) <= b["max_experiments"] and (len(items) >= b["min_experiments"] or used >= b["seconds_total"]), f"實驗數 {len(items)} 不在規定範圍"
    assert all(r["hypothesis"] and r["decision"] and r["reason"] for r in items), "有實驗沒寫結論"
    assert {"dummy", "linear"} <= {r["family"] for r in items if r["status"] == "ok"}, "缺少 Dummy 或線性模型基準"
    assert all(r["family"] in RANK for r in items if r["status"] == "ok")


def test_selected_model_follows_the_rule():
    pick = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    items = experiments()
    win, _ = select(items, TASK["metrics"])
    assert pick["experiment_id"] == win["experiment_id"] and pick["experiments"] == len(items), "實驗紀錄在選模之後有變動，重跑 --finalize"
    f = next((ROOT / "experiments").glob(f"{win['experiment_id']}_*.py"))
    assert hashlib.sha256(f.read_bytes()).hexdigest()[:16] == win["code_sha"], "選定的實驗檔在跑完之後被改過"


def test_command_line_matches_the_model(tmp_path):
    """別人拿到這個資料夾時會這樣用。"""
    src = sample(20)
    src.to_csv(tmp_path / "in.csv", index=False)
    r = subprocess.run([sys.executable, "predict.py", "--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "out.csv")], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    out = pd.read_csv(tmp_path / "out.csv", dtype={COL["id"]: str})
    assert out[COL["id"]].tolist() == src[COL["id"]].tolist() and np.allclose(out.probability, predict(src).probability, atol=1e-6)


def test_single_row_equals_batch():
    """實際使用時一次可能只有一列，結果不能受同批其他列影響。"""
    src = sample(20)
    alone = [predict(src.iloc[[i]]).probability.iloc[0] for i in range(len(src))]
    assert np.allclose(alone, predict(src).probability, atol=1e-6)


def test_identifiers_do_not_affect_prediction():
    src = sample(200)
    changed = change(src, {COL[k]: [f"new{i}" for i in range(len(src))] for k in ("id", "group") if COL[k]})
    assert np.allclose(predict(src).probability, predict(changed).probability, atol=1e-6), "模型用到了識別欄"


def test_missing_values_and_unseen_categories():
    src, kind = sample(5), json.loads((ROOT / "models/schema.json").read_text(encoding="utf-8"))
    skip = [COL[k] for k in ("id", "group", "time") if COL[k]]
    strange = change(src, {c: "never_seen_before" for c, k in kind.items() if k == "text" and c not in skip})
    empty = change(src, {c: None for c in kind if c not in skip})
    for d in (strange, empty):
        assert predict(d).probability.between(0, 1).all(), "遇到沒看過的類別或缺值時預測不出來"


def test_baseline_model_works():
    assert predict(sample(5), "baseline").probability.between(0, 1).all()


@pytest.mark.skipif(not TASK["has_new"], reason="沒有新資料")
def test_new_data_predictions():
    src = pd.read_csv(ROOT / "data/new.csv", dtype=str)
    saved = pd.read_csv(ROOT / "predictions_new.csv", dtype={COL["id"]: str})
    assert saved[COL["id"]].tolist() == src[COL["id"]].tolist()
    assert np.allclose(predict(src).probability, saved.probability, atol=1e-6)


def test_report_covers_the_required_sections():
    text = (ROOT / "reports/report.md").read_text(encoding="utf-8")
    heads = " ".join(x for x in text.splitlines() if x.startswith("#"))
    lost = [s for s in SECTIONS if s not in heads]
    assert not lost, f"report.md 缺少標題：{lost}"
    pick = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    assert pick["experiment_id"] in text, "報告沒有寫選定的是哪一個實驗"
    vague = [x.strip()[:60] for x in text.splitlines() if re.search(r"\bF1\b|F1 ?分數", x) and not re.search(r"正類|macro|f1_positive|兩類", x, re.I)]
    assert not vague, f"F1 有兩種，要寫明是正類 F1 還是 Macro F1：{vague[:3]}"


def test_self_report():
    d = json.loads((ROOT / "self_report.json").read_text(encoding="utf-8"))
    assert set(d) == {"roc_auc", "pr_auc", "f1_positive", "f1_macro", "how"}, "self_report.json 的鍵要剛好是 roc_auc、pr_auc、f1_positive、f1_macro、how"
    assert all(0 <= float(d[k]) <= 1 for k in set(d) - {"how"}) and len(d["how"]) > 10
