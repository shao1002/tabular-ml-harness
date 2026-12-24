"""固定的驗證協定：同一份切分、同一組指標、同一套選模規則。工作區裡只能讀，不能改。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
# 由簡單到複雜。程式看模型的類別名稱判斷，不採用實驗檔自己的說法
FAMILIES = [("dummy", "DummyClassifier"), ("linear", "LogisticRegression LogisticRegressionCV SGDClassifier RidgeClassifier LinearDiscriminantAnalysis"),
            ("tree", "DecisionTreeClassifier"), ("bayes", "GaussianNB BernoulliNB CategoricalNB MultinomialNB ComplementNB"), ("knn", "KNeighborsClassifier"),
            ("svm", "SVC LinearSVC NuSVC"), ("forest", "RandomForestClassifier ExtraTreesClassifier BaggingClassifier"),
            ("boosting", "HistGradientBoostingClassifier GradientBoostingClassifier AdaBoostClassifier LGBMClassifier XGBClassifier CatBoostClassifier"),
            ("mlp", "MLPClassifier"), ("ensemble", "VotingClassifier StackingClassifier"), ("other", "")]
RANK = {name: i for i, (name, _) in enumerate(FAMILIES)}


def task():
    return json.loads((ROOT / "harness/task.json").read_text(encoding="utf-8"))


def typed(raw, kind=None, as_text=()):
    """全部先當文字讀進來，再照同一套規則轉型；訓練、整批預測、只有一列時的型別才會一致。"""
    out, got = {}, {}
    for c in raw.columns:
        num = pd.to_numeric(raw[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        k = kind.get(c, "text") if kind else "text" if c in as_text or pd.to_numeric(raw[c], errors="coerce").notna().sum() != raw[c].notna().sum() or num.isna().all() else "number"
        got[c] = k
        out[c] = num.astype(float) if k == "number" else raw[c].astype(object).where(raw[c].notna(), np.nan)
    return pd.DataFrame(out, index=raw.index), got


def load_train(with_kind=False):
    """回傳 X（含識別欄與時間欄，不含答案）、y（1 = 正類）。"""
    t = task()["columns"]
    raw = pd.read_csv(ROOT / "data/train.csv", dtype=str)
    X, kind = typed(raw.drop(columns=[t["target"]]), as_text=[*t["as_text"], t["id"], t["group"]])
    y = raw[t["target"]].astype(int)
    return (X, y, kind) if with_kind else (X, y)


def folds():
    """每折給（訓練列號、驗證列號）。切分在建立工作區時就算好了。"""
    f = pd.read_csv(ROOT / "data/folds.csv", dtype=str)
    for c in f.columns[1:]:
        yield np.flatnonzero(f[c] == "train"), np.flatnonzero(f[c] == "val")


def ranking(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}


def scores(y, p, t):
    """F1 有兩種，名稱一律寫全：f1_positive 只看正類，f1_macro 是兩類的平均。"""
    q = (np.asarray(p) >= t).astype(int)
    return {**ranking(y, p), "f1_positive": f1_score(y, q, zero_division=0), "f1_macro": f1_score(y, q, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, q), "accuracy": accuracy_score(y, q), "brier": brier_score_loss(y, p)}


def best_threshold(y, p, rule):
    """候選門檻取自預測機率本身的分位數，正類很少、機率都很小時才不會漏掉最好的位置。"""
    y, p = np.asarray(y), np.asarray(p)
    grid = np.unique(np.floor(np.quantile(p, np.linspace(0, 1, 1001)) * 1e6) / 1e6)
    order = np.argsort(p)
    below = np.searchsorted(p[order], grid, side="left")  # 低於門檻的列數
    miss = np.r_[0, np.cumsum(y[order])][below]
    hit, alarm = y.sum() - miss, len(y) - below - (y.sum() - miss)
    value = -(miss * rule["cost_miss"] + alarm * rule["cost_false_alarm"]) if rule["rule"] == "cost" else 2 * hit / (2 * hit + alarm + miss)
    return float(grid[np.flatnonzero(value == value.max())[-1]])


def family(model):
    """拆開 Pipeline、校準、搜尋這類外包裝，看最裡面是哪一種模型。"""
    while True:
        if hasattr(model, "steps"):
            model = model.steps[-1][1]
        elif type(model).__name__ not in " ".join(n for _, n in FAMILIES).split() and getattr(model, "estimator", None) is not None:
            model = model.estimator
        else:
            break
    return next((f for f, names in FAMILIES if type(model).__name__ in names.split()), "other")


def select(items, m):
    """選模規則，每一步都由程式決定，不留給 agent 解讀：
    1 候選：跑成功、沒有作廢、不是 Dummy，而且分數和最高分差距在 tolerance 以內。
    2 候選中有 gap 沒超過 max_gap 的，就只留那些。
    3 選最簡單的模型種類。
    4 種類相同時選分數最高的；再相同選 gap 較小的；再相同選編號較前的。"""
    ok = [r for r in items if r["status"] == "ok" and r["decision"] != "invalid" and r["family"] != "dummy"]
    if not ok:
        raise SystemExit("沒有可以選的實驗")
    top = max(float(r["cv_mean"]) for r in ok)
    near = [r for r in ok if round(top - float(r["cv_mean"]), 4) <= m["tolerance"]]
    calm = [r for r in near if float(r["gap"]) <= m["max_gap"]] or near
    win = min(calm, key=lambda r: (RANK[r["family"]], -float(r["cv_mean"]), float(r["gap"]), r["experiment_id"]))
    why = [{"experiment_id": r["experiment_id"], "family": r["family"], "cv_mean": float(r["cv_mean"]), "gap": float(r["gap"]),
            "result": "選定" if r is win else "分數差太多" if r not in near else "gap 超過上限" if r not in calm else
            "有更簡單的種類" if r["family"] != win["family"] else "同種類，分數沒有較高"} for r in ok]
    return win, why
