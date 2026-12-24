import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "workspace")]


def toy(n=1500, seed=0):
    """合成資料：60 週、300 位客戶。answer_copy 就是答案；orders、visits 有訊號。"""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"week": np.sort(r.integers(1, 61, n)), "customer": r.integers(1, 301, n).astype(str), "orders": r.poisson(2, n), "visits": r.normal(10, 3, n).round(1), "city": r.choice(["taipei", "tainan", "hualien"], n), "self": r.integers(0, 3, n)})
    p = 1 / (1 + np.exp(1.2 + 0.7 * d.orders - 0.15 * d.visits))
    d["churn"] = np.where(r.random(n) < p, "yes", "no")
    d["answer_copy"] = (d.churn == "yes").astype(int)
    d.loc[r.random(n) < 0.1, "visits"] = np.nan
    return d


CONFIG = """
[task]
name = "toy"
question = "誰會流失？"
use_case = "每週產生名單"
[data]
train = "toy.csv"
{data}
[columns]
target = "churn"
positive = "yes"
{columns}
[split]
{split}
[metrics]
primary = "{primary}"
[budget]
min_experiments = 3
max_experiments = {most}
seconds_each = 60
seconds_total = 300
threads = 2
"""


def write_config(folder, split='method = "stratified"\nfolds = 3', columns='leakage = {answer_copy = "事後才填"}\ndrop = ["week", "customer"]', data="", most=5, primary="roc_auc"):
    toy().to_csv(folder / "toy.csv", index=False)
    (folder / "task.toml").write_text(CONFIG.format(split=split, columns=columns, data=data, most=most, primary=primary), encoding="utf-8")
    return folder / "task.toml"


@pytest.fixture
def config(tmp_path):
    return lambda **k: write_config(tmp_path, **k)


def script(home, name, *args, **env):
    e = {**os.environ, "TMH_HOME": str(home), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", **env}
    return subprocess.run([sys.executable, str(REPO / "scripts" / name), *map(str, args)], env=e, capture_output=True, text=True, encoding="utf-8")


def in_workspace(ws, *args, stdin=None, **env):
    """像 agent 一樣在工作區裡執行：沙盒開著，暫存目錄另外指定（測試本身就在系統暫存區）。"""
    temp = ws.parent.parent / "temp"
    temp.mkdir(exist_ok=True)
    e = {**os.environ, "TMH_ROOT": str(ws), "TMH_CLOSED": str(ws.parent.parent / "vault"), "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", **env}
    return subprocess.run([sys.executable, *map(str, args)], cwd=ws, env=e, input=stdin, capture_output=True, text=True, encoding="utf-8")


def log_of(ws, name):
    f = ws / f".harness_log/{name}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
