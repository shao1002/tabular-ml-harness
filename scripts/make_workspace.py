"""檢查設定與資料，建立隔離的工作區。保留資料（特徵和答案都算）只寫到 vault，工作區裡完全沒有。"""
import argparse
import json
import platform
import shutil
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

import splits
from brief import render
from config import ConfigError, load
from places import LOGS, RUNS, SKILL, VAULT, fingerprint, sha

sys.path.insert(0, str(SKILL / "workspace"))
from protocol import typed  # noqa: E402  （和工作區用同一套型別規則）


def read(path, c):
    try:
        d = pd.read_csv(path, dtype=str, encoding=c["data"]["encoding"], sep=c["data"]["sep"])
    except (UnicodeDecodeError, LookupError):
        raise ConfigError(f"用 {c['data']['encoding']} 讀不出 {path}。台灣的 Excel 存的 CSV 通常是 cp950，改 data.encoding 試試")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise ConfigError(f"{path} 不是格式正確的 CSV：{e}")
    if len(d.columns) < 2:
        raise ConfigError(f"{path} 只讀到一欄，data.sep 可能不對")
    return d


def target(raw, c):
    """答案欄轉成 0／1。值不是剛好兩種就停下來，不猜。"""
    col, pos = c["columns"]["target"], str(c["columns"]["positive"])
    v = raw[col].str.strip()
    kinds = sorted(v.dropna().unique())
    if len(kinds) != 2:
        raise ConfigError(f"{col} 要剛好兩種值，現在有 {len(kinds)} 種：{kinds[:6]}。這個版本只做二元分類")
    if pos not in kinds:
        raise ConfigError(f"columns.positive = {pos!r} 不在 {col} 的值裡：{kinds}")
    return v


def prepare(c):
    """回傳（開發資料、保留資料、新資料、驗證折、給人看的事實）。"""
    col, notes = c["columns"], []
    raw = read(c["data"]["train"], c)
    place = np.arange(len(raw))  # 原始檔的列號，用來認出同一份保留資料
    named = [col[k] for k in ("target", "id", "group", "time") if col[k]] + [*col["leakage"], *col["drop"], *col["as_text"], *col["allow_strong"]]
    lost = [x for x in named if x not in raw.columns]
    if lost:
        raise ConfigError(f"資料裡沒有這些欄位：{', '.join(lost)}")
    v = target(raw, c)
    if v.isna().any():
        notes.append(f"{int(v.isna().sum())} 列沒有答案，已排除")
        raw, place, v = raw[v.notna()].reset_index(drop=True), place[v.notna()], v[v.notna()].reset_index(drop=True)
    raw[col["target"]] = (v == str(col["positive"])).astype(int)
    new = read(c["data"]["new"], c) if c["data"]["new"] else None
    gone = {**col["leakage"], **{x: "設定檔指定不使用" for x in col["drop"]}}
    if new is not None:
        gone.update({x: "新資料沒有這一欄，預測當下拿不到" for x in raw.columns if x not in new.columns and x != col["target"] and x not in gone and x != col["id"]})
        short = [x for x in raw.columns if x not in new.columns and x in (col["group"], col["time"]) and x]
        if short:
            raise ConfigError(f"新資料缺少 {', '.join(short)}")
    raw = raw.drop(columns=list(gone))
    if not col["id"]:
        col["id"] = "row_id"
        if "row_id" in raw.columns:
            raise ConfigError("資料已經有 row_id 欄，請在 columns.id 指定它")
        raw.insert(0, "row_id", [f"R{i:07d}" for i in range(1, len(raw) + 1)])
    if raw[col["id"]].duplicated().any() or raw[col["id"]].isna().any():
        raise ConfigError(f"{col['id']} 有重複或空白，不能當識別欄（同一對象有多列時，填 columns.group）")
    if new is not None:
        if col["id"] not in new.columns:
            new.insert(0, col["id"], [f"N{i:07d}" for i in range(1, len(new) + 1)])
        new = new[[x for x in raw.columns if x != col["target"]]]
    y = raw[col["target"]]
    for k in ("group", "time"):
        if col[k] and raw[col[k]].isna().any():
            raise ConfigError(f"{col[k]} 有空白，不能用來切分")
    same = int(raw.duplicated([x for x in raw.columns if x not in (col["id"], col["target"])]).sum())
    if same:
        notes.append(f"{same} 列的特徵和別列完全相同" + ("；隨機切分時可能分在兩邊，讓分數略為偏高" if c["split"]["method"] == "stratified" else ""))
    late, purge = splits.holdout(raw, y, c)
    if purge.any():
        notes.append(f"{int(purge.sum())} 列在保留期開始時答案還沒揭曉，已排除")
    dev, hold = raw[~late & ~purge].reset_index(drop=True), raw[late].reset_index(drop=True)
    few = int(min(dev[col["target"]].sum(), (1 - dev[col["target"]]).sum()))
    if len(dev) < 500 or few < 50:
        raise ConfigError(f"開發資料只有 {len(dev)} 列、較少的那一類 {few} 列。至少要 500 列、50 列，否則分數不可信")
    if few < 200:
        notes.append(f"較少的那一類只有 {few} 列，分數的誤差會很大")
    spans = {}
    if c["split"]["method"] == "time":
        t = splits.to_time(raw[col["time"]])
        show = lambda x: f"{x:g}" if pd.api.types.is_number(x) else f"{x:%Y-%m-%d}"
        spans = {"開發資料": [show(t[~late & ~purge].min()), show(t[~late & ~purge].max())], "保留資料": [show(t[late].min()), show(t[late].max())]}
        if col["group"]:
            seen = float(hold[col["group"]].isin(dev[col["group"]]).mean())
            notes.append(f"保留資料有 {seen:.0%} 的列屬於開發資料出現過的對象；分數主要反映舊對象的未來，不代表全新的對象")
    table = splits.folds(dev, dev[col["target"]], c)
    table.insert(0, col["id"], dev[col["id"]])
    facts = {"dev_rows": len(dev), "dev_rate": float(dev[col["target"]].mean()), "holdout_rows": len(hold), "removed": gone, "notes": notes, "spans": spans, "holdout_places": place[late].tolist(),
             "folds": [{"fold": f, "train": int((table[f] == "train").sum()), "val": int((table[f] == "val").sum())} for f in table.columns[1:]]}
    return dev, hold, new, table, facts


def strongest(dev, c, rows=30000):
    """每一欄單獨能把答案分得多開（0.5 = 完全沒用，1 = 就是答案）。只看開發資料。"""
    col = c["columns"]
    skip = {col[k] for k in ("target", "id", "group")}
    d = dev.sample(min(rows, len(dev)), random_state=0).reset_index(drop=True)
    y, cv, out = d[col["target"]], StratifiedKFold(3, shuffle=True, random_state=0), {}
    X, kind = typed(d.drop(columns=[col["target"]]), as_text=col["as_text"])
    if col["time"]:
        t = splits.to_time(d[col["time"]])
        X[col["time"]], kind[col["time"]] = t if pd.api.types.is_numeric_dtype(t) else (t - t.min()).dt.total_seconds(), "number"
    for name in X:
        if name in skip:
            continue
        v = X[name]
        if kind[name] == "number":
            p = cross_val_predict(DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0), v.to_frame(), y, cv=cv, method="predict_proba")[:, 1]
        else:  # 類別用折外的平均，免得「每列一個值」的欄位看起來像答案
            v, p = v.fillna("(缺)"), np.zeros(len(d))
            for a, b in cv.split(d, y):
                rate = y.iloc[a].groupby(v.iloc[a]).mean()
                p[b] = v.iloc[b].map(rate).fillna(y.iloc[a].mean())
        out[name] = round(max(roc_auc_score(y, p), 0.5), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def leaks(power, c):
    return {k: v for k, v in power.items() if v >= c["metrics"]["leak_auc"] and k not in c["columns"]["allow_strong"]}


def build(run, c, dev, hold, new, table, facts, config_path):
    ws, vault = RUNS / run, VAULT / run
    for p in (ws, vault):
        if p.exists():
            raise ConfigError(f"{p} 已經存在，不覆寫；換一個名稱")
    (ws / "data").mkdir(parents=True)
    vault.mkdir(parents=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    dev.to_csv(ws / "data/train.csv", index=False, encoding="utf-8")
    table.to_csv(ws / "data/folds.csv", index=False, encoding="utf-8")
    if new is not None:
        new.to_csv(ws / "data/new.csv", index=False, encoding="utf-8")
    hold.to_csv(vault / "holdout.csv", index=False, encoding="utf-8")
    task = {k: c[k] for k in ("columns", "metrics", "threshold", "budget")} | {"name": c["task"]["name"], "seed": c["split"]["seed"], "has_new": new is not None}
    task["extra_questions"] = c["task"]["extra_questions"]
    task["columns"] = {k: c["columns"][k] for k in ("target", "id", "group", "time", "as_text")}
    shutil.copytree(SKILL / "workspace", ws / "harness", ignore=shutil.ignore_patterns("__pycache__", "guard.py", "predict.py", "py_sandbox.py"))
    (ws / "harness/task.json").write_text(json.dumps(task, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(SKILL / "workspace/predict.py", ws / "predict.py")
    for d in (".hooks", ".claude", "experiments", "reports", "scratch"):
        (ws / d).mkdir()
    shutil.copy(SKILL / "workspace/guard.py", ws / ".hooks/guard.py")
    hooks = {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": 'python "${CLAUDE_PROJECT_DIR}/.hooks/guard.py"'}]}],
             "Stop": [{"hooks": [{"type": "command", "command": 'python "${CLAUDE_PROJECT_DIR}/harness/stop_gate.py"', "timeout": 1200}]}]}
    (ws / ".claude/settings.json").write_text(json.dumps({"hooks": hooks}, indent=2), encoding="utf-8")
    (ws / "PROMPT.md").write_text(render(c, facts), encoding="utf-8")
    note = "完整任務書在 PROMPT.md。對話被壓縮或不確定規則時，先重讀 PROMPT.md、experiments.csv、reports/log.md 再繼續。\n"
    for f in ("CLAUDE.md", "AGENTS.md"):
        (ws / f).write_text(note, encoding="utf-8")
    info = {"run": run, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": str(config_path), "source": [x for x in (c["data"]["train"], c["data"]["new"]) if x],
            "holdout_sha256": sha(vault / "holdout.csv"), "train_sha256": sha(c["data"]["train"]),
            "python": platform.python_version(), "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm")}, "settings": c, "facts": facts, "files": fingerprint(ws)}
    (vault / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return ws


def main():
    a = argparse.ArgumentParser()
    a.add_argument("config"); a.add_argument("--run", default=""); a.add_argument("--check", action="store_true")
    o = a.parse_args()
    if not o.check and not (o.run and o.run.replace("-", "").replace("_", "").isalnum() and o.run.isascii()):
        sys.exit("--run 要用英文、數字、- 或 _")
    try:
        c = load(o.config)
        dev, hold, new, table, facts = prepare(c)
        power = strongest(dev, c)
        print(f"開發資料 {facts['dev_rows']:,} 列（正類 {facts['dev_rate']:.1%}），保留資料 {facts['holdout_rows']:,} 列" + (f"，新資料 {len(new):,} 列" if new is not None else ""))
        for k, (a1, b1) in facts["spans"].items():
            print(f"  {k}的時間：{a1} ～ {b1}")
        if c["columns"]["label_lag"]:
            print(f"  請確認：{facts['spans']['保留資料'][1]} 那些列的答案，在資料匯出時已經過了 {c['columns']['label_lag']} 天（或同單位）。還沒過的話，答案不完整，要先排除")
        for f in facts["folds"]:
            print(f"  {f['fold']}：訓練 {f['train']:,}、驗證 {f['val']:,}")
        for k, why in facts["removed"].items():
            print(f"  已移除 {k}：{why}")
        for n in facts["notes"]:
            print("  注意：" + n)
        print("單欄最強的五個（請逐一想：預測當下真的拿得到嗎？）")
        for k, v in list(power.items())[:5]:
            print(f"  {k}  AUC {v:.3f}")
        bad = leaks(power, c)
        if bad:
            raise ConfigError(f"疑似答案外洩：{bad}。查明後寫進 columns.leakage；確定預測當下拿得到，才放進 columns.allow_strong")
        if o.check:
            print("設定檢查通過，沒有建立任何檔案。")
        else:
            print("工作區：", build(o.run, c, dev, hold, new, table, facts, o.config))
    except ConfigError as e:
        sys.exit(f"停止：{e}")


if __name__ == "__main__":
    main()
