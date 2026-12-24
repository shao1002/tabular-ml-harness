"""讀 task.toml 並檢查。寫錯的地方在花錢啟動 agent 之前就要擋下來。"""
import tomllib
from pathlib import Path

DEFAULTS = {
    "task": {"name": None, "question": None, "use_case": None, "facts": [], "extra_questions": []},
    "data": {"train": None, "new": "", "encoding": "utf-8-sig", "sep": ","},
    "columns": {"target": None, "positive": None, "id": "", "group": "", "time": "", "label_lag": 0,
                "leakage": {}, "drop": [], "as_text": [], "allow_strong": []},
    "split": {"method": None, "holdout": 0.2, "holdout_start": "", "folds": 5, "seed": 42, "why_ignore_time": ""},
    "metrics": {"primary": "roc_auc", "min_gain": 0.003, "tolerance": 0.003, "max_gap": 0.05, "max_std": 0.02, "leak_auc": 0.95},
    "threshold": {"rule": "f1_positive", "cost_miss": 0, "cost_false_alarm": 0},
    "budget": {"min_experiments": 6, "max_experiments": 12, "seconds_each": 600, "seconds_total": 3600, "threads": 4},
}


class ConfigError(Exception):
    pass


def load(path):
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"找不到設定檔 {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"設定檔格式錯誤：{e}")
    bad = [k for k in raw if k not in DEFAULTS] + [f"{s}.{k}" for s in raw if s in DEFAULTS for k in raw[s] if k not in DEFAULTS[s]]
    if bad:
        raise ConfigError(f"不認得的設定（可能拼錯）：{', '.join(bad)}")
    c = {s: {**d, **raw.get(s, {})} for s, d in DEFAULTS.items()}
    for s, d in DEFAULTS.items():
        for k, v in d.items():
            if v is not None and k != "holdout_start" and not isinstance(c[s][k], (int, float) if isinstance(v, (int, float)) else type(v)) or isinstance(c[s][k], bool) and k != "positive":
                raise ConfigError(f"{s}.{k} 的型別不對，要寫成像 {v!r} 這樣")
    missing = [f"{s}.{k}" for s, d in DEFAULTS.items() for k, v in d.items() if v is None and c[s][k] in (None, "")]
    if missing:
        raise ConfigError(f"還沒填：{', '.join(missing)}")
    check(c)
    for k in ("train", "new"):
        if c["data"][k]:
            p = (path.parent / c["data"][k]).resolve()
            if not p.exists():
                raise ConfigError(f"data.{k} 找不到檔案：{p}")
            c["data"][k] = str(p)
    return c


def check(c):
    col, split, met, thr, bud = c["columns"], c["split"], c["metrics"], c["threshold"], c["budget"]
    if split["method"] not in ("time", "stratified", "group"):
        raise ConfigError("split.method 只能是 time、stratified、group")
    if split["method"] == "time" and not col["time"]:
        raise ConfigError("split.method = time 需要填 columns.time")
    if split["method"] == "group" and not col["group"]:
        raise ConfigError("split.method = group 需要填 columns.group")
    if split["method"] == "stratified" and col["group"]:
        raise ConfigError("有填 columns.group 就不能隨機切：同一個對象會同時出現在訓練和驗證。改用 group 或 time")
    if col["time"] and split["method"] != "time" and not split["why_ignore_time"]:
        raise ConfigError("有時間欄卻不照時間切，分數通常會偏高。改用 time，或在 split.why_ignore_time 寫下理由")
    if split["holdout_start"] != "" and split["method"] != "time":
        raise ConfigError("split.holdout_start 只有照時間切（method = time）才用得到")
    if col["label_lag"] < 0 or (col["label_lag"] and split["method"] != "time"):
        raise ConfigError("columns.label_lag 是答案要等多久才知道，只有照時間切才用得到，而且不能是負數")
    if not isinstance(col["leakage"], dict) or not all(str(v).strip() for v in col["leakage"].values()):
        raise ConfigError('columns.leakage 要寫成 {"欄名" = "為什麼預測當下拿不到"}')
    special = {col[k] for k in ("target", "id", "group", "time") if col[k]}
    clash = special & {*col["leakage"], *col["drop"]}
    if clash:
        raise ConfigError(f"同一欄不能又是特殊欄位又要移除：{', '.join(sorted(clash))}")
    if len(special) != sum(bool(col[k]) for k in ("target", "id", "group", "time")):
        raise ConfigError("target、id、group、time 不能指到同一欄；一列就是一個對象時，只填 id，不用填 group")
    if not 0.1 <= split["holdout"] <= 0.4 or not 3 <= split["folds"] <= 10:
        raise ConfigError("split.holdout 要在 0.1～0.4，split.folds 要在 3～10")
    if met["primary"] not in ("roc_auc", "pr_auc"):
        raise ConfigError("metrics.primary 只能是 roc_auc 或 pr_auc。F1 會隨門檻改變，選模型時用排序指標，門檻另外決定")
    if min(met["min_gain"], met["tolerance"]) < 0 or not 0.7 <= met["leak_auc"] <= 1:
        raise ConfigError("metrics.min_gain、tolerance 不能是負數，leak_auc 要在 0.7～1")
    if thr["rule"] not in ("f1_positive", "cost"):
        raise ConfigError("threshold.rule 只能是 f1_positive 或 cost")
    if thr["rule"] == "cost" and not (thr["cost_miss"] > 0 and thr["cost_false_alarm"] > 0):
        raise ConfigError("threshold.rule = cost 需要填 cost_miss（漏抓一個的代價）與 cost_false_alarm（誤報一個的代價）")
    if not 3 <= bud["min_experiments"] <= bud["max_experiments"] <= 40:
        raise ConfigError("budget 的實驗數要 3 ≤ min ≤ max ≤ 40（基準兩個，加上至少一個候選）")
