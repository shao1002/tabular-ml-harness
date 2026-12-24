"""切出保留資料與驗證折。規則只寫在這裡，工作區裡只放算好的結果（data/folds.csv），agent 不能改切法。"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from config import ConfigError


def to_time(s):
    """20240131、202401 這種寫法當日期（只有年月時當成那個月的最後一天），其他數字當成順序（例如第幾週），剩下的當日期。"""
    s = pd.Series(s).astype(str).str.strip().str.replace(r"^(\d{6,14})\.0$", r"\1", regex=True).str.replace(r"^(\d{4})[-/](\d{2})$", r"\1\2", regex=True)
    for size, form in ((14, "%Y%m%d%H%M%S"), (8, "%Y%m%d"), (6, "%Y%m")):
        if s.str.fullmatch(rf"(?:19|20)\d{{{size - 2}}}").all():
            d = pd.to_datetime(s, format=form, errors="coerce")
            if d.notna().all():
                return d + pd.offsets.MonthEnd(0) if size == 6 else d
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().all():
        return num
    try:
        return pd.to_datetime(s, errors="raise")
    except (ValueError, TypeError) as e:
        raise ConfigError(f"時間欄有看不懂的值：{str(e)[:160]}")


def known_at(t, lag):
    """這一列的答案什麼時候才知道。日期以天計，數字以同樣的單位計。"""
    return t + (lag if pd.api.types.is_numeric_dtype(t) else pd.Timedelta(days=lag))


def _cut(t, share):
    """最後 share 比例的起點。只切在兩個不同時間之間，同一時間的列不會分在兩邊。"""
    size = t.value_counts().sort_index()
    before = size.cumsum().shift(fill_value=0) / len(t)
    return (before - (1 - share)).abs().iloc[1:].idxmin()


def holdout(d, y, c):
    """回傳（保留資料、要丟掉的列）。要丟的是：到保留期開始時答案還沒揭曉的訓練列。"""
    s, col = c["split"], c["columns"]
    late, purge = np.zeros(len(d), bool), np.zeros(len(d), bool)
    if s["method"] == "time":
        t = to_time(d[col["time"]])
        if t.nunique() < s["folds"] + 2:
            raise ConfigError(f"時間欄只有 {t.nunique()} 個不同的值，切不出 {s['folds']} 折加保留資料")
        if col["label_lag"] and pd.api.types.is_numeric_dtype(t) and t.abs().max() > 100000:
            raise ConfigError(f"{col['time']} 是很大的數字（例如 {d[col['time']].iloc[0]}），看不出單位，label_lag 會算錯。先把它改成日期，例如 2024-01-31")
        if s["holdout_start"] != "":
            start = to_time([s["holdout_start"]]).iloc[0]
            if pd.api.types.is_number(start) != pd.api.types.is_numeric_dtype(t):
                raise ConfigError(f"split.holdout_start 看不懂：{s['holdout_start']!r}，寫法要和時間欄相同")
        else:
            start = _cut(t, s["holdout"])
        late = (t >= start).values
        purge = ~late & (known_at(t, col["label_lag"]) >= start).values & (col["label_lag"] > 0)
    elif s["method"] == "group":
        n = d[col["group"]].nunique()
        if n < 20:
            raise ConfigError(f"{col['group']} 只有 {n} 個不同的對象，太少，不能依對象切分")
        parts = StratifiedGroupKFold(20, shuffle=True, random_state=s["seed"]).split(d, y, d[col["group"]])  # 切成 20 份再拿需要的份數，比例才準
        for _, (_, b) in zip(range(round(s["holdout"] * 20)), parts):
            late[b] = True
    else:
        late[train_test_split(np.arange(len(d)), test_size=s["holdout"], stratify=y, random_state=s["seed"])[1]] = True
    _enough(y[late], "保留資料")
    return late, purge


def folds(d, y, c):
    """每折一欄，值是 train、val 或空白（不用）。"""
    s, col = c["split"], c["columns"]
    out = pd.DataFrame(index=range(len(d)))
    if s["method"] == "time":
        # 往前滾動：第 k 折用較早的全部資料訓練，驗證緊接著的下一段
        t = to_time(d[col["time"]])
        size = t.value_counts().sort_index()
        share = size.cumsum().shift(fill_value=0) / len(t)
        edges = [(share - i / (s["folds"] + 1)).abs().iloc[1:].idxmin() for i in range(1, s["folds"] + 1)]
        if len(set(edges)) < s["folds"]:
            raise ConfigError(f"時間點太集中，切不出 {s['folds']} 折；把 split.folds 調小")
        for k, a in enumerate(edges):
            b = edges[k + 1] if k + 1 < len(edges) else None
            val = (t >= a) & (t < b if b is not None else True)
            train = (t < a) & ((known_at(t, col["label_lag"]) < a) | (col["label_lag"] == 0))
            out[f"fold{k + 1}"] = np.select([val, train], ["val", "train"], "")
    else:
        if s["method"] == "group":
            parts = StratifiedGroupKFold(s["folds"], shuffle=True, random_state=s["seed"]).split(d, y, d[col["group"]])
        else:
            parts = StratifiedKFold(s["folds"], shuffle=True, random_state=s["seed"]).split(d, y)
        for k, (_, b) in enumerate(parts):
            role = np.full(len(d), "train", dtype=object)
            role[b] = "val"
            out[f"fold{k + 1}"] = role
    for f in out:
        for part in ("train", "val"):
            _enough(y[(out[f] == part).values], f"{f} 的 {part}")
    return out


def _enough(y, where, least=10):
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if min(n1, n0) < least:
        raise ConfigError(f"{where}只有 {n1} 列正類、{n0} 列負類，太少，分數不可信；減少折數或加大比例")
