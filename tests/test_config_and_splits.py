"""設定檔寫錯要先擋下來；切分不能讓未來或同一個對象跑到訓練那一邊。"""
import numpy as np
import pandas as pd
import pytest
from conftest import toy, write_config

import splits
from protocol import best_threshold, scores
from config import ConfigError, load
from make_workspace import leaks, prepare, strongest

TIME = {"split": 'method = "time"\nfolds = 3', "columns": 'time = "week"\nlabel_lag = 2\ngroup = "customer"\nleakage = {answer_copy = "事後才填"}'}
GROUP = {"split": 'method = "group"\nfolds = 3', "columns": 'group = "customer"\nleakage = {answer_copy = "事後才填"}\ndrop = ["week"]'}


@pytest.mark.parametrize("change, message", [
    ({"split": 'method = "random"'}, "只能是"), ({"split": 'method = "time"'}, "columns.time"), ({"split": 'metod = "time"'}, "不認得"),
    ({"columns": 'group = "customer"'}, "同一個對象"), ({"columns": 'time = "week"'}, "不照時間切"),
    ({"columns": 'leakage = {churn = "x"}'}, "又要移除"), ({"columns": 'leakage = {answer_copy = ""}'}, "為什麼"),
    ({"split": 'method = "stratified"\nholdout = 0.9'}, "holdout"), ({"most": 2}, "budget"), ({"split": 'method = "stratified"\nholdout_start = "2024-01-01"'}, "holdout_start"), ({"columns": 'label_lag = "30"'}, "型別"), ({"data": 'new = "沒有.csv"'}, "找不到檔案"),
])
def test_bad_settings_are_rejected(config, change, message):
    with pytest.raises(ConfigError, match=message):
        load(config(**change))


def test_wrong_positive_value_and_missing_column_are_rejected(config):
    c = load(config())
    c["columns"]["positive"] = "maybe"
    with pytest.raises(ConfigError, match="不在"):
        prepare(c)
    with pytest.raises(ConfigError, match="沒有這些欄位"):
        prepare(load(config(columns='drop = ["ghost"]')))


def test_undeclared_answer_column_is_caught(config):
    c = load(config(columns='drop = ["week", "customer"]'))
    dev, *_ = prepare(c)
    assert list(leaks(strongest(dev, c), c)) == ["answer_copy"]


def test_unique_text_column_is_not_mistaken_for_the_answer(tmp_path):
    c = load(write_config(tmp_path))
    dev, *_ = prepare(c)
    dev["note"] = [f"n{i}" for i in range(len(dev))]
    assert strongest(dev, c)["note"] < 0.6


def test_declared_leakage_never_reaches_the_workspace(config):
    dev, hold, _, _, facts = prepare(load(config()))
    assert "answer_copy" not in dev and "answer_copy" not in hold and "answer_copy" in facts["removed"]


def test_time_split_never_trains_on_answers_unknown_at_validation_start(config):
    c = load(config(**TIME))
    dev, hold, _, table, facts = prepare(c)
    dev_w, hold_w = pd.to_numeric(dev.week), pd.to_numeric(hold.week)
    assert dev_w.max() + 2 < hold_w.min() and any("還沒揭曉" in n for n in facts["notes"])
    for f in table.columns[1:]:
        assert dev_w[(table[f] == "train").values].max() + 2 < dev_w[(table[f] == "val").values].min()
    used = np.concatenate([np.flatnonzero(table[f] == "val") for f in table.columns[1:]])
    assert len(used) == len(set(used))


def test_time_split_with_dates_and_fixed_start(tmp_path):
    p = write_config(tmp_path, split='method = "time"\nfolds = 3\nholdout_start = "2024-11-01"', columns='time = "day"\nlabel_lag = 30\nleakage = {answer_copy = "x"}\ndrop = ["week", "customer"]')
    d = toy()
    d["day"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(d.week * 6, unit="D")).dt.strftime("%Y-%m-%d")
    d.to_csv(tmp_path / "toy.csv", index=False)
    dev, hold, *_ = prepare(load(p))
    assert hold.day.min() >= "2024-11-01" and pd.Timestamp(dev.day.max()) + pd.Timedelta(days=30) < pd.Timestamp("2024-11-01")


@pytest.mark.parametrize("form, back", [("%Y-%m-%d", None), ("%Y%m%d", "%Y%m%d"), ("%Y/%m/%d", None), ("%Y%m%d.0", "%Y%m%d.0"), ("%Y%m%d093000", "%Y%m%d%H%M%S")])
def test_compact_dates_get_the_same_split_as_normal_dates(tmp_path, form, back):
    """20240131 不能當成一般數字去加 30，否則還沒揭曉的答案會混進訓練。"""
    d = toy()
    day = pd.Timestamp("2023-11-01") + pd.to_timedelta(d.week * 6, unit="D")
    p = write_config(tmp_path, split='method = "time"\nfolds = 3', columns='time = "day"\nlabel_lag = 30\nleakage = {answer_copy = "x"}\ndrop = ["week", "customer"]')
    d.assign(day=day.dt.strftime(form)).to_csv(tmp_path / "toy.csv", index=False)
    dev, hold, _, table, _ = prepare(load(p))
    a, b = (pd.to_datetime(x.day, format=back) for x in (dev, hold))
    assert a.max() + pd.Timedelta(days=30) < b.min()
    for f in table.columns[1:]:
        assert a[(table[f] == "train").values].max() + pd.Timedelta(days=30) < a[(table[f] == "val").values].min()


def test_year_month_means_the_end_of_that_month():
    t = splits.to_time(pd.Series(["202412", "202501"]))
    assert t.dt.strftime("%Y-%m-%d").tolist() == ["2024-12-31", "2025-01-31"]
    assert splits.to_time(pd.Series(["2024-12"])).iloc[0] == t.iloc[0]
    assert splits.to_time(pd.Series(["1", "200"])).tolist() == [1, 200]


def months(tmp_path, form, **k):
    d = toy()
    p = write_config(tmp_path, columns='time = "at"\nlabel_lag = 30\nleakage = {answer_copy = "x"}\ndrop = ["week", "customer"]', **k)
    d.assign(at=[form(x) for x in pd.Timestamp("2023-01-15") + pd.to_timedelta(d.week * 10, unit="D")]).to_csv(tmp_path / "toy.csv", index=False)
    return prepare(load(p))


def test_holdout_start_accepts_the_same_form_as_the_column(tmp_path):
    dev, hold, *_ = months(tmp_path, lambda x: x.strftime("%Y%m"), split='method = "time"\nfolds = 3\nholdout_start = 202405')
    assert hold["at"].astype(int).min() == 202405 and dev["at"].astype(int).max() < 202405


def test_timestamps_without_a_known_unit_stop_when_a_lag_is_set(tmp_path):
    with pytest.raises(ConfigError, match="看不出單位"):
        months(tmp_path, lambda x: int(x.timestamp()), split='method = "time"\nfolds = 3')


def test_big5_file_gets_a_hint(tmp_path):
    p = write_config(tmp_path)
    toy().assign(city="台北").to_csv(tmp_path / "toy.csv", index=False, encoding="cp950")
    with pytest.raises(ConfigError, match="cp950"):
        prepare(load(p))


def test_too_little_data_stops(tmp_path):
    p = write_config(tmp_path)
    toy(400).to_csv(tmp_path / "toy.csv", index=False)
    with pytest.raises(ConfigError, match="至少要 500"):
        prepare(load(p))


def test_same_holdout_is_recognised_even_after_dropping_a_column(tmp_path):
    import json
    from score_once import earlier
    a = prepare(load(write_config(tmp_path)))[4]
    b = prepare(load(write_config(tmp_path, columns='leakage = {answer_copy = "事後才填"}\ndrop = ["week", "customer", "city"]')))[4]
    (tmp_path / "ledger.jsonl").write_text('{"run": "older_format"}\n' + json.dumps({"train_sha256": "x", "run": "r1", "places": a["holdout_places"]}), encoding="utf-8")
    assert earlier({"train_sha256": "x", "facts": b}, tmp_path / "ledger.jsonl") == ["r1"]
    assert earlier({"train_sha256": "y", "facts": b}, tmp_path / "ledger.jsonl") == []


def test_thresholds_work_when_positives_are_rare():
    r = np.random.default_rng(0)
    p = r.beta(1, 300, 40000)
    y = (r.random(40000) < p).astype(int)
    cost = lambda t: ((p < t) & (y == 1)).sum() * 200 + ((p >= t) & (y == 0)).sum()
    t = best_threshold(y, p, {"rule": "cost", "cost_miss": 200, "cost_false_alarm": 1})
    assert cost(t) <= min(cost(x) for x in np.arange(0.0005, 0.05, 0.0005)) * 1.01
    f = best_threshold(y, p, {"rule": "f1_positive"})
    assert scores(y, p, f)["f1_positive"] >= max(scores(y, p, x)["f1_positive"] for x in np.arange(0.002, 0.05, 0.002)) - 0.002


def test_group_split_keeps_each_customer_on_one_side(config):
    dev, hold, _, table, _ = prepare(load(config(**{**GROUP, "split": GROUP["split"] + "\nholdout = 0.4"})))
    assert abs(len(hold) / (len(hold) + len(dev)) - 0.4) < 0.03
    assert not set(dev.customer) & set(hold.customer)
    for f in table.columns[1:]:
        assert not set(dev.customer[(table[f] == "train").values]) & set(dev.customer[(table[f] == "val").values])


def test_random_split_is_stratified_and_repeatable(config):
    c = load(config())
    dev, hold, _, table, _ = prepare(c)
    assert abs(dev.churn.mean() - hold.churn.mean()) < 0.01
    again = prepare(load(config()))
    assert again[1].equals(hold) and again[3].equals(table)


def test_too_few_positives_stops():
    with pytest.raises(ConfigError, match="太少"):
        splits._enough(pd.Series([1] * 3 + [0] * 100), "保留資料")
