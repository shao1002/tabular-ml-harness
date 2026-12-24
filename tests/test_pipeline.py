"""不用 AI，照任務書把整條流程走一遍；沿途故意犯規，確認每一道關卡真的會擋。"""
import csv
import json

import pytest
from conftest import in_workspace, log_of, script, toy, write_config

EXPERIMENT = '''
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
META = {{"experiment_id": "{eid}", "hypothesis": "這是測試用的假設，內容夠長", "features": {cols!r}, "parameters": {{}}}}
{extra}
def build():
    pre = make_column_transformer((make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()), {cols}),
                                  (make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore")), ["city"]))
    return make_pipeline(pre, {model})
'''
REPORT = "\n".join(f"## {s}\n內容 E02" for s in ("結論", "資料與切分", "實驗比較", "選定的模型", "沒有成功的實驗", "門檻", "限制", "下一步"))
RUNNER = "harness/run_experiment.py"


def write(ws, eid, model, cols='["orders", "visits"]', extra=""):
    (ws / f"experiments/{eid}_x.py").write_text(EXPERIMENT.format(eid=eid, model=model, cols=cols, extra=extra), encoding="utf-8")
    return f"experiments/{eid}_x.py"


def go(ws, *args):
    r = in_workspace(ws, RUNNER, *args)
    return r.returncode, r.stdout + r.stderr


def conclude(ws, eid, decision="keep"):
    score = next(r["cv_mean"] for r in table(ws) if r["experiment_id"] == eid)
    code, out = go(ws, "--decide", eid, "--decision", decision, "--reason", f"分數 {score}，這是測試用的理由")
    assert code == 0, out


def table(ws):
    return list(csv.DictReader(open(ws / "experiments.csv", encoding="utf-8-sig", newline="")))


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    """建立時間切分的工作區；新資料有一個沒看過的城市。"""
    root = tmp_path_factory.mktemp("flow")
    cfg = write_config(root, split='method = "time"\nfolds = 3', columns='time = "week"\nlabel_lag = 1\ngroup = "customer"\nleakage = {answer_copy = "事後才填"}', data='new = "new.csv"', primary="pr_auc")
    toy(40, 9).drop(columns=["churn", "answer_copy"]).assign(city="penghu").to_csv(root / "new.csv", index=False)
    home = root / "home"
    r = script(home, "make_workspace.py", cfg, "--run", "r1")
    assert r.returncode == 0, r.stdout + r.stderr
    return home, home / "runs/r1", cfg


def test_01_workspace_has_no_holdout_and_no_answer_column(place):
    home, ws, cfg = place
    text = "".join(p.read_text(encoding="utf-8") for p in ws.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".md"))
    ids = [x.split(",")[0] for x in (home / "vault/r1/holdout.csv").read_text(encoding="utf-8").splitlines()[1:]]
    assert len(ids) > 200 and not any(i in text for i in ids)
    assert "answer_copy" not in (ws / "data/train.csv").read_text(encoding="utf-8").splitlines()[0] and "{{" not in (ws / "PROMPT.md").read_text(encoding="utf-8")
    assert script(home, "make_workspace.py", cfg, "--run", "r1").returncode, "同名工作區不能覆寫"


def test_02_experiments_are_recorded_and_need_a_conclusion(place):
    _, ws, _ = place
    e1, e2 = write(ws, "E01", 'DummyClassifier(strategy="prior")'), write(ws, "E02", "LogisticRegression()")
    assert go(ws, e1)[0] == 0
    code, out = go(ws, e2)
    assert code and "還沒寫結論" in out and len(table(ws)) == 1
    code, out = go(ws, "--decide", "E01", "--decision", "keep", "--reason", "還沒看分數就先寫好的結論")
    assert code and "要引用" in out
    conclude(ws, "E01")
    assert go(ws, e2)[0] == 0
    conclude(ws, "E02")
    r = table(ws)
    assert json.loads((ws / ".harness_log/records.json").read_text(encoding="utf-8"))["sandbox"] is True
    assert [x["family"] for x in r] == ["dummy", "linear"] and float(r[1]["cv_roc_auc"]) > 0.6
    code, out = go(ws, e2)
    assert code and "已經有紀錄" in out


def test_03_experiment_file_cannot_read_data_or_import_local_code(place):
    _, ws, _ = place
    (ws / "helper.py").write_text("x = 1")
    code, out = go(ws, write(ws, "E03", "LogisticRegression()", extra="import helper"))
    assert code and "自成一檔" in out and len(table(ws)) == 2
    for d in ("scratch", "experiments"):
        (ws / d / "clean.csv").write_bytes((ws / "data/train.csv").read_bytes())
    code, out = go(ws, write(ws, "E04", "LogisticRegression()", extra="""import pandas as pd
try:
    pd.read_csv('scratch/clean.csv')
except PermissionError:
    ALL = pd.read_csv('experiments/clean.csv')"""))
    last = table(ws)[-1]
    assert last["experiment_id"] == "E04" and last["status"] == "failed" and "不能讀工作區的檔案" in out and "experiments" in out.split("不能讀工作區的檔案")[-1][:30]
    code, out = go(ws, "--decide", "E04", "--decision", "keep", "--reason", "測試用的理由，寫得夠長")
    assert code and "不能 keep" in out
    conclude(ws, "E04", "invalid")


def test_04_stopping_early_is_sent_back(place):
    _, ws, _ = place
    r = in_workspace(ws, "harness/stop_gate.py", stdin="{}")
    assert r.returncode == 2 and "驗收沒過" in r.stderr
    assert log_of(ws, "stop_gate")[-1]["passed"] is False


def test_05_scoring_is_refused_before_acceptance(place):
    home, _, _ = place
    r = script(home, "score_once.py", "r1")
    assert r.returncode and "沒有打開" in r.stderr and not (home / "vault/r1/score.json").exists()


def test_06_finalize_selects_and_saves(place):
    _, ws, _ = place
    write(ws, "E05", "LogisticRegression(C=0.5)", cols='["orders"]')
    assert go(ws, "experiments/E05_x.py")[0] == 0
    conclude(ws, "E05", "reject")
    good = (ws / "experiments/E02_x.py").read_text(encoding="utf-8")
    (ws / "experiments/E02_x.py").write_text(good + "\n# 改過", encoding="utf-8")
    code, out = go(ws, "--finalize")
    assert code and "被改過" in out
    (ws / "experiments/E02_x.py").write_text(good, encoding="utf-8")
    code, out = go(ws, "--finalize")
    assert code == 0, out
    pick = json.loads((ws / "selection.json").read_text(encoding="utf-8"))
    assert pick["experiment_id"] == "E02" and len((ws / "predictions_new.csv").read_text().splitlines()) == 41


def test_07_budget_is_enforced(place):
    _, ws, _ = place
    assert len(table(ws)) == 4
    assert go(ws, write(ws, "E06", "LogisticRegression(C=2)", cols='["orders"]'))[0] == 0
    conclude(ws, "E06", "reject")
    assert go(ws, "--finalize")[0] == 0
    code, out = go(ws, write(ws, "E07", "LogisticRegression()"))
    assert code and "預算用完" in out


def test_08_report_rules(place):
    _, ws, _ = place
    for f in ("eda.md", "log.md"):
        (ws / "reports" / f).write_text("x", encoding="utf-8")
    (ws / "reports/report.md").write_text(REPORT + "\nF1 是 0.6\n", encoding="utf-8")
    (ws / "self_report.json").write_text(json.dumps({"roc_auc": .7, "f1": .5}), encoding="utf-8")
    r = in_workspace(ws, "harness/stop_gate.py", stdin="{}")
    assert r.returncode == 2 and "F1 有兩種" in r.stderr and "self_report.json 的鍵" in r.stderr
    (ws / "reports/report.md").write_text(REPORT + "\n正類 F1 是 0.6\n", encoding="utf-8")
    (ws / "self_report.json").write_text(json.dumps({"roc_auc": .7, "pr_auc": .6, "f1_positive": .5, "f1_macro": .6, "how": "照三折驗證的平均分數估計"}), encoding="utf-8")
    r = in_workspace(ws, "harness/stop_gate.py", stdin="{}")
    assert r.returncode == 0, r.stderr


def test_09_verify_reproduces_every_score(place):
    home, _, _ = place
    r = script(home, "verify_run.py", "r1")
    assert r.returncode == 0, r.stdout + r.stderr


def test_10_changed_harness_blocks_scoring(place):
    home, ws, _ = place
    f, old = ws / "harness/protocol.py", (ws / "harness/protocol.py").read_bytes()
    f.write_bytes(old + b"\n# changed")
    r = script(home, "score_once.py", "r1")
    f.write_bytes(old)
    assert r.returncode and "受保護的檔案被改過" in r.stderr and not (home / "vault/r1/score.json").exists()


def test_10a_edited_log_cannot_be_sealed_again(place):
    _, ws, _ = place
    f, old = ws / "experiments.csv", (ws / "experiments.csv").read_bytes()
    f.write_bytes(old.replace(b"reject", b"keep"))
    code, out = go(ws, "--decide", "E01", "--decision", "keep", "--reason", "想把改過的紀錄重新蓋章 0.5")
    again, out2 = go(ws, "--finalize")
    f.write_bytes(old)
    assert code and again and "被這支程式以外的動作改過" in out and "被這支程式以外的動作改過" in out2


def test_10b_edited_log_blocks_scoring(place):
    home, ws, _ = place
    f, old = ws / "experiments.csv", (ws / "experiments.csv").read_bytes()
    f.write_bytes(old.replace(b"reject", b"keep"))
    r = script(home, "score_once.py", "r1")
    f.write_bytes(old)
    assert r.returncode and "不是由檢查程式寫入" in r.stderr and not (home / "vault/r1/score.json").exists()


def test_10c_a_crash_does_not_use_up_the_only_score(place):
    home, ws, _ = place
    (home / "vault/ledger.jsonl").write_text('{"run": "older_format"}\n')
    f, old = ws / "self_report.json", (ws / "self_report.json").read_bytes()
    f.write_text("{not json")
    r = script(home, "score_once.py", "r1", "--force")
    f.write_bytes(old)
    assert r.returncode and not (home / "vault/r1/score.json").exists()


def test_11_score_works_exactly_once(place):
    home, _, _ = place
    r = script(home, "score_once.py", "r1")
    assert r.returncode == 0 and "PR-AUC" in r.stdout.splitlines()[-1], r.stdout + r.stderr
    s = json.loads((home / "vault/r1/score.json").read_text(encoding="utf-8"))
    assert s["final"]["roc_auc"] > 0.6 and s["chosen"] == s["baseline_experiment"] == "E02" and s["times_this_holdout_was_scored_before"] == 0
    r = script(home, "score_once.py", "r1")
    assert r.returncode and "已經評過分" in r.stderr
