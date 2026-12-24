"""唯一能寫入 experiments.csv、selection.json 和 models/ 的程式。

  python harness/run_experiment.py experiments/E03_名稱.py         跑一個實驗，自動記錄
  python harness/run_experiment.py --decide E03 --decision keep|reject|invalid --reason "依據的分數；下一步"
  python harness/run_experiment.py --status                       目前最佳、剩餘預算、還差什麼
  python harness/run_experiment.py --finalize                     照固定規則選模型，用全部開發資料重訓並存檔

實驗檔要自成一檔：不能匯入工作區裡的其他程式，也不能讀工作區裡的任何檔案。內容要有：
  META = {"experiment_id": "E03", "hypothesis": "改什麼、為什麼可能有效", "features": "用了哪些欄位或特徵", "parameters": {...}}
  def build(): 回傳還沒訓練的 sklearn Pipeline，輸入是 load_train() 給的 X，要有 predict_proba

decision：keep 值得留、reject 沒有幫助（仍然是有效的紀錄）、invalid 程式寫錯所以分數不算數。
"""
import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "experiments")]
LOG = ROOT / "experiments.csv"
TASK = json.loads((ROOT / "harness/task.json").read_text(encoding="utf-8"))
M, B = TASK["metrics"], TASK["budget"]
FIELDS = ["experiment_id", "family", "model", "hypothesis", "features", "parameters", "status", "metric", "train_score", "cv_mean", "cv_std", "fold_scores", "gap",
          "cv_roc_auc", "cv_pr_auc", "oof_threshold", "oof_f1_positive", "oof_f1_macro", "oof_balanced_accuracy", "oof_accuracy", "oof_brier",
          "runtime", "improvement", "flags", "decision", "reason", "code_sha", "finished_at"]


def rows():
    if not LOG.exists():
        return []
    with open(LOG, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def intact():
    """動筆之前先確認紀錄還是自己上次寫的樣子，不然改過的分數會被當成真的再蓋一次章。"""
    seals = ROOT / ".harness_log/records.json"
    known = json.loads(seals.read_text(encoding="utf-8"))["files"].get("experiments.csv") if seals.exists() else None
    if known != (hashlib.sha256(LOG.read_bytes()).hexdigest() if LOG.exists() else None):
        sys.exit("experiments.csv 被這支程式以外的動作改過，不能再記錄。把它還原成原樣才能繼續")


def save(items):
    with open(LOG, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(items)
    seal()


def seal():
    """記下自己寫的檔案的雜湊。稽核時不符，就代表有人繞過這支程式改過。"""
    files = [LOG, ROOT / "selection.json", *(ROOT / "models").glob("*")]
    (ROOT / ".harness_log").mkdir(exist_ok=True)
    (ROOT / ".harness_log/records.json").write_text(json.dumps({
        "sandbox": bool(os.environ.get("TMH_ROOT")) and "tmh_sandbox" in sys.modules,
        "files": {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}}, indent=1), encoding="utf-8")


def sha16(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def scored(items):
    return [r for r in items if r["status"] == "ok" and r["decision"] != "invalid"]


def better(new, old):
    """明顯改善：平均高出 min_gain，而且過半的折都比較好。"""
    a, b = (list(map(float, r["fold_scores"].split("|"))) for r in (new, old))
    return round(float(new["cv_mean"]) - float(old["cv_mean"]), 4) >= M["min_gain"] and sum(u > v for u, v in zip(a, b)) > len(a) / 2


def stale(items):
    """最近連續幾個實驗沒有明顯改善。基準的兩種模型不算。"""
    top, n = None, 0
    for r in items:
        if r["family"] == "dummy" or r["status"] == "ok" and r["decision"] == "invalid":
            continue
        if r["status"] == "ok" and (top is None or better(r, top)):
            top, n = r, 0
        else:
            n += 1
    return n


def spent(items):
    return sum(float(r["runtime"] or 0) for r in items)


def used_up(items):
    return len(items) >= B["max_experiments"] or spent(items) >= B["seconds_total"]


def status(items):
    ok = [r for r in scored(items) if r["family"] != "dummy"]
    print(f"已用 {len(items)}/{B['max_experiments']} 個實驗、{spent(items):.0f}/{B['seconds_total']} 秒；連續 {stale(items)} 個沒有明顯改善")
    if ok:
        b = max(ok, key=lambda r: float(r["cv_mean"]))
        print(f"目前最高分 {b['experiment_id']}（{b['model']}）{b['metric']} = {b['cv_mean']} ± {b['cv_std']}，gap {b['gap']}。最後選哪一個由 --finalize 照固定規則決定")
    need = [f"還要 {B['min_experiments'] - len(items)} 個實驗才能收尾"] if len(items) < B["min_experiments"] and not used_up(items) else []
    need += [f"缺少 {n} 基準" for f, n in (("dummy", "Dummy"), ("linear", "線性模型")) if f not in {r["family"] for r in scored(items)}]
    print("；".join(need) if need else "可以執行 --finalize 收尾，也可以在預算內繼續實驗")


def local_imports(path):
    """實驗檔若匯入工作區的其他程式，之後那支程式一改，紀錄就對不上。"""
    names = {p.stem for p in ROOT.rglob("*.py")} | {p.name for p in ROOT.iterdir() if p.is_dir()}
    used = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        used |= {a.name.split(".")[0] for a in n.names} if isinstance(n, ast.Import) else {(n.module or "").split(".")[0]} if isinstance(n, ast.ImportFrom) else set()
    return sorted(used & names)


def meta(path):
    """只讀 META，不執行實驗檔（實驗檔壞掉也要能記錄）。"""
    for n in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "META":
            return ast.literal_eval(n.value)
    sys.exit("實驗檔缺少 META（要寫成可以直接讀取的字典常數）")


def no_side_reads():
    """協定已經把資料讀好了。實驗檔再自己去讀工作區的檔案（包括先前另存的副本），就可能把驗證折的答案帶進訓練。只放行載入程式。"""
    at = lambda p: os.path.normcase(os.path.abspath(p))
    root, fine = at(ROOT) + os.sep, (at(ROOT / "experiments") + os.sep, at(ROOT / "harness") + os.sep)

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, os.PathLike)) and not (isinstance(args[1], str) and set(args[1]) & set("wax") and "+" not in args[1]):
            p = at(args[0])
            if p.startswith(root) and not (p.startswith(fine) and p.endswith((".py", ".pyc"))):
                raise PermissionError(f"[protocol] 實驗檔不能讀工作區的檔案（{p[len(root):]}）；要用的資料由 fit 傳入")
    sys.addaudithook(hook)


def worker(mode, stem, out):
    """在子程序裡執行 agent 寫的程式，結果只寫到暫存目錄，由外層搬進來。"""
    warnings.filterwarnings("ignore")
    import joblib
    import numpy as np
    import pandas as pd
    from protocol import best_threshold, family, folds, load_train, ranking, scores
    out = Path(out)
    np.random.seed(TASK["seed"])
    X, y, kind = load_train(with_kind=True)
    cuts = list(folds())
    no_side_reads()
    mod = importlib.import_module(stem)
    if mode == "final":
        model = mod.build().fit(X, y)
        joblib.dump(model, out / "model.joblib", compress=3)
        (out / "schema.json").write_text(json.dumps(kind, ensure_ascii=False), encoding="utf-8")
        return
    if mode == "importance":  # 用最後一折：打亂一欄，看主要指標掉多少
        a, b = cuts[-1]
        model, rng = mod.build().fit(X.iloc[a], y.iloc[a]), np.random.default_rng(TASK["seed"])
        b = rng.choice(b, min(len(b), 5000), replace=False)
        V, t = X.iloc[b].reset_index(drop=True), y.iloc[b].values
        base, table = ranking(t, model.predict_proba(V)[:, 1])[M["primary"]], []
        for c in V:
            drop = []
            for _ in range(3):
                W = V.copy()
                W[c] = V[c].values[rng.permutation(len(V))]
                drop.append(base - ranking(t, model.predict_proba(W)[:, 1])[M["primary"]])
            table.append({"column": c, "drop_mean": round(float(np.mean(drop)), 5), "drop_std": round(float(np.std(drop)), 5)})
        pd.DataFrame(table).sort_values("drop_mean", ascending=False).to_csv(out / "importance.csv", index=False)
        return
    train, val, oof, model = [], [], [], None
    for k, (a, b) in enumerate(cuts):
        model = mod.build()
        model.fit(X.iloc[a], y.iloc[a])
        train.append(ranking(y.iloc[a], model.predict_proba(X.iloc[a])[:, 1])[M["primary"]])
        p = model.predict_proba(X.iloc[b])[:, 1]
        val.append(ranking(y.iloc[b], p))
        oof.append(pd.DataFrame({TASK["columns"]["id"]: X[TASK["columns"]["id"]].iloc[b].values, "fold": k + 1, "y": y.iloc[b].values, "p": p}))
    o = pd.concat(oof)
    o.to_csv(out / "oof.csv", index=False)
    t = best_threshold(o.y.values, o.p.values, TASK["threshold"])
    s, main, r = scores(o.y, o.p, t), [v[M["primary"]] for v in val], lambda v: round(float(v), 4)
    last = model.steps[-1][1] if hasattr(model, "steps") else model
    (out / "result.json").write_text(json.dumps({
        "family": family(model), "model": type(last).__name__, "metric": M["primary"], "train_score": r(np.mean(train)), "cv_mean": r(np.mean(main)), "cv_std": r(np.std(main)),
        "fold_scores": "|".join(f"{v:.4f}" for v in main), "gap": r(np.mean(train) - np.mean(main)), "cv_roc_auc": r(np.mean([v["roc_auc"] for v in val])),
        "cv_pr_auc": r(np.mean([v["pr_auc"] for v in val])), "oof_threshold": t, **{f"oof_{k}": r(s[k]) for k in ("f1_positive", "f1_macro", "balanced_accuracy", "accuracy", "brier")}}), encoding="utf-8")


def spawn(mode, stem, out, limit):
    """回傳（狀態、錯誤訊息）。輸出寫到檔案：平行運算的子程序會占住管線，用管線接的話逾時停不下來。"""
    said = out / "output.txt"
    with open(said, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, __file__, "--worker", mode, stem, str(out)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, start_new_session=os.name != "nt")
        try:
            p.wait(limit)
        except subprocess.TimeoutExpired:
            if os.name == "nt":  # 連同它開的子程序一起停
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return "timeout", f"超過 {limit:.0f} 秒"
    return ("failed", said.read_text(encoding="utf-8", errors="replace")[-1500:]) if p.returncode else ("ok", "")


def run(path):
    intact()
    path, items = Path(path).resolve(), rows()
    if path.parent != ROOT / "experiments" or not re.fullmatch(r"E\d\d_[A-Za-z0-9_]+\.py", path.name) or not path.exists():
        sys.exit("實驗檔要放在 experiments/，檔名像 E03_lightgbm.py")
    m = meta(path)
    eid = m.get("experiment_id", "")
    if eid != path.name[:3]:
        sys.exit(f"META 的 experiment_id（{eid}）和檔名（{path.name[:3]}）不同")
    if any(r["experiment_id"] == eid for r in items):
        sys.exit(f"{eid} 已經有紀錄，請用新的編號")
    if items and not items[-1]["decision"]:
        sys.exit(f"{items[-1]['experiment_id']} 還沒寫結論；先用 --decide 記錄，再跑下一個")
    if used_up(items):
        sys.exit("預算用完了，執行 --finalize 收尾")
    if len(str(m.get("hypothesis", ""))) < 10:
        sys.exit("hypothesis 太短：寫出改什麼、為什麼可能有效")
    if local_imports(path):
        sys.exit(f"實驗檔要自成一檔，不能匯入工作區的程式：{', '.join(local_imports(path))}。把需要的函式複製進來")
    tmp, t0 = Path(tempfile.mkdtemp(prefix="tmh_")), time.time()
    state, err = spawn("cv", path.stem, tmp, min(B["seconds_each"], B["seconds_total"] - spent(items)))
    row = {**dict.fromkeys(FIELDS, ""), "experiment_id": eid, "hypothesis": m["hypothesis"], "features": m.get("features", ""),
           "parameters": json.dumps(m.get("parameters", {}), ensure_ascii=False, default=str), "status": state, "runtime": round(time.time() - t0, 1),
           "code_sha": sha16(path), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if state == "ok":
        row.update(json.loads((tmp / "result.json").read_text(encoding="utf-8")))
        (ROOT / "artifacts/oof").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp / "oof.csv", ROOT / f"artifacts/oof/{eid}.csv")
        old, flags = [r for r in scored(items) if r["family"] != "dummy"], []
        if row["gap"] > M["max_gap"]:
            flags.append(f"過擬合：gap 超過 {M['max_gap']}")
        if row["cv_std"] > M["max_std"]:
            flags.append(f"不穩定：各折標準差超過 {M['max_std']}")
        if old:
            b = max(old, key=lambda r: float(r["cv_mean"]))
            row["improvement"] = round(row["cv_mean"] - float(b["cv_mean"]), 4)
            flags.append(("明顯改善" if better(row, b) else "沒有明顯改善") + f"（和 {b['experiment_id']} 比）")
        row["flags"] = "；".join(flags)
    shutil.rmtree(tmp, ignore_errors=True)
    if rows() != items:
        sys.exit(f"{eid} 沒有記錄：跑的期間 experiments.csv 變了。一次只能跑一個實驗，請重跑")
    items.append(row)
    save(items)
    print(json.dumps({k: row[k] for k in FIELDS if row[k] != "" and k not in ("hypothesis", "features", "parameters", "code_sha")}, ensure_ascii=False, indent=1))
    if err:
        print(err)
    status(items)
    print(f'下一步：python harness/run_experiment.py --decide {eid} --decision keep|reject|invalid --reason "寫出上面的分數，加上怎麼解讀、下一步"')


def decide(eid, decision, reason):
    intact()
    items = rows()
    r = next((r for r in items if r["experiment_id"] == eid), None)
    if r is None or not decision:
        sys.exit(f"找不到 {eid}，或沒有給 --decision")
    if decision == "keep" and r["status"] != "ok":
        sys.exit("沒有跑成功的實驗不能 keep")
    if len(reason) < 10:
        sys.exit("reason 太短：寫出依據的分數與下一步")
    if r["status"] == "ok" and not any(abs(float(x) - float(r["cv_mean"])) < 0.0011 for x in re.findall(r"\d*\.\d+|\d+", reason)):
        sys.exit(f"reason 要引用這個實驗的分數（{r['metric']} = {r['cv_mean']}），確定看過結果才下結論")
    r["decision"], r["reason"] = decision, reason
    save(items)
    status(items)


def finalize():
    from protocol import select
    intact()
    items = rows()
    if any(not r["decision"] for r in items):
        sys.exit("還有實驗沒寫結論")
    if len(items) < B["min_experiments"] and not used_up(items):
        sys.exit(f"至少要 {B['min_experiments']} 個實驗，現在 {len(items)} 個")
    base = next((r for r in scored(items) if r["family"] == "linear"), None)
    if base is None or not any(r["family"] == "dummy" for r in scored(items)):
        sys.exit("缺少 Dummy 或線性模型基準")
    for r in scored(items):
        f = next((ROOT / "experiments").glob(f"{r['experiment_id']}_*.py"), None)
        if f is None or sha16(f) != r["code_sha"]:
            sys.exit(f"{r['experiment_id']} 的實驗檔在跑完之後被改過或不見了，紀錄的分數不屬於現在的程式。還原它，改過的版本另存新編號重跑")
    win, why = select(items, M)
    (ROOT / "models").mkdir(exist_ok=True)
    for r, name in ((win, "best"), (base, "baseline")):
        f = next((ROOT / "experiments").glob(f"{r['experiment_id']}_*.py"))
        tmp = Path(tempfile.mkdtemp(prefix="tmh_"))
        for mode in ("final", "importance") if name == "best" else ("final",):
            state, err = spawn(mode, f.stem, tmp, 2 * B["seconds_each"])
            if state != "ok":
                sys.exit(f"{r['experiment_id']} {mode} 失敗：{err}")
        shutil.copyfile(tmp / "model.joblib", ROOT / f"models/{name}_model.joblib")
        if name == "best":
            shutil.copyfile(tmp / "schema.json", ROOT / "models/schema.json")
            shutil.copyfile(tmp / "importance.csv", ROOT / "reports/importance.csv")
        shutil.rmtree(tmp, ignore_errors=True)
    pick = {"experiment_id": win["experiment_id"], "model": win["model"], "family": win["family"], "metric": win["metric"], "cv_mean": float(win["cv_mean"]), "cv_std": float(win["cv_std"]),
            "threshold": float(win["oof_threshold"]), "threshold_rule": TASK["threshold"]["rule"], "baseline": base["experiment_id"], "baseline_threshold": float(base["oof_threshold"]),
            "experiments": len(items), "considered": why}
    (ROOT / "selection.json").write_text(json.dumps(pick, ensure_ascii=False, indent=1), encoding="utf-8")
    seal()
    if TASK["has_new"]:
        r = subprocess.run([sys.executable, "predict.py", "--input", "data/new.csv", "--output", "predictions_new.csv"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            sys.exit("新資料預測失敗：" + r.stderr[-800:])
    print(json.dumps(pick, ensure_ascii=False, indent=1))
    print("模型已存檔。寫好 reports/report.md 與 self_report.json 後就可以結束，結束時會自動驗收")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:5])
        sys.exit()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("path", nargs="?")
    a.add_argument("--decide"); a.add_argument("--decision", choices=["keep", "reject", "invalid"]); a.add_argument("--reason", default="")
    a.add_argument("--status", action="store_true"); a.add_argument("--finalize", action="store_true")
    o = a.parse_args()
    if o.decide:
        decide(o.decide, o.decision, o.reason)
    elif o.finalize:
        finalize()
    elif o.path:
        run(o.path)
    else:
        status(rows())
