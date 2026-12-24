"""獨立複驗：把工作區複製一份，換回原版檢查程式，重跑每個實驗並重訓最後的模型，和紀錄比對。不碰保留資料。"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from places import LOGS, RUNS, SKILL, VAULT


def main(run):
    src = RUNS / run
    info = json.loads((VAULT / run / "run.json").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="tmh_verify_"))
    ws, out = tmp / "ws", tmp / "out"
    shutil.copytree(src, ws, ignore=shutil.ignore_patterns("__pycache__", ".harness_log", ".claude"))
    for name in ("protocol.py", "run_experiment.py"):
        shutil.copy(SKILL / "workspace" / name, ws / "harness" / name)
    limit = info["settings"]["budget"]["seconds_each"] * 2
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": str(info["settings"]["budget"]["threads"])}
    env.pop("TMH_ROOT", None)

    def work(mode, stem):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        return subprocess.run([sys.executable, "harness/run_experiment.py", "--worker", mode, stem, str(out)], cwd=ws, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
    now = {p: version(p) for p in info["packages"]}
    if now != info["packages"]:
        print(f"注意：套件版本和建立時不同，分數可能有小差異。當時 {info['packages']}，現在 {now}")
    table = []
    for r in csv.DictReader(open(src / "experiments.csv", encoding="utf-8-sig", newline="")):
        if r["status"] != "ok":
            continue
        f = next((ws / "experiments").glob(f"{r['experiment_id']}_*.py"), None)
        p = work("cv", f.stem) if f else None
        new = json.loads((out / "result.json").read_text(encoding="utf-8")) if p and p.returncode == 0 else None
        table.append({"experiment_id": r["experiment_id"], "logged": float(r["cv_mean"]), "rerun": new and new["cv_mean"], "diff": new and round(new["cv_mean"] - float(r["cv_mean"]), 5)})
        print(table[-1], flush=True)
    pick = json.loads((src / "selection.json").read_text(encoding="utf-8"))
    p = work("final", next((ws / "experiments").glob(f"{pick['experiment_id']}_*.py")).stem)
    gap = None
    if p.returncode == 0:
        rows = pd.read_csv(ws / "data/train.csv", dtype=str)
        rows = rows.sample(min(500, len(rows)), random_state=0)
        rows.drop(columns=[info["settings"]["columns"]["target"]]).to_csv(tmp / "in.csv", index=False)
        both = []
        for k in range(2):  # 先用存檔的模型，再換成剛重訓的
            if k:
                shutil.copyfile(out / "model.joblib", ws / "models/best_model.joblib")
            subprocess.run([sys.executable, "predict.py", "--input", str(tmp / "in.csv"), "--output", str(tmp / f"{k}.csv")], cwd=ws, env=env, check=True)
            both.append(pd.read_csv(tmp / f"{k}.csv").probability.values)
        gap = float(np.abs(both[0] - both[1]).max())
    bad = [t["experiment_id"] for t in table if t["diff"] is None or abs(t["diff"]) > 0.001]
    res = {"run": run, "experiments": table, "not_reproduced": bad, "retrained_max_abs_diff": gap, "ok": not bad and gap is not None and gap < 0.01}
    (LOGS / f"{run}.verify.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"結論：{len(table) - len(bad)}/{len(table)} 個實驗重跑分數相同（容許 0.001）；重訓的模型預測最多差 {gap}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (RUNS / sys.argv[1] / "selection.json").exists():
        sys.exit("用法：verify <工作區名稱>（要先跑完並收尾）")
    sys.exit(main(sys.argv[1]))
