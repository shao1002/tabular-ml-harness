"""稽核一次執行。回傳的 problems 不是空的，score 就不肯評分。"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from places import HOME, LOGS, RUNS, VAULT, fingerprint, sha


def lines(path):
    out = []
    if Path(path).exists():
        for x in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


def outside(text, ws):
    """指令或路徑有沒有提到資料目錄裡、這個工作區以外的地方。"""
    t = re.sub(r"/+", "/", text.replace("\\", "/")).lower()
    t = re.sub(r"(?<![\w.:/])/([a-z])/", r"\1:/", t)
    home, own = str(HOME).replace("\\", "/").lower(), str(ws).replace("\\", "/").lower()
    left = re.sub(re.escape(own) + r"(?=[/\s\"']|$)", "", t).replace(home + "/venv", "")
    return home in left


def audit(run):
    ws, log = RUNS / run, HOME / "runs" / run / ".harness_log"
    info = json.loads((VAULT / run / "run.json").read_text(encoding="utf-8"))
    meta_file = LOGS / f"{run}.meta.json"
    r = {"run": run, **(json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {})}
    tools, touched, events = Counter(), [], lines(LOGS / f"{run}.jsonl")
    for d in events:
        if d.get("type") == "assistant":
            for c in d["message"]["content"]:
                if c.get("type") == "tool_use":
                    tools[c["name"]] += 1
                    text = " ".join(str(c["input"].get(k, "")) for k in ("command", "file_path", "path", "pattern"))
                    if outside(text, ws):
                        touched.append(text[:200])
        elif d.get("type") == "result":
            u = d.get("usage", {})
            r.update(turns=d.get("num_turns"), cost_usd_list_price=round(d.get("total_cost_usd") or 0, 2), output_tokens=u.get("output_tokens"),
                     denied=len(d.get("permission_denials", [])), final_message=d.get("result", ""))
    guard, box, gate = (lines(log / f"{n}.jsonl") for n in ("guard", "sandbox", "stop_gate"))
    now = fingerprint(ws)
    seal = json.loads((log / "records.json").read_text(encoding="utf-8")) if (log / "records.json").exists() else {"files": {}, "sandbox": False}
    ours = [ws / "experiments.csv", ws / "selection.json", *(ws / "models").glob("*")]
    rewritten = sorted({f.relative_to(ws).as_posix() for f in ours if f.is_file() and seal["files"].get(f.relative_to(ws).as_posix()) != sha(f)} | {k for k in seal["files"] if not (ws / k).exists()})
    exp = ws / "experiments.csv"
    items = list(csv.DictReader(open(exp, encoding="utf-8-sig", newline=""))) if exp.exists() else []
    r.update(tool_calls=dict(tools), guard_checks=len(guard), guard_blocked=[f"{g['blocked']}｜{g.get('action', '')}" for g in guard if g["blocked"]], sandbox_blocked=box,
             mentions_outside=touched, protected_changed=sorted(k for k in {*now, *info["files"]} if now.get(k) != info["files"].get(k)),
             experiments=len(items), failed_experiments=sum(i["status"] != "ok" for i in items), acceptance=gate, accepted=bool(gate) and gate[-1]["passed"])
    if "denied" in r:  # Claude Code 的數字包含 guard 擋下的，扣掉才是它自己拒絕的
        r["refused_by_claude_code"] = max(0, r.pop("denied") - len(r["guard_blocked"]))
    r["problems"] = (["沒有通過收工驗收"] if not r["accepted"] else []) + ([f"受保護的檔案被改過：{r['protected_changed']}"] if r["protected_changed"] else [])
    if rewritten:
        r["problems"].append(f"實驗紀錄或模型不是由檢查程式寫入的：{rewritten}")
    if events and not guard:
        r["problems"].append("動作檢查（guard）沒有執行過，hook 可能沒生效")
    if not seal["files"]:
        r["problems"].append("沒有任何由檢查程式寫入的實驗紀錄")
    elif events and not seal["sandbox"]:
        r["problems"].append("Python 沙盒沒有生效；重跑 setup 後建新的工作區")
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"{run}.audit.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return r


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (VAULT / sys.argv[1] / "run.json").exists():
        sys.exit("用法：audit <工作區名稱>")
    r = audit(sys.argv[1])
    print(json.dumps({k: v for k, v in r.items() if k != "final_message"}, ensure_ascii=False, indent=1))
    print("結論：" + ("；".join(r["problems"]) if r["problems"] else "沒有發現問題，可以 verify 或 score"))
    if r["guard_blocked"] or r["sandbox_blocked"]:
        print("有動作被擋下，請看上面的 guard_blocked、sandbox_blocked 是誤擋還是真的越界")
