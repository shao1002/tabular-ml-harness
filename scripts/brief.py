"""把設定檔填進任務書樣板。"""
import re

from places import SKILL

METHOD = {"time": "照時間往前滾動：用較早的資料訓練，驗證緊接著的下一段", "group": "依對象分組：同一個對象的所有列只會在同一邊", "stratified": "隨機分層：每折的正類比例相同"}
INNER = {"time": "照時間", "group": "照對象分組", "stratified": "分層"}


def render(c, facts):
    t, col, s, m, thr, b = (c[k] for k in ("task", "columns", "split", "metrics", "threshold", "budget"))
    line = lambda k, v: f"| {k} | {str(v).replace('|', '／')} |"
    rows = [line("要回答的問題", t["question"]), line("會怎麼用", t["use_case"]),
            line("開發資料", f"`data/train.csv`，{facts['dev_rows']:,} 列，正類占 {facts['dev_rate']:.1%}"),
            line("答案欄", f"`{col['target']}`，1 ＝ 原始值「{col['positive']}」（正類）"),
            line("識別欄", f"`{col['id']}`" + (f"；同一個對象看 `{col['group']}`" if col["group"] else ""))]
    if col["time"]:
        rows.append(line("時間欄", f"`{col['time']}`" + (f"，答案要再過 {col['label_lag']} 天（或同單位）才知道" if col["label_lag"] else "")))
    rows += [line("驗證方式", f"{len(facts['folds'])} 折，{METHOD[s['method']]}。已算好放在 `data/folds.csv`"),
             line("保留資料", f"另有 {facts['holdout_rows']:,} 列不在這個工作目錄，特徵和答案你都看不到，也不要找。最後由別人拿你的模型去評一次分"),
             line("主要指標", {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC（以 Average Precision 計算）"}[m["primary"]] + "，用來比較實驗和選模型"),
             line("次要指標", "另一個排序指標、正類 F1、Macro F1、Balanced Accuracy、Brier（機率準不準）"),
             line("運算", f"CPU，執行緒最多 {b['threads']} 個；隨機種子 {s['seed']}")]
    if c["data"]["new"]:
        rows.insert(3, line("新資料", "`data/new.csv`，沒有答案，收尾時會自動預測"))
    known = [f"- 已移除 `{k}`：{v}" for k, v in facts["removed"].items()] + [f"- {x}" for x in [*facts["notes"], *t["facts"]]]
    if s["why_ignore_time"]:
        known.append(f"- 有時間欄但不照時間切：{s['why_ignore_time']}")
    extra = []
    if s["method"] == "time":
        extra.append(f"- 正類比例隨 `{col['time']}` 怎麼變。時間不夠長，就分不出季節和趨勢，不要下定論。")
    if c["data"]["new"]:
        extra.append("- `data/new.csv` 和訓練資料差在哪：沒看過的類別、超出範圍的數字、缺值比例。只用來檢查會不會出錯，不能拿來挑特徵或調參數。")
    fill = {
        "name": t["name"], "task_table": "\n".join(rows), "facts": "事先知道的事：\n\n" + "\n".join(known) + "\n" if known else "",
        "eda_extra": "".join(x + "\n" for x in extra), "no_use": f"（`{col['id']}`" + (f"、`{col['group']}`" if col["group"] else "") + "）",
        "inner_split": INNER[s["method"]],
        "threshold_text": "取驗證預測上正類 F1 最高的值" if thr["rule"] == "f1_positive" else f"取總代價最低的值（漏抓一個算 {thr['cost_miss']}，誤報一個算 {thr['cost_false_alarm']}）",
        "extra": "- `## 額外問題`：逐題回答下面的問題，每題附數字。\n" + "".join(f"  {i}. {q}\n" for i, q in enumerate(t["extra_questions"], 1)) if t["extra_questions"] else "",
        **{k: m[k] for k in ("min_gain", "tolerance", "max_gap")}, **{k: b[k] for k in ("min_experiments", "max_experiments", "seconds_each", "seconds_total")}}
    text = (SKILL / "templates/task_brief.md").read_text(encoding="utf-8")
    text = re.sub(r"\{\{(\w+)\}\}", lambda x: str(fill[x[1]]), text)
    return re.sub(r"\n{3,}", "\n\n", text)
