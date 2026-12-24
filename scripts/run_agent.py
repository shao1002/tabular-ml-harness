"""用無頭模式啟動一個全新脈絡的 Claude Code agent：只看得到任務書和工作區，留下完整執行紀錄。會用到你的 Claude 額度。"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from places import HOME, LOGS, RUNS, VAULT, VENV, venv_python

# 只開放需要的指令，其他一律自動拒絕；不使用跳過權限的旗標
ALLOW = ["Read", "Write", "Edit", "Glob", "Grep"] + [f"Bash({c} *)" for c in (
    "python", "pytest", "timeout", "ls", "cat", "head", "tail", "wc", "mkdir", "grep", "find", "sed", "cp", "mv", "echo", "cd", "sort", "diff")]


def command(ws, model, effort, settings_file):
    # 你自己的全域指示、記憶、MCP、skill 都不載入，結果才不會因人而異
    own = [str(Path.home() / ".claude/CLAUDE.md"), "**/.claude/CLAUDE.md", *(str(p / "CLAUDE.md") for p in ws.parents)]
    settings = {"claudeMdExcludes": [p.replace("\\", "/") for p in own], "autoMemoryEnabled": False}
    settings_file.write_text(json.dumps(settings), encoding="utf-8")
    return [shutil.which("claude"), "-p", "--model", model, "--effort", effort, "--setting-sources", "project", "--strict-mcp-config", "--disable-slash-commands",
            "--tools", "Bash,Read,Write,Edit,Glob,Grep", "--permission-mode", "acceptEdits", "--output-format", "stream-json", "--verbose",
            "--settings", str(settings_file), "--allowedTools", *ALLOW]


def environment(ws, info):
    threads = str(info["settings"]["budget"]["threads"])
    closed = [str(HOME), *info["source"]]
    return {**os.environ, "PATH": f"{venv_python().parent}{os.pathsep}{os.environ['PATH']}", "VIRTUAL_ENV": str(VENV), "TMH_ROOT": str(ws), "TMH_CLOSED": os.pathsep.join(closed),
            "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": threads, "LOKY_MAX_CPU_COUNT": threads,
            "BASH_DEFAULT_TIMEOUT_MS": "1200000", "BASH_MAX_TIMEOUT_MS": "1200000", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run"); a.add_argument("--model", required=True); a.add_argument("--effort", default="high"); a.add_argument("--hours", type=float, default=3)
    o = a.parse_args()
    ws, log = RUNS / o.run, LOGS / f"{o.run}.jsonl"
    if not ws.exists():
        sys.exit(f"找不到工作區 {ws}，先執行 new")
    if log.exists() and '"type":"assistant"' in log.read_text(encoding="utf-8").replace('": "', '":"'):
        sys.exit(f"{o.run} 已經跑過（{log}）。要重跑請用 new 建一個新名稱的工作區")
    if not shutil.which("claude"):
        sys.exit("找不到 claude 指令，請先安裝並登入 Claude Code CLI")
    info = json.loads((VAULT / o.run / "run.json").read_text(encoding="utf-8"))
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd, t0 = command(ws, o.model, o.effort, LOGS / f"{o.run}.settings.json"), time.time()
    meta = {"run": o.run, "model": o.model, "effort": o.effort, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"啟動 {o.run}（{o.model}），紀錄寫在 {log}", flush=True)
    with open(ws / "PROMPT.md", encoding="utf-8") as fin, open(log, "w", encoding="utf-8") as fout, open(log.with_suffix(".err"), "w", encoding="utf-8") as ferr:
        try:
            code = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=ferr, cwd=ws, env=environment(ws, info), timeout=o.hours * 3600).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    meta.update(exit_code=code, minutes=round((time.time() - t0) / 60, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (LOGS / f"{o.run}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    if code != 0:
        print(f"沒有正常結束，原因看 {log.with_suffix('.err')} 和 {log} 的最後一行")
    print(f"接著執行 audit {o.run}")


if __name__ == "__main__":
    main()
