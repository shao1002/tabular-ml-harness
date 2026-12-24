"""檔案放哪裡。全部在使用者目錄底下的 .tabular-ml-harness（可用環境變數 TMH_HOME 改位置）。"""
import hashlib
import os
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("TMH_HOME") or Path.home() / ".tabular-ml-harness").resolve()
VENV, RUNS, VAULT, LOGS = HOME / "venv", HOME / "runs", HOME / "vault", HOME / "logs"
# 工作區裡 agent 只能讀的東西；開跑前記下雜湊，結束後比對
PROTECTED = ("PROMPT.md", "CLAUDE.md", "AGENTS.md", "predict.py", "data", "harness", ".hooks", ".claude")


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(ws):
    files = [p for name in PROTECTED for p in ([ws / name] if (ws / name).is_file() else (ws / name).rglob("*"))]
    return {p.relative_to(ws).as_posix(): sha(p) for p in files if p.is_file() and "__pycache__" not in p.parts}
