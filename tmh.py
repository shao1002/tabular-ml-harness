"""單一入口：python tmh.py <指令> …

  setup                          建立專用的虛擬環境（只需一次）
  check   task.toml              檢查設定檔與資料，不建立任何東西
  new     task.toml --run 名稱    建立隔離的工作區，把保留資料鎖起來
  run     名稱 --model 模型       啟動一個全新的 Claude Code agent 照任務書做完
  audit   名稱                   稽核：被擋的動作、越界、受保護檔案、成本、有沒有驗收過
  verify  名稱                   在乾淨副本重跑它的全部實驗，比對分數
  score   名稱                   用保留資料評分，每個工作區只能評一次

這支只用標準函式庫；setup 以外的指令會改用專用虛擬環境裡的 Python 執行。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent
sys.path.insert(0, str(SKILL / "scripts"))
from places import HOME, VENV, venv_python  # noqa: E402

COMMANDS = {"check": ("make_workspace.py", ["--check"]), "new": ("make_workspace.py", []), "run": ("run_agent.py", []),
            "audit": ("audit_run.py", []), "verify": ("verify_run.py", []), "score": ("score_once.py", [])}


def install_sandbox():
    """.pth 會讓這個環境的每個 Python 程序先載入沙盒；沒有設 TMH_ROOT 時沙盒不生效。每次啟動前都確認是目前的版本。"""
    site = next(iter([*VENV.glob("Lib/site-packages"), *VENV.glob("lib/python*/site-packages")]))
    new = (SKILL / "workspace/py_sandbox.py").read_bytes()
    if not (site / "tmh_sandbox.py").exists() or (site / "tmh_sandbox.py").read_bytes() != new:
        (site / "tmh_sandbox.py").write_bytes(new)
    (site / "tmh_sandbox.pth").write_text("import tmh_sandbox\n", encoding="utf-8")


def setup():
    if sys.version_info < (3, 11):
        sys.exit("需要 Python 3.11 以上")
    HOME.mkdir(parents=True, exist_ok=True)
    if not venv_python().exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    subprocess.run([str(venv_python()), "-m", "pip", "install", "-q", "-r", str(SKILL / "requirements.txt")], check=True)
    install_sandbox()
    print(f"環境已備好：{VENV}")
    if not shutil.which("claude"):
        print("提醒：找不到 claude 指令。check／new／score 可以用，run 需要先安裝並登入 Claude Code CLI。")


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name == "setup":
        return setup()
    if name not in COMMANDS:
        sys.exit(__doc__)
    if not venv_python().exists():
        sys.exit("還沒有建立環境，先執行：python tmh.py setup")
    install_sandbox()
    script, extra = COMMANDS[name]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    sys.exit(subprocess.run([str(venv_python()), str(SKILL / "scripts" / script), *extra, *sys.argv[2:]], env=env).returncode)


if __name__ == "__main__":
    main()
