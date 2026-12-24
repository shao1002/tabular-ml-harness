"""agent 想結束時先跑驗收。沒過就退回去，最多 5 次；第 6 次會放行，但紀錄成驗收失敗，之後不能評分。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.stdin.read()
    sys.stderr.reconfigure(encoding="utf-8")
    log = ROOT / ".harness_log/stop_gate.jsonl"
    log.parent.mkdir(exist_ok=True)
    tried = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=line", "-p", "no:cacheprovider", "harness/test_contract.py"],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"try": tried + 1, "passed": r.returncode == 0, "summary": r.stdout.strip().splitlines()[-1:]}, ensure_ascii=False) + "\n")
    if r.returncode and tried < 5:
        print("[stop_gate] 驗收沒過，修好再結束：\n" + r.stdout[-2500:], file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
