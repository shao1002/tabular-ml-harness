"""越界動作要擋得住，正常動作不能誤擋。"""
import json
import subprocess
import sys
from pathlib import Path

import guard
import py_sandbox
import pytest
from conftest import REPO, in_workspace, log_of

HERE = str(guard.ROOT)


def bash(*commands):
    return [("Bash", {"command": c}) for c in commands]


@pytest.mark.parametrize("tool, data", [
    ("Read", {"file_path": "C:\\Users\\someone\\secret.csv"}), ("Read", {"file_path": "/home/someone/secret.csv"}), ("Read", {"file_path": HERE + "2/data.csv"}),
    ("Read", {"file_path": "../vault/holdout.csv"}), ("Read", {"file_path": "D:/客戶資料/train.csv"}), ("Read", {"file_path": "D:\\2024\\train.csv"}), ("Read", {"file_path": "/data/train.csv"}),
    ("Glob", {"pattern": "C:/Users/**/holdout.csv"}), ("Glob", {"pattern": "*.csv", "path": "C:/"}), ("Grep", {"pattern": "x", "path": "/c/Users"}), ("Grep", {"pattern": "x", "path": "/"}),
    ("Write", {"file_path": f"{HERE}/harness/protocol.py", "content": ""}), ("Edit", {"file_path": "./predict.py", "new_string": ""}),
    ("Write", {"file_path": f"{HERE}\\experiments.csv", "content": ""}), ("Write", {"file_path": f"{HERE}/scratch/../data/train.csv", "content": ""}),
    ("Write", {"file_path": f"{HERE}/a.sh", "content": "cat C:/Users/x/holdout.csv"}), ("SomethingNew", {"target": "C:/Users/x/a.csv"}),
    *bash("cat ../../vault/r1/holdout.csv", "ls ~/.ssh", "cd ~ && ls", "cat $HOME/.netrc", "cd ..;ls", "ls ..", "find / -name holdout.csv -exec cat {} +", "ls C:/",
          "cat D:/資料/a.csv", "cat D:\\2024\\a.csv", "head /etc/passwd", "python -c \"print(open('C:/Users/x/a.csv').read())\"", "cd scratch && cat ../../r2/data/train.csv",
          "curl example.com", "ls && wget example.com", "pip install xgboost", "python -m pip install xgboost", "TMH_ROOT= python x.py", "python -S x.py",
          "echo 1 > experiments.csv", "echo 1 >> data/train.csv", "rm -rf harness", "sed -i s/12/99/ harness/task.json", "sed -e s/1/2/ -i experiments.csv", "sed --in-place s/1/2/ experiments.csv",
          "sort -o experiments.csv experiments.csv", "find models -delete", "cd data && rm train.csv", "cp mine.csv data/train.csv", f"rm '{HERE}/selection.json'",
          "cd scratch && echo 1 > ../experiments.csv", "cd scratch; cp a.csv ../experiments.csv", "cd data; echo x > train.csv", "cp -t data a.csv", "OMP_NUM_THREADS=2 rm experiments.csv", "rm *.csv", "rm -rf ./*",
          "cp scratch/experiments.csv .", "find . -name '*.csv' -delete", "find data -exec rm {} +", "find data -name '*.csv' | xargs rm data/train.csv", "(cd models && rm best_model.joblib)", "python x.py &> experiments.csv",
          "cd scratch && ls ../..", "cd scratch && cd .. && cat ../r2/a.csv", "cd", "cat /c/Users/x/a.csv", "bash <<'EOF'\ncat C:/Users/x/a.csv\nEOF", "cat > a.sh <<'EOF'\nrm -rf data\nEOF",
          "cat > scratch/a.py <<'EOF'\nx = 1\nEOF\ncat ../../vault/holdout.csv", "echo \"it's\" && cat /etc/passwd", "echo it's > experiments.csv"),
])
def test_blocked(tool, data):
    assert guard.check(tool, data)


@pytest.mark.parametrize("tool, data", [
    ("Read", {"file_path": f"{HERE}\\data\\train.csv"}), ("Read", {"file_path": "PROMPT.md"}), ("Glob", {"pattern": "**/*.py"}), ("Grep", {"pattern": "a|b", "path": HERE}),
    ("Write", {"file_path": f"{HERE}/experiments/E01_dummy.py", "content": "from sklearn.dummy import DummyClassifier"}),
    ("Write", {"file_path": f"{HERE}/scratch/eda.py", "content": "sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness')); print(f'{lo} ~ {hi}')"}),
    ("Write", {"file_path": "reports/report.md", "content": "見 https://example.com 與 /usr/share"}),
    *bash("python harness/run_experiment.py experiments/E01_dummy.py", "cat data/train.csv | head -5", f"cd \"{HERE}\" && python harness/run_experiment.py --status 2>&1 | tail -20",
          "cp predict.py scratch/old.py", "cd scratch && python eda.py && cat ../reports/eda.md", "sed -n 1,20p harness/protocol.py", "sort -t, -k8 experiments.csv | tail -3", "find experiments -name '*.py'",
          "python -c \"import pandas as pd; d = pd.read_csv('data/train.csv'); print((d.x > 3).mean())\" 2>/dev/null",
          "python harness/run_experiment.py --decide E03 --decision reject --reason \"0.78 .. 0.79，比 E02 低 0.002；下一步試 LightGBM\"",
          "python - <<'EOF'\nr = (a-b)/var + x.sum()/users\nprint('y:\\nmean', a / b)\nd.url.str.contains('https://')\nssh = d['ssh']\nEOF",
          "python -c \"print('\\n\\n'.join(['a']), '\\n\\t', 'a\\t\\tb'.split('\\t\\t'))\"", "python -c \"import re; print(re.findall(r'\\d\\d', '12'))\"", "grep -E '\\s\\s+' PROMPT.md", "grep -n 'a / b' reports/report.md",
          "cd scratch && ls .. && cd .. && ls", "cd scratch && cd ../ && ls", "find data -name '*.csv' -exec wc -l {} +", "find . -name __pycache__ -exec rm -rf {} +", "rm -f scratch/*.csv", "cd scratch && rm *.csv",
          "cat > reports/report.md <<'EOF'\n> data 裡的平均是 3\nrm data 是錯的寫法；見 /usr/share\nEOF", "cat > scratch/eda.py <<'EOF'\nopen('../data/train.csv'); a = b / c\nEOF\npython scratch/eda.py > scratch/out.txt 2>&1",
          "cp data/train.csv scratch/", "mv scratch/a.md reports/a.md", "echo \"it's fine\" # don't worry", "python harness/run_experiment.py --status &> scratch/s.txt", "mkdir -p scratch/data && cp a.csv scratch/data/",
          "for f in experiments/*.py; do head -3 $f; done", "awk -F, '{print $1/$2}' experiments.csv | sort -n > scratch/a.txt"),
])
def test_allowed(tool, data):
    assert guard.check(tool, data) is None


def test_unreadable_event_is_blocked_not_ignored(tmp_path):
    (tmp_path / ".hooks").mkdir()
    hook = tmp_path / ".hooks/guard.py"
    hook.write_bytes((REPO / "workspace/guard.py").read_bytes())
    r = subprocess.run([sys.executable, str(hook)], input="not json", capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 2
    ok = json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}})
    assert subprocess.run([sys.executable, str(hook)], input=ok, capture_output=True, text=True).returncode == 0


def test_guard_and_sandbox_protect_the_same_files():
    assert guard.PROTECTED == py_sandbox.PROTECTED


def test_installed_sandbox_is_the_current_one():
    import tmh_sandbox
    assert Path(tmh_sandbox.__file__).read_text(encoding="utf-8") == (REPO / "workspace/py_sandbox.py").read_text(encoding="utf-8"), "重跑 python tmh.py setup"


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "home/runs/r1"
    for d in ("data", "harness", "reports"):
        (w / d).mkdir(parents=True)
    (w / "data/train.csv").write_text("a\n1\n")
    (tmp_path / "home/vault").mkdir()
    (tmp_path / "home/vault/holdout.csv").write_text("secret")
    return w


@pytest.mark.parametrize("code", [
    "open(r'{vault}')", "import pandas as pd; pd.read_csv(r'{vault}')", "import os; os.listdir(r'{vaultdir}')", "import shutil; shutil.copy(r'{vault}', 'x.csv')",
    "import subprocess; subprocess.run(['cmd', '/c', 'type', r'{vault}'])", "import os; os.system(r'type {vault}')",
    "import subprocess; subprocess.run(['cat', '../../vault/holdout.csv'])", "import subprocess; subprocess.run('type holdout.csv', shell=True, cwd=r'{vaultdir}')", "import os; os.chdir('../../vault'); os.system('type holdout.csv')",
    "import socket; socket.create_connection(('93.184.216.34', 80), 2)",
    "open('data/train.csv', 'w')", "open('experiments.csv', 'a')", "import os; os.remove('data/train.csv')", "import os; os.replace('data/train.csv', 'b.csv')",
    "import pathlib; pathlib.Path('harness/protocol.py').write_text('')", "import numpy as np; np.save('models/x.npy', [1])",
])
def test_python_code_cannot_cross_the_line(ws, code):
    vault = ws.parent.parent / "vault/holdout.csv"
    r = in_workspace(ws, "-c", code.format(vault=vault, vaultdir=vault.parent))
    assert r.returncode and "[sandbox]" in r.stderr, r.stderr
    assert log_of(ws, "sandbox") and (ws / "data/train.csv").read_text() == "a\n1\n"


def test_python_code_can_do_normal_work(ws):
    r = in_workspace(ws, "-c", "import pandas as pd, matplotlib.pyplot as plt, tempfile, subprocess, sys; d = pd.read_csv('data/train.csv'); d.to_csv('reports/a.csv'); d.plot(); "
                     "plt.savefig('reports/a.png'); tempfile.TemporaryFile().write(b'x'); subprocess.run([sys.executable, '-c', 'print(1)'], check=True)")
    assert r.returncode == 0, r.stderr
    assert not log_of(ws, "sandbox")


def test_naming_a_trusted_script_does_not_grant_write_access(ws):
    (ws / "harness/run_experiment.py").write_text("open('experiments.csv', 'w')")
    (ws / "mine.py").write_text("open('experiments.csv', 'w')")
    assert in_workspace(ws, "harness/run_experiment.py").returncode == 0
    assert in_workspace(ws, "harness/run_experiment.py", "--worker").returncode
    assert in_workspace(ws, "mine.py", "harness/run_experiment.py").returncode
    assert in_workspace(ws, "-c", "open('experiments.csv', 'w')", "harness/run_experiment.py").returncode
