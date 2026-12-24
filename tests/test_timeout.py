"""逾時要連平行運算的子程序一起停，不能卡住。"""
import json
import time

from conftest import in_workspace, script, write_config

SLOW = '''
import time
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
META = {"experiment_id": "E01", "hypothesis": "故意跑很久的實驗，用來測逾時", "features": "", "parameters": {}}
class Slow(DummyClassifier):
    def fit(self, X, y):
        time.sleep(100)
def build():
    return GridSearchCV(Slow(), {"constant": [0, 1]}, n_jobs=2)
'''


def test_parallel_experiment_is_stopped_on_time(tmp_path):
    home = tmp_path / "home"
    assert script(home, "make_workspace.py", write_config(tmp_path), "--run", "r1").returncode == 0
    ws = home / "runs/r1"
    task = json.loads((ws / "harness/task.json").read_text(encoding="utf-8"))
    task["budget"]["seconds_each"] = 15
    (ws / "harness/task.json").write_text(json.dumps(task), encoding="utf-8")
    (ws / "experiments/E01_slow.py").write_text(SLOW, encoding="utf-8")
    start = time.time()
    r = in_workspace(ws, "harness/run_experiment.py", "experiments/E01_slow.py")
    assert r.returncode == 0 and '"status": "timeout"' in r.stdout, r.stdout + r.stderr
    assert time.time() - start < 60
