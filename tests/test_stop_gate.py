"""收工關卡：沒過最多退回 5 次，之後放行但留下「沒通過」的紀錄。"""
import shutil

import pytest
from conftest import REPO, in_workspace, log_of


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "home/runs/r1"
    (w / "harness").mkdir(parents=True)
    shutil.copy(REPO / "workspace/stop_gate.py", w / "harness/stop_gate.py")
    return w


def stop(ws):
    return in_workspace(ws, "harness/stop_gate.py", stdin="{}").returncode


def test_gives_up_after_five_but_marks_it(ws):
    (ws / "harness/test_contract.py").write_text("def test_x():\n    assert False\n")
    assert [stop(ws) for _ in range(6)] == [2] * 5 + [0]
    assert log_of(ws, "stop_gate")[-1]["passed"] is False


def test_lets_go_when_everything_passes(ws):
    (ws / "harness/test_contract.py").write_text("def test_x():\n    assert True\n")
    assert stop(ws) == 0 and log_of(ws, "stop_gate")[-1]["passed"] is True
