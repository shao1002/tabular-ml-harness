"""選模規則：每一種平手都要有唯一答案。"""
from protocol import family, select

M = {"tolerance": 0.003, "max_gap": 0.05}


def exp(i, fam, cv, gap=0.01, decision="keep", status="ok"):
    return {"experiment_id": f"E{i:02d}", "family": fam, "cv_mean": str(cv), "gap": str(gap), "decision": decision, "status": status}


def pick(*items):
    return select(list(items), M)[0]["experiment_id"]


def test_simplest_kind_wins_when_scores_are_close():
    assert pick(exp(2, "linear", .8000), exp(3, "boosting", .8025)) == "E02"


def test_complex_kind_wins_when_it_is_clearly_better():
    assert pick(exp(2, "linear", .7900), exp(3, "boosting", .8025)) == "E03"


def test_same_kind_tie_goes_to_the_higher_score():
    assert pick(exp(2, "linear", .8000), exp(3, "linear", .8010), exp(4, "boosting", .8025)) == "E03"


def test_same_kind_same_score_uses_gap_then_number():
    assert pick(exp(2, "linear", .8, .02), exp(3, "linear", .8, .01)) == "E03"
    assert pick(exp(3, "linear", .8), exp(2, "linear", .8)) == "E02"


def test_overfitted_candidate_is_dropped_unless_all_are():
    assert pick(exp(2, "tree", .8, .2), exp(3, "boosting", .8)) == "E03"
    assert pick(exp(2, "tree", .8, .2), exp(3, "boosting", .8, .2)) == "E02"


def test_rejected_still_counts_but_invalid_failed_and_dummy_do_not():
    assert pick(exp(2, "linear", .8, decision="reject"), exp(3, "boosting", .801)) == "E02"
    assert pick(exp(1, "dummy", .99), exp(2, "linear", .99, decision="invalid"), exp(3, "tree", .7), exp(4, "svm", .99, status="failed")) == "E03"


def test_kind_is_read_from_the_model_not_from_the_agent():
    from lightgbm import LGBMClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    assert family(make_pipeline(StandardScaler(), LogisticRegression())) == "linear"
    assert family(make_pipeline(StandardScaler(), GridSearchCV(LGBMClassifier(), {}))) == "boosting"
    assert family(CalibratedClassifierCV(make_pipeline(StandardScaler(), LogisticRegression()))) == "linear"
    assert family(StandardScaler()) == "other"
