import pytest

from provrag.evaluation.metrics import (
    c2_flag,
    calibrate_threshold,
    cluster_bootstrap,
    evaluate,
    flags,
    prf,
)
from provrag.schemas import ClaimRecord


def rec(rid, label, status="supported", dc=5.0, dv=5.0, verdict="valid", cited=True, item=None):
    return ClaimRecord(rid, item or rid, "eval", label, "t", cited, status, dc, dv, verdict, ())


def test_prf():
    m = prf([True, True, False, False], [True, False, True, False])
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.5, 0.5)
    assert prf([False], [False])["f1"] == 0.0


def test_flags_per_configuration():
    f = flags(rec("a", "E1", status="unsupported", dc=0.1, verdict="abstain"), threshold=1.0)
    assert f == {"C1": True, "C2": True, "C3": False, "C4": True}
    f = flags(rec("b", None), threshold=1.0)
    assert f == {"C1": False, "C2": False, "C3": False, "C4": False}


def test_c2_uncited_and_value_kind():
    assert c2_flag(rec("a", None, cited=False, dc=None, dv=None), 1.0)
    r = rec("b", None, dc=5.0, dv=0.2)
    assert not c2_flag(r, 1.0, "claim") and c2_flag(r, 1.0, "value")
    assert not c2_flag(rec("c", None, dc=5.0, dv=None), 1.0, "value")  # falls back to claim


def test_evaluate_per_type():
    records = [rec("a", None), rec("b", None, status="unsupported"),
               rec("c", "E1", status="unsupported"), rec("d", "E3", verdict="invalid")]
    res = evaluate(records, threshold=1.0)
    assert res["C1"]["overall"]["tp"] == 1 and res["C1"]["overall"]["fp"] == 1
    assert res["C1"]["E1"]["recall"] == 1.0 and res["C1"]["E3"]["recall"] == 0.0
    assert res["C3"]["E3"]["recall"] == 1.0 and "E2" not in res["C3"]
    assert res["C4"]["overall"]["recall"] == 1.0


def test_cluster_bootstrap_deterministic_and_bounds():
    records = [rec(str(i), "E1" if i % 3 == 0 else None, item=f"it{i // 2}") for i in range(30)]

    def stat(rs):
        return sum(r.label is not None for r in rs) / len(rs)

    a = cluster_bootstrap(records, stat, key=lambda r: r.item_id, resamples=200, seed=1)
    b = cluster_bootstrap(records, stat, key=lambda r: r.item_id, resamples=200, seed=1)
    assert a == b and a[1] <= a[0] <= a[2]
    assert a[0] == pytest.approx(10 / 30)


def test_calibrate_threshold_picks_separating_value():
    records = [rec("a", None, dc=4.0), rec("b", None, dc=3.0),
               rec("c", "E1", dc=0.2), rec("d", "E6", dc=-0.5)]
    t, kind, f1 = calibrate_threshold(records, [0.0, 1.0, 5.0])
    assert (t, kind, f1) == (1.0, "claim", 1.0)
