"""The stack can write to a chosen place, so seed runs never touch the committed result (Nov Task 12)."""
import json

import numpy as np
import pandas as pd

from fraud.models import stack_ensemble as se


def _valid(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(3_000_000, 3_000_000 + n)
    y = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame({
        "isFraud": y,
        "TransactionAmt": rng.lognormal(4, 1, n),
        "day": rng.integers(122, 152, n),
    }, index=pd.Index(ids, name="TransactionID")), y


def test_out_and_report_dir_leave_default_result_alone(tmp_path, monkeypatch):
    valid, y = _valid()
    rng = np.random.default_rng(1)
    paths = {}
    for name, noise in (("a", 0.3), ("b", 0.5)):
        score = np.clip(0.3 * y + rng.normal(0.3, noise, len(y)), 0.001, 0.999)
        paths[name] = tmp_path / f"{name}.parquet"
        pd.DataFrame({"TransactionID": valid.index, "score": score}).to_parquet(paths[name], index=False)

    default_result = tmp_path / "default_result.json"
    monkeypatch.setattr(se, "RESULTS", default_result)
    monkeypatch.setattr(se, "REPORT_DIR", tmp_path / "default_report")
    monkeypatch.setattr(se, "load_valid", lambda: valid)
    monkeypatch.setattr(se, "split_id", lambda: "synthetic")

    out, report = tmp_path / "seed43.json", tmp_path / "seed43"
    se.main(["--scores", f"a={paths['a']}", f"b={paths['b']}", "--out", str(out), "--report-dir", str(report)])

    record = json.loads(out.read_text())
    assert set(record["metrics"]["judge_half"]) >= {"a", "b", "logodds_stack"}
    assert (report / "valid_scores.parquet").exists()
    assert not default_result.exists()
    assert not (tmp_path / "default_report").exists()
