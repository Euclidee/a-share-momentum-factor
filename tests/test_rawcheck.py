"""原始数据检查函数的测试：手工构造的小长表。"""

import numpy as np
import pandas as pd

from momentum.rawcheck import coverage, duplicate_pairs, hfq_consistency, to_typed


def _stocks():
    return pd.DataFrame(
        {
            "code": ["sh.600000", "sz.000001"],
            "code_name": ["甲", "乙"],
            "ipoDate": pd.to_datetime(["2000-01-01", "2000-01-01"]),
            "outDate": pd.to_datetime([None, "2024-01-04"]),
        }
    )


def test_to_typed_keeps_empty_as_nan():
    raw = pd.DataFrame({"date": ["2024-01-02"], "code": ["sh.600000"], "close": [""], "volume": ["5"], "tradestatus": ["0"]})
    t = to_typed(raw)
    assert np.isnan(t["close"].iloc[0])
    assert t["volume"].iloc[0] == 5
    assert t["tradestatus"].iloc[0] == "0"


def test_coverage_counts():
    cal = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    long = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-04", "2024-01-05", "2024-01-02", "2024-01-03", "2024-01-04"]),
            "code": ["sh.600000"] * 3 + ["sz.000001"] * 3,
        }
    )
    c = coverage(long, _stocks(), cal)
    # 甲：上市 4 天，缺 01-03
    assert c.loc["sh.600000", "n_listed_days"] == 4
    assert c.loc["sh.600000", "n_missing_on_listed"] == 1
    assert c.loc["sh.600000", "n_rows_not_listed"] == 0
    # 乙：01-04 退市，上市日 01-02、01-03 都有；01-04 那行属于非上市日
    assert c.loc["sz.000001", "n_listed_days"] == 2
    assert c.loc["sz.000001", "n_missing_on_listed"] == 0
    assert c.loc["sz.000001", "n_rows_not_listed"] == 1


def test_hfq_consistency_flags_jump():
    long = pd.DataFrame(
        {
            "code": ["A"] * 3,
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "close": [10.0, 11.0, 12.0],
            "preclose": [9.0, 10.0, 10.0],  # 第 3 行 preclose 应为 11
            "pctChg": [100 / 9, 10.0, 20.0],
        }
    )
    bad = hfq_consistency(long)
    assert list(bad["date"]) == [pd.Timestamp("2024-01-04")]
    assert bad["check"].iloc[0] == "preclose≠前一行close"


def test_duplicate_pairs_ignores_suspended_rows():
    d = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    long = pd.DataFrame(
        {
            "date": list(d) * 3,
            "code": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
            "close": [1.0, 2.0, 3.0] + [1.0, 2.0, 3.0] + [1.0, 5.0, 6.0],
            "volume": [10, 20, 30] + [10, 20, 30] + [0, 7, 8],
            "amount": [1.0, 2.0, 3.0] + [1.0, 2.0, 3.0] + [1.0, 9.0, 9.0],
        }
    )
    p = duplicate_pairs(long)
    assert len(p) == 1
    assert (p["code_a"].iloc[0], p["code_b"].iloc[0], p["n_match"].iloc[0]) == ("A", "B", 3)
