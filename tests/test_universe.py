"""股票池测试：用手工构造的股票列表检查剔除规则和每日上市判定。

时间对齐要点：listed(i,d) 只取决于"d 日之前是否已经上市、是否已经退市"，这在 d 日当天可知；
把退市日挪到 d 之后的任何一天，d 日的判定都不应改变。
"""

import pandas as pd
import pytest

from momentum.universe import a_share_stocks, listed_mask, stock_pool


def _basic(rows):
    return pd.DataFrame(rows, columns=["code", "code_name", "ipoDate", "outDate", "type", "status"])


@pytest.fixture
def basic():
    return _basic(
        [
            ["sh.600000", "正常股", "1999-11-10", "", "1", "1"],
            ["sz.000001", "期间退市", "1991-04-03", "2024-01-05", "1", "0"],
            ["sz.300999", "期间上市", "2024-01-04", "", "1", "1"],
            ["sh.000001", "某指数", "1991-07-15", "", "2", "1"],
            ["sh.110000", "某转债", "2020-01-01", "", "4", "1"],
            ["sh.510000", "某ETF", "2020-01-01", "", "5", "1"],
            ["sh.900901", "某B股", "1992-02-21", "", "1", "1"],
            ["sz.200002", "某B股", "1993-01-01", "", "1", "1"],
            ["sh.689009", "某CDR", "2020-10-29", "", "1", "1"],
            ["sz.300114", "改代码旧", "2010-08-27", "2025-02-17", "1", "0"],
            ["sz.302132", "改代码新", "2010-08-27", "", "1", "1"],
            ["sz.000002", "样本前退市", "1991-01-29", "2023-12-01", "1", "0"],
            ["sz.000003", "首个交易日退市", "1991-01-29", "2024-01-02", "1", "0"],
            ["sz.301000", "样本后上市", "2026-01-05", "", "1", "1"],
        ]
    )


@pytest.fixture
def calendar():
    # 工作日去掉元旦 2024-01-01（真实日历里它不是交易日），样本内首个交易日为 2024-01-02
    return pd.bdate_range("2023-12-25", "2024-01-12").drop(pd.DatetimeIndex(["2024-01-01"]))


def test_a_share_filters(basic):
    s = a_share_stocks(basic)
    codes = set(s["code"])
    assert {"sh.000001", "sh.110000", "sh.510000"}.isdisjoint(codes)  # 非股票（S1-01）
    assert {"sh.900901", "sz.200002"}.isdisjoint(codes)  # B 股（S0-02）
    assert "sh.689009" not in codes  # CDR（S1-04）
    assert "sz.300114" not in codes and "sz.302132" in codes  # 改代码（S1-05）
    assert "sz.000001" in codes  # 退市股保留在列表里
    assert pd.isna(s.set_index("code").loc["sh.600000", "outDate"])


def test_listed_mask_rule(basic, calendar):
    m = listed_mask(a_share_stocks(basic), calendar)
    d = pd.Timestamp
    # 退市日当天算已退市：ipoDate <= d < outDate（S1-03）
    assert m.loc[d("2024-01-04"), "sz.000001"]
    assert not m.loc[d("2024-01-05"), "sz.000001"]
    # 上市日当天算上市
    assert not m.loc[d("2024-01-03"), "sz.300999"]
    assert m.loc[d("2024-01-04"), "sz.300999"]
    assert m["sh.600000"].all()


def test_listed_mask_no_lookahead(basic, calendar):
    # d 日的判定不依赖退市日的具体值，只要退市日在 d 之后
    s = a_share_stocks(basic)
    base = listed_mask(s, calendar)
    d_cut = pd.Timestamp("2024-01-04")
    for later in ["2024-01-05", "2024-01-10", "2030-01-01"]:
        s2 = s.copy()
        s2.loc[s2["code"] == "sz.000001", "outDate"] = pd.Timestamp(later)
        m2 = listed_mask(s2, calendar)
        pd.testing.assert_frame_equal(base.loc[:d_cut], m2.loc[:d_cut])
    # 未退市（outDate 为空）与"将来某天退市"在今天之前的判定一样
    s3 = s.copy()
    s3.loc[s3["code"] == "sz.000001", "outDate"] = pd.NaT
    pd.testing.assert_frame_equal(base.loc[:d_cut], listed_mask(s3, calendar).loc[:d_cut])


def test_stock_pool(basic, calendar):
    pool = set(stock_pool(a_share_stocks(basic), calendar)["code"])
    assert pool == {"sh.600000", "sz.000001", "sz.300999", "sz.302132"}
    # 样本前退市、首个交易日（2024-01-02）退市、样本后上市的都不在池里


def test_rejects_duplicate_codes(basic):
    dup = pd.concat([basic, basic.iloc[[0]]])
    with pytest.raises(ValueError):
        a_share_stocks(dup)
