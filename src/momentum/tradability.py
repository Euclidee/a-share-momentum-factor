"""可交易性标记：涨跌停、窗口内交易天数。输入输出都是日期 × 股票宽面板。

涨跌停精确判断（决策 S1-15）用不复权价；S1-10 的近似判断（已被取代）只留给新旧对比表。
"""

import numpy as np
import pandas as pd

from .config import (
    APPROX_GEM_STAR_PREFIXES,
    APPROX_LIMIT_PCT_GEM_STAR,
    APPROX_LIMIT_PCT_MAIN,
    APPROX_LIMIT_PCT_ST,
    APPROX_LIMIT_TOL_PCT,
    GEM_STAR_PREFIXES,
    LIMIT_PCT_GEM_STAR,
    LIMIT_PCT_MAIN,
    LIMIT_PCT_MAIN_ST,
    MAIN_BOARD_PREFIXES,
)


def board_of(code: str) -> str:
    """"main"（主板）或 "gem_star"（创业板、科创板）。不认识的代码前缀直接报错（决策 S1-15）。"""
    if code.startswith(MAIN_BOARD_PREFIXES):
        return "main"
    if code.startswith(GEM_STAR_PREFIXES):
        return "gem_star"
    raise ValueError(f"不认识的代码前缀：{code}，不能默认按主板处理")


def limit_pct(is_st: pd.DataFrame) -> pd.DataFrame:
    """每只股票每天的涨跌停阈值 L（百分数，整数），与 is_st 同形（决策 S1-15）。

    is_st：判断日当天 isST = 1 的布尔面板。
    主板：非 ST 10，ST 5；创业板（sz.300/301/302）、科创板（sh.688）：20，ST 也是 20。
    """
    main = np.array([board_of(c) == "main" for c in is_st.columns])
    st = is_st.to_numpy(bool)
    # 决策 S1-15：主板 ST 5%（样本期早于 2026-07-06 新规），主板非 ST 10%，创业板/科创板一律 20%
    L = np.where(main[None, :], np.where(st, LIMIT_PCT_MAIN_ST, LIMIT_PCT_MAIN), LIMIT_PCT_GEM_STAR)
    return pd.DataFrame(L.astype(np.int64), index=is_st.index, columns=is_st.columns)


def to_units(x: pd.DataFrame, per_yuan: int, name: str) -> pd.DataFrame:
    """价格（元，浮点）换算成整数单位，例如 per_yuan = 100 为"分"。

    原始价格是 4 位小数的字符串，乘以 per_yuan 后应当非常接近整数；偏差超过 1e-6 说明
    价格的小数位比预期多，直接报错，不做舍入。NaN 保持 NaN（返回浮点表示的整数值）。
    """
    v = x.to_numpy(float) * per_yuan
    r = np.rint(v)
    bad = np.isfinite(v) & (np.abs(v - r) > 1e-6)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ValueError(f"{name} 不是 1/{per_yuan} 元的整数倍：{x.columns[j]} {x.index[i]:%Y-%m-%d} {x.iat[i, j]}")
    return pd.DataFrame(r, index=x.index, columns=x.columns)


def limit_prices_cents(raw_preclose: pd.DataFrame, L: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """涨停价、跌停价（单位：分），决策 S1-15。

    U = preclose × (1 + L/100)，D = preclose × (1 − L/100)，四舍五入（ROUND_HALF_UP）到 0.01 元。
    全程整数运算：p = preclose 以 0.0001 元为单位的整数，
      U（分）= floor((p × (100 + L) + 5000) / 10000)，D（分）= floor((p × (100 − L) + 5000) / 10000)。
    p >= 0 时 floor(x + 0.5) 就是 ROUND_HALF_UP。preclose 为 NaN 的位置结果为 NaN。
    """
    p = to_units(raw_preclose, 10_000, "不复权 preclose")
    ok = np.isfinite(p.to_numpy())
    pi = np.where(ok, p.to_numpy(), 0).astype(np.int64)
    Li = L.to_numpy(np.int64)
    # 决策 S1-15：先换算成整数再取整，不用 Python 的 round（它是银行家舍入，且受浮点误差影响）
    up = (pi * (100 + Li) + 5000) // 10000
    down = (pi * (100 - Li) + 5000) // 10000
    up = pd.DataFrame(np.where(ok, up, np.nan), index=p.index, columns=p.columns)
    down = pd.DataFrame(np.where(ok, down, np.nan), index=p.index, columns=p.columns)
    return up, down


def limit_up(raw_close: pd.DataFrame, up_cents: pd.DataFrame, trading: pd.DataFrame) -> pd.DataFrame:
    """涨停：tradestatus = 1 且不复权 close == 涨停价（决策 S1-15）。"""
    c = to_units(raw_close, 100, "不复权 close")
    return trading & (c == up_cents)


def limit_down(raw_close: pd.DataFrame, down_cents: pd.DataFrame, trading: pd.DataFrame) -> pd.DataFrame:
    """跌停：tradestatus = 1 且不复权 close == 跌停价（决策 S1-15）。"""
    c = to_units(raw_close, 100, "不复权 close")
    return trading & (c == down_cents)


# ---------- 决策 S1-10（已被 S1-15 取代）：近似判断，只给新旧对比表用 ----------


def limit_pct_approx(is_st: pd.DataFrame) -> pd.DataFrame:
    gem_star = np.array([c.startswith(APPROX_GEM_STAR_PREFIXES) for c in is_st.columns])
    base = np.where(gem_star, APPROX_LIMIT_PCT_GEM_STAR, APPROX_LIMIT_PCT_MAIN)
    L = pd.DataFrame(np.tile(base, (len(is_st), 1)), index=is_st.index, columns=is_st.columns)
    return L.mask(is_st.astype(bool), APPROX_LIMIT_PCT_ST)


def limit_up_approx(pctchg, close, high, trading, L) -> pd.DataFrame:
    """S1-10：tradestatus = 1 且 pctChg >= L - 0.5 且 close == high（后复权）。"""
    return trading & (pctchg >= L - APPROX_LIMIT_TOL_PCT) & (close == high)


def limit_down_approx(pctchg, close, low, trading, L) -> pd.DataFrame:
    """S1-10：tradestatus = 1 且 pctChg <= -(L - 0.5) 且 close == low（后复权）。"""
    return trading & (pctchg <= -(L - APPROX_LIMIT_TOL_PCT)) & (close == low)


def n_trading_days(trading: pd.DataFrame, window: int) -> pd.DataFrame:
    """t 行的值 = [t-window+1, t] 这 window 个交易日里 trading 为真的天数。

    行索引须为完整交易日历，rolling(window) 才是按全市场交易日数。前 window-1 行为 NaN。
    """
    return trading.astype(float).rolling(window, min_periods=window).sum()
