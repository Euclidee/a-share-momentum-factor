"""把原始日线长表做成"因子日 × 当天上市的股票"样本表：因子、两版下期收益和各项标记。

步骤和决策：
1. 只留上市期内的行（S1-03），修正后复权断点（S1-06）。不复权行只用来判断涨跌停（S1-14、S1-15）。
2. 宽面板对齐到完整交易日历（S0-01、S0-04 的"按全市场交易日计数"）。
3. MOM20 加停牌规则（S0-01、S1-07、S1-08）。
4. 涨跌停精确判断（S1-19，整理期首日不判断），退市终点价（S1-13），两版收益（S1-17）。
5. ST（S1-12）、新股（S1-11）、退市整理期（S1-18）的样本当天剔除：标记列为真，mom20 记为 NaN。
可用样本 = mom20 和所用收益列都非空。
"""

import pandas as pd

from .cleaning import fix_hfq_breaks, listed_rows
from .config import MOM_WINDOW, RET_END_LAG, RET_START_LAG, SUSPEND_WINDOW
from .factors import mom, mom_with_rules
from .panel import to_wide
from .returns import delist_end_price, forward_return_exec, forward_return_raw
from .tradability import limit_down, limit_pct, limit_prices_cents, limit_up, n_trading_days
from .universe import delisting_period_mask, delisting_periods, listed_mask, new_stock_mask


def check_same_rows(hfq: pd.DataFrame, raw: pd.DataFrame) -> None:
    """后复权和不复权两份长表的 (code, date, tradestatus, isST) 必须完全一致。"""
    k = ["code", "date"]
    a = hfq[k + ["tradestatus", "isST"]].sort_values(k).reset_index(drop=True)
    b = raw[k + ["tradestatus", "isST"]].sort_values(k).reset_index(drop=True)
    if len(a) != len(b) or not a.equals(b):
        m = a.merge(b, on=k, how="outer", suffixes=("_hfq", "_raw"), indicator=True)
        bad = m[(m["_merge"] != "both") | (m["tradestatus_hfq"] != m["tradestatus_raw"]) | (m["isST_hfq"] != m["isST_raw"])]
        raise ValueError(f"后复权与不复权的行不一致，{len(bad)} 行，例如：\n{bad.head(5).to_string()}")


def build_sample(
    long: pd.DataFrame,
    stocks: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    factor_days: pd.DatetimeIndex,
    long_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """long：后复权日线长表；long_raw：不复权日线长表（都是 rawcheck.to_typed 的输出）。stocks：股票池。

    返回 (样本表, 附带信息)。样本表每行一个 (因子日 t, 当天上市的股票 i)。
    附带信息：breaks（后复权断点清单）、delist_periods（退市整理期清单）、
    以及 limit_panels（涨跌停相关宽面板，给对比表用）。
    """
    long = listed_rows(long, stocks)  # 决策 S1-03
    long_raw = listed_rows(long_raw, stocks)
    check_same_rows(long, long_raw)
    long, breaks = fix_hfq_breaks(long)  # 决策 S1-06（只作用于后复权价）
    codes = stocks["code"]

    def wide(df, col):
        return to_wide(df, calendar, col).reindex(columns=codes)

    close = wide(long, "close")
    # 没有行情行的日子（未上市、已退市）：trading、is_st 都为 False
    trading = wide(long, "tradestatus").eq("1")
    is_st = wide(long, "isST").eq("1")
    listed = listed_mask(stocks, calendar).reindex(columns=codes)

    f = mom_with_rules(close, trading, calendar)  # 决策 S0-01、S1-07、S1-08

    # 决策 S1-19：涨跌停用不复权 preclose、close 精确判断，只用来判断能否成交
    L = limit_pct(is_st)
    up_c, down_c = limit_prices_cents(wide(long_raw, "preclose"), L)
    raw_close = wide(long_raw, "close")
    up = limit_up(raw_close, up_c, trading)
    down = limit_down(raw_close, down_c, trading)
    periods = delisting_periods(long, stocks, calendar)  # 决策 S1-18
    in_period = delisting_period_mask(periods, codes, calendar)
    # 决策 S1-19：退市整理期首日（S1-18 的 1→0 当天）不设涨跌幅限制，不判断涨跌停，视为可以买卖
    first_day = pd.DataFrame(False, index=calendar, columns=pd.Index(codes))
    for c, d0 in zip(periods["code"], periods["start"]):
        if c in first_day.columns:
            first_day.at[d0, c] = True
    up_before, down_before = up.copy(), down.copy()
    up, down = up & ~first_day, down & ~first_day

    dpx = delist_end_price(close, trading, stocks.set_index("code")["outDate"], calendar)  # 决策 S1-13
    r_raw, raw_delist = forward_return_raw(close, trading, listed, dpx, calendar)  # 决策 S1-17
    r_exec, exec_lag, exec_delist = forward_return_exec(close, trading, listed, up, down, dpx, calendar)
    new = new_stock_mask(stocks, calendar).reindex(columns=codes)  # 决策 S1-11

    # 决策 S1-11、S1-12、S1-18：新股、ST、退市整理期当天剔除
    excluded = is_st | new | in_period
    f = f.where(~excluded)

    cols = {
        "close": close,
        "trading": trading,
        "n_trade_20": n_trading_days(trading, SUSPEND_WINDOW),
        "mom20_base": mom(close, calendar, MOM_WINDOW),  # 不加任何规则的 S0-01 公式，供核对
        "mom20": f,
        "ret_raw": r_raw,
        "ret_exec": r_exec,
        "exec_lag": exec_lag,
        "raw_delist": raw_delist,
        "exec_delist": exec_delist,
        "buy_susp": ~trading.shift(-RET_START_LAG, fill_value=False),
        "buy_limit_up": up.shift(-RET_START_LAG, fill_value=False),
        "sell_susp_t6": ~trading.shift(-RET_END_LAG, fill_value=False) & listed.shift(-RET_END_LAG, fill_value=False),
        "sell_down_t6": down.shift(-RET_END_LAG, fill_value=False),
        "excluded_st": is_st,
        "excluded_new": new,
        "excluded_delist_period": in_period,
    }
    keep = listed.loc[factor_days].stack()
    keep = keep[keep].index
    out = pd.DataFrame({k: v.loc[factor_days].stack(future_stack=True).reindex(keep) for k, v in cols.items()})
    out.index.names = ["date", "code"]
    extra = {
        "breaks": breaks,
        "delist_periods": periods,
        "limit_panels": {
            "L": L, "up_cents": up_c, "down_cents": down_c, "up": up, "down": down,
            "up_before_first_day_rule": up_before, "down_before_first_day_rule": down_before,
            "first_day": first_day, "trading": trading, "is_st": is_st,
        },
        "panels": {"close": close, "trading": trading, "listed": listed, "dpx": dpx},
        "listed_long": long,
        "listed_long_raw": long_raw,
    }
    return out.reset_index(), extra
