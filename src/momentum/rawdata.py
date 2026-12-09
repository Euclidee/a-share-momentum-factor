"""读取 data/raw/baostock 下的原始文件。只做类型转换，不清洗。"""

import pandas as pd

from . import paths


def load_calendar() -> pd.DatetimeIndex:
    """全市场交易日历（is_trading_day = "1" 的日期，升序）。"""
    df = pd.read_csv(paths.TRADE_DATES_CSV, dtype=str)
    cal = pd.DatetimeIndex(pd.to_datetime(df.loc[df["is_trading_day"] == "1", "calendar_date"]))
    return cal.sort_values()


def latest_stock_basic_path():
    files = sorted(paths.RAW_BAOSTOCK.glob(paths.STOCK_BASIC_GLOB))
    if not files:
        raise FileNotFoundError(f"{paths.RAW_BAOSTOCK} 下没有股票列表快照，先跑 scripts/s1_1_fetch_baostock.py")
    return files[-1]


def load_stock_basic(path=None) -> pd.DataFrame:
    """股票列表快照原样读入（全部列为字符串，空值为空字符串）。"""
    path = path or latest_stock_basic_path()
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_daily(code: str) -> pd.DataFrame:
    """单只股票的后复权日线原样读入（全部列为字符串，空值为空字符串）。"""
    return pd.read_csv(paths.daily_csv(code), dtype=str, keep_default_na=False)
