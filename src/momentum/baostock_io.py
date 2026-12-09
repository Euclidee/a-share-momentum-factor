"""Baostock 查询的薄封装：登录、出错即抛异常、结果原样返回为字符串表。

不做任何清洗；空字符串保持为空字符串，交给后续步骤按决策处理。
"""

import contextlib
import io

import baostock as bs
import pandas as pd


class BaostockError(RuntimeError):
    pass


def _quiet(fn, *args, **kwargs):
    # bs.login()/logout() 会往 stdout 打印 "login success!"，这里吞掉
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def login() -> None:
    lg = _quiet(bs.login)
    if lg.error_code != "0":
        raise BaostockError(f"login 失败：{lg.error_code} {lg.error_msg}")


def logout() -> None:
    _quiet(bs.logout)


@contextlib.contextmanager
def session():
    login()
    try:
        yield
    finally:
        logout()


def _collect(rs, what: str) -> pd.DataFrame:
    # 先检查 error_code：出错的结果没有列名，拖到后面才报错会很难查
    if rs.error_code != "0":
        raise BaostockError(f"{what} 失败：{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise BaostockError(f"{what} 翻页失败：{rs.error_code} {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields, dtype=str)


def stock_basic() -> pd.DataFrame:
    """全部证券列表（股票、指数、可转债、ETF，含已退市），返回当前快照。"""
    return _collect(bs.query_stock_basic(), "query_stock_basic")


def trade_dates(start: str, end: str) -> pd.DataFrame:
    return _collect(bs.query_trade_dates(start_date=start, end_date=end), "query_trade_dates")


def daily_k(code: str, start: str, end: str, fields: str, adjustflag: str) -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(
        code, fields, start_date=start, end_date=end, frequency="d", adjustflag=adjustflag
    )
    return _collect(rs, f"query_history_k_data_plus({code})")
