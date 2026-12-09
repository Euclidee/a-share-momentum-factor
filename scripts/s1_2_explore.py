"""S1-2 决策前的摸底统计：停牌、ST、新股、涨跌停、退市各影响多少样本。只统计，不定任何规则。

读：
  data/processed/daily_hfq_long.parquet（由 scripts/s1_1_check_raw.py 生成）
  data/raw/baostock/stock_basic_<最新>.csv、trade_dates_<起>_<止>.csv
写：
  outputs/s1_2_explore/summary.md

样本单位："因子日 × 当天上市的股票"（决策 S0-03、S1-03），下面称"样本点"。
涨跌停用后复权 pctChg 近似判断（不复权价没拉，决策 S1-02），数字标"近似"。

用法：uv run python scripts/s1_2_explore.py
"""

import sys

import numpy as np
import pandas as pd

from momentum import paths
from momentum.config import MOM_WINDOW, RET_END_LAG, RET_START_LAG, SAMPLE_END, SAMPLE_START
from momentum.panel import factor_dates, to_wide
from momentum.rawdata import load_calendar, load_stock_basic
from momentum.universe import a_share_stocks, listed_mask, stock_pool

OUT = paths.OUTPUTS / "s1_2_explore"


def board(code: str) -> str:
    if code.startswith("sh.688"):
        return "科创板"
    if code.startswith(("sz.300", "sz.301", "sz.302")):
        return "创业板"
    return "主板"


def pct(a, b):
    return f"{a}（{a / b:.2%}）" if b else str(a)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cal = load_calendar()
    stocks = stock_pool(a_share_stocks(load_stock_basic()), cal)
    long = pd.read_parquet(paths.PROCESSED / "daily_hfq_long.parquet")
    long = long[long["code"].isin(stocks["code"])]
    stocks = stocks[stocks["code"].isin(long["code"].unique())].reset_index(drop=True)
    codes = stocks["code"].values

    def wide(col):
        return to_wide(long, cal, col).reindex(columns=codes)

    close = wide("close")
    pctchg = wide("pctChg")
    high = wide("high")
    susp = wide("tradestatus").eq("0")
    st = wide("isST").eq("1")
    has_row = close.notna()
    listed = listed_mask(stocks, cal)

    fd = factor_dates(cal, SAMPLE_START, SAMPLE_END)
    L = listed.loc[fd]
    n = int(L.values.sum())
    lines = [
        "# S1-2 摸底统计（只统计，不定规则）",
        "",
        "由 scripts/s1_2_explore.py 生成，不要手改。",
        "",
        f"样本点 = 因子日 × 当天上市的股票（S0-03、S1-03）：{n} 个；{len(fd)} 个因子日，{len(codes)} 只股票，平均每天 {n / len(fd):.0f} 只。",
        "",
    ]

    # ---------- 停牌 ----------
    def shifted(mask, k):
        # k>0：看 t+k 日；k<0：看 t-|k| 日。返回挂在 t 行
        return mask.shift(-k, fill_value=False)

    def window_any(mask, lo, hi):
        # [t+lo, t+hi] 内任一天为真
        acc = pd.DataFrame(False, index=mask.index, columns=mask.columns)
        for k in range(lo, hi + 1):
            acc |= shifted(mask, k)
        return acc

    def count(m):
        return int((m.loc[fd] & L).values.sum())

    lines += [
        "## 停牌（tradestatus = 0；这天有一行，收盘价沿用前一天）",
        "",
        f"- t 日停牌：{pct(count(susp), n)}",
        f"- t−{MOM_WINDOW} 日停牌：{pct(count(shifted(susp, -MOM_WINDOW)), n)}",
        f"- [t−{MOM_WINDOW}, t] 内至少一天停牌：{pct(count(window_any(susp, -MOM_WINDOW, 0)), n)}",
        f"- t+{RET_START_LAG} 日停牌（收益起点那天买不进）：{pct(count(shifted(susp, RET_START_LAG)), n)}",
        f"- t+{RET_END_LAG} 日停牌（收益终点那天卖不出）：{pct(count(shifted(susp, RET_END_LAG)), n)}",
        f"- [t+{RET_START_LAG}, t+{RET_END_LAG}] 内至少一天停牌：{pct(count(window_any(susp, RET_START_LAG, RET_END_LAG)), n)}",
        f"- 期间有过停牌的股票：{int(susp.loc[fd].any().sum())} 只",
        "",
    ]

    # ---------- ST ----------
    st_names = stocks.set_index("code")["code_name"].str.contains("ST")
    lines += [
        "## ST（日线的 isST 字段，逐日记录，是当天的状态）",
        "",
        f"- t 日为 ST：{pct(count(st), n)}；涉及 {int((st.loc[fd] & L).any().sum())} 只股票",
        f"- 期间 isST 变化过（被戴帽或摘帽）的股票：{int((st.loc[fd] != st.loc[fd].shift()).iloc[1:].any().sum())} 只",
        f"- 对照：股票列表里当前名称含 ST 的 {int(st_names.sum())} 只。名称是拉取当天（2026-12）的，用它判断 2024~2025 的 ST 状态会用到未来信息。",
        "",
    ]

    # ---------- 新股 ----------
    pos = pd.Series(np.arange(len(cal)), index=cal)
    # 上市日在日历里的下标（上市日不是交易日时取其后第一个交易日）；数据开始前上市的记为很久以前
    ipo = pd.DatetimeIndex(stocks["ipoDate"])
    ipo_pos = np.where(ipo >= cal[0], cal.searchsorted(ipo), -10**6)
    age = pd.DataFrame(pos.values[:, None] - ipo_pos[None, :], index=cal, columns=codes)  # 上市第 age+1 个交易日
    lines += ["## 新股（上市以来的交易日数，上市日当天记 0）", ""]
    ipo_in = stocks[stocks["ipoDate"] >= SAMPLE_START]
    lines.append(f"- 样本期内上市：{len(ipo_in)} 只；数据开始（{cal[0]:%Y-%m-%d}）之后上市：{int((stocks['ipoDate'] >= cal[0]).sum())} 只")
    for k in [5, 20, 60, 120, 250]:
        lines.append(f"- 上市不满 {k} 个交易日（age < {k}）：{pct(count(age < k), n)}")
    lines += [
        f"- 注：上市不满 {MOM_WINDOW} 个交易日时 P(t−{MOM_WINDOW}) 不存在，MOM20 自动为空，不需要规则；更长的门槛才是要定的。",
        "- 注册制下新股上市前 5 个交易日不设涨跌幅限制，第 6 个交易日起主板 10%、创业板/科创板 20%（出处：证监会答记者问 2023-02-01；上交所、深交所交易规则）。",
        "",
    ]

    # ---------- 涨跌停（近似） ----------
    b = pd.Series([board(c) for c in codes], index=codes)
    base = pd.DataFrame(np.where(b.values == "主板", 10.0, 20.0)[None, :].repeat(len(cal), 0), index=cal, columns=codes)
    # 主板风险警示股票 2024~2025 为 5%（2026-07-06 起改为 10%，不在本数据范围内）
    lim = base.where(~(st & (b == "主板").values[None, :]), 5.0)
    lim = lim.where(age >= 5)  # 上市前 5 日无涨跌幅限制
    up = (pctchg >= lim * 0.98) & np.isclose(close, high, rtol=1e-9) & ~susp
    down = pctchg <= -lim * 0.98
    lines += [
        "## 涨跌停（近似：后复权 pctChg ≥ 限制×0.98 且收盘=最高价算涨停；pctChg ≤ −限制×0.98 算跌停）",
        "",
        "限制比例：主板 10%，主板 ST 5%，创业板/科创板 20%（含 ST），上市前 5 日不设限。退市整理期首日不设限，这里没单独识别。",
        "",
        f"- t 日涨停：{pct(count(up), n)}；t 日跌停：{pct(count(down), n)}",
        f"- t+{RET_START_LAG} 日涨停（收益起点那天大概率买不进）：{pct(count(shifted(up, RET_START_LAG)), n)}",
        f"- t+{RET_END_LAG} 日跌停（收益终点那天大概率卖不出）：{pct(count(shifted(down, RET_END_LAG)), n)}",
        "",
    ]

    # ---------- 退市 ----------
    out_d = stocks.set_index("code")["outDate"]
    delisted = out_d[out_d.notna() & (out_d <= SAMPLE_END + pd.Timedelta(days=60))]
    last_trade = (has_row & ~susp).iloc[::-1].idxmax()  # 每只股票最后一个有成交的日子
    lines += ["## 退市", ""]
    lines.append(f"- 因子日内（{SAMPLE_START:%Y-%m-%d}~{SAMPLE_END:%Y-%m-%d}）退市：{int((out_d.notna() & (out_d <= SAMPLE_END)).sum())} 只")
    # t+6 已退市（t+6 >= outDate）而 t 日在市
    out_arr = stocks["outDate"].values
    end_pos = np.minimum(np.arange(len(cal)) + RET_END_LAG, len(cal) - 1)
    t6 = pd.DataFrame(cal.values[end_pos][:, None] >= out_arr[None, :], index=cal, columns=codes)
    t6 &= stocks["outDate"].notna().values[None, :]
    t1 = pd.DataFrame(cal.values[np.minimum(np.arange(len(cal)) + RET_START_LAG, len(cal) - 1)][:, None] >= out_arr[None, :], index=cal, columns=codes)
    t1 &= stocks["outDate"].notna().values[None, :]
    lines += [
        f"- t 日在市、t+{RET_END_LAG} 日已退市（按 S1-03 判定）：{pct(count(t6), n)}",
        f"- 其中 t+{RET_START_LAG} 日就已退市：{pct(count(t1), n)}",
        f"- t+{RET_END_LAG} 日之前已无行情（P(t+{RET_END_LAG}) 为空），收益自动为空的样本点：{pct(count(close.shift(-RET_END_LAG).isna() & close.shift(-RET_START_LAG).notna()), n)}",
        "",
        "因子日内退市股票：最后一次成交日，以及最后成交日收盘价相对其 20 个交易日前的涨跌（前 15 只）：",
        "",
    ]
    rows = []
    for c, od in out_d[out_d.notna() & (out_d <= SAMPLE_END)].sort_values().items():
        lt = last_trade[c]
        i = cal.get_loc(lt)
        p_last = close.at[lt, c]
        p_20 = close.iloc[max(i - 20, 0)][c]
        rows.append([c, f"{od:%Y-%m-%d}", f"{lt:%Y-%m-%d}", f"{p_last / p_20 - 1:+.1%}"])
    tab = pd.DataFrame(rows, columns=["code", "outDate", "最后成交日", "最后 20 个交易日涨跌"])
    lines.append(tab.head(15).to_string(index=False))
    lines.append("")
    lines.append(f"退市股最后 20 个交易日涨跌的中位数：{tab['最后 20 个交易日涨跌'].str.rstrip('%').astype(float).median():+.1f}%（{len(tab)} 只）")
    lines.append("")

    # ---------- 价格缺失 ----------
    f_nan = close.isna() | close.shift(MOM_WINDOW).isna()
    r_nan = close.shift(-RET_START_LAG).isna() | close.shift(-RET_END_LAG).isna()
    lines += [
        "## 现有公式下自动为空的样本点（不加任何规则时）",
        "",
        f"- MOM20 为空（P(t) 或 P(t−{MOM_WINDOW}) 缺）：{pct(count(f_nan), n)}",
        f"- R 为空（P(t+{RET_START_LAG}) 或 P(t+{RET_END_LAG}) 缺）：{pct(count(r_nan), n)}",
        f"- 两者都有：{pct(count(~f_nan & ~r_nan), n)}",
        "",
    ]

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
