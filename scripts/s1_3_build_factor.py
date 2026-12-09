"""S1-3 计算因子值 MOM20 和两版下期收益，存成长表；同时输出样本漏斗和涨跌停新旧对比。

口径：S0-01~S0-04、S1-03、S1-06~S1-08、S1-11~S1-14、S1-17~S1-19。具体步骤见 src/momentum/sample.py。

读：
  data/processed/daily_hfq_long.parquet（scripts/s1_1_check_raw.py 生成）
  data/processed/daily_raw_long.parquet（scripts/s1_1_check_unadjusted.py 生成，S1-14）
  data/raw/baostock/stock_basic_<最新>.csv、trade_dates_<起>_<止>.csv
写：
  data/processed/factor_return.parquet   每行一个 (因子日 t, 当天上市的股票 i)
     mom20        加完全部规则的因子（ST、新股、退市整理期、t 日停牌、窗口停牌的样本为 NaN）
     ret_raw      原始版下期收益（阶段 2 算 IC 用，S1-17）
     ret_exec     可实现版下期收益（阶段 3 分组回测用，S1-17；涨跌停按 S1-19）
     exec_lag     可实现版卖出日距 t 的交易日数（6 = 没顺延）
     其余列：close、trading、n_trade_20、mom20_base（不加规则的 S0-01 公式）、各项标记
  outputs/s1_3_hfq_breaks.csv           修正了的后复权断点（S1-06）
  outputs/s1_3_delist_periods.csv       识别出的退市整理期（S1-18）
  outputs/s1_3_sample_funnel.md         各条规则剔除了多少样本点
  outputs/s1_3_limit_compare.md         涨跌停新旧判断对比（S1-19 vs S1-10）

用法：uv run python scripts/s1_3_build_factor.py [--seed 0]
"""

import argparse
import random
import sys

import numpy as np
import pandas as pd

from momentum import paths
from momentum.config import DELIST_PERIOD_MAX_GAP, MOM_WINDOW, RET_END_LAG, SAMPLE_END, SAMPLE_START
from momentum.panel import factor_dates, require_margin, to_wide
from momentum.rawdata import load_calendar, load_stock_basic
from momentum.returns import forward_return_exec
from momentum.sample import build_sample
from momentum.tradability import limit_down_approx, limit_pct_approx, limit_up_approx
from momentum.universe import a_share_stocks, listed_mask, stock_pool

OUT_FILE = paths.PROCESSED / "factor_return.parquet"


def pct(a, b):
    return f"{a}（{a / b:.2%}）"


def funnel(s: pd.DataFrame) -> list[str]:
    n = len(s)
    st, new, dp = s["excluded_st"], s["excluded_new"], s["excluded_delist_period"]
    excl1 = st
    excl2 = excl1 | new
    excl3 = excl2 | dp
    t_susp = ~s["trading"]
    win = s["n_trade_20"] < 15
    base_nan = s["mom20_base"].isna()
    f_ok = s["mom20"].notna()
    raw_ok, exec_ok = s["ret_raw"].notna(), s["ret_exec"].notna()
    lag = s["exec_lag"]
    raw_susp_nan = s["sell_susp_t6"] & ~s["raw_delist"] & ~s["buy_susp"]
    raw_susp_delist = s["sell_susp_t6"] & s["raw_delist"]

    lines = [
        "# S1-3 样本漏斗",
        "",
        "由 scripts/s1_3_build_factor.py 生成，不要手改。",
        "",
        f"样本点 = 因子日 × 当天上市的股票（S0-03、S1-03）：{n}",
        "",
        "## 因子 MOM20（各条规则可以重叠，括号内为占全部样本点的比例）",
        "",
        f"- ST 当天剔除（S1-12）：{pct(int(st.sum()), n)}",
        f"- 新股，上市不满 60 个交易日（S1-11）：{pct(int(new.sum()), n)}",
        f"- 退市整理期（S1-18）：{pct(int(dp.sum()), n)}；其中同时是 ST 的 {int((dp & st).sum())}",
        f"- t 日停牌（S1-07）：{pct(int(t_susp.sum()), n)}",
        f"- [t−19, t] 内交易天数 < 15（S1-08）：{pct(int(win.sum()), n)}",
        f"- P(t) 或 P(t−20) 缺失（S0-01 公式本身）：{pct(int(base_nan.sum()), n)}",
        f"- 依次剔除：ST → 剩 {int((~excl1).sum())}；新股 → 剩 {int((~excl2).sum())}；退市整理期 → 剩 {int((~excl3).sum())}；"
        f"t 日停牌 → 剩 {int((~excl3 & ~t_susp).sum())}；窗口停牌 → 剩 {int((~excl3 & ~t_susp & ~win).sum())}；"
        f"价格缺失 → 剩 {int(f_ok.sum())}",
        f"- MOM20 非空：{pct(int(f_ok.sum()), n)}",
        "",
        "## 原始版收益 ret_raw（S1-17，阶段 2 用）",
        "",
        f"- t+1 停牌或已退市 → NaN：{pct(int(s['buy_susp'].sum()), n)}",
        f"- t+6 停牌（仍在上市期）：{pct(int(s['sell_susp_t6'].sum()), n)}；其中之后到退市再没成交、用退市终点价（S1-17 新加）"
        f" {int(raw_susp_delist.sum())}（MOM20 非空 {int((raw_susp_delist & f_ok).sum())}），其余记 NaN {int(raw_susp_nan.sum())}",
        f"- 用退市前最后成交价（S1-13、S1-17）合计：{pct(int(s['raw_delist'].sum()), n)}",
        f"- ret_raw 非空：{pct(int(raw_ok.sum()), n)}",
        f"- MOM20 与 ret_raw 都非空（阶段 2 可用样本）：{pct(int((f_ok & raw_ok).sum()), n)}",
        "",
        "## 可实现版收益 ret_exec（S1-17，阶段 3 用；涨跌停按 S1-19 精确判断）",
        "",
        f"- t+1 停牌 → NaN：{pct(int(s['buy_susp'].sum()), n)}",
        f"- t+1 涨停 → NaN：{pct(int((s['buy_limit_up'] & ~s['buy_susp']).sum()), n)}",
        f"- t+6 停牌或跌停、卖出顺延：{pct(int((lag > RET_END_LAG).sum()), n)}；顺延天数分布（exec_lag − 6）："
        f"{ {int(k): int(v) for k, v in (lag[lag > RET_END_LAG] - RET_END_LAG).value_counts().sort_index().head(10).items()} }，"
        f"最长 {int((lag.max() - RET_END_LAG)) if lag.notna().any() else 0} 天",
        f"- 退市前一直卖不出、用退市前最后成交价（S1-13）：{pct(int(s['exec_delist'].sum()), n)}",
        f"- 到数据截止日都卖不出、也没退市 → NaN：{pct(int((~s['buy_susp'] & ~s['buy_limit_up'] & ~exec_ok).sum()), n)}",
        f"- ret_exec 非空：{pct(int(exec_ok.sum()), n)}",
        f"- MOM20 与 ret_exec 都非空（阶段 3 可用样本）：{pct(int((f_ok & exec_ok).sum()), n)}",
        "",
    ]
    return lines


def window_21_diff(long: pd.DataFrame, s: pd.DataFrame, cal: pd.DatetimeIndex) -> str:
    """若 S1-08 改按 [t−20, t] 共 21 天数（门槛仍为停牌超过 5 天，即交易 < 16 天），会多剔多少。"""
    tr = long.assign(tr=long["tradestatus"].eq("1")).pivot(index="date", columns="code", values="tr")
    tr = tr.reindex(cal).fillna(False).astype(bool)
    n21 = tr.astype(float).rolling(21, min_periods=21).sum().to_numpy()
    # 按 (日期下标, 股票下标) 直接取值，避免大表 join
    rows = cal.get_indexer(pd.DatetimeIndex(s["date"]))
    cols = tr.columns.get_indexer(s["code"])
    if (rows < 0).any() or (cols < 0).any():
        raise RuntimeError("样本表里有日历或股票之外的 (日期, 股票)")
    n21_s = n21[rows, cols]
    excl = s["excluded_st"] | s["excluded_new"] | s["excluded_delist_period"]
    other_ok = (~excl & s["trading"] & s["mom20_base"].notna()).to_numpy()
    keep20 = (s["n_trade_20"] >= 15).to_numpy()
    keep21 = n21_s >= 16
    return (
        f"- 若按 [t−20, t] 共 21 天数、停牌超过 5 天剔除（交易 < 16 天）：比 S1-08 多剔 "
        f"{int((other_ok & keep20 & ~keep21).sum())} 个、少剔 {int((other_ok & ~keep20 & keep21).sum())} 个样本点。"
        "差别只在 t−20 日：它停牌时，21 天口径多数一天停牌。"
    )


def limit_compare(extra, long, stocks, cal, fd, seed) -> list[str]:
    """S1-19 精确判断 vs S1-10 近似判断。单位：(日期, 股票)，只数因子日内、上市期内、当天交易的。"""
    lp = extra["limit_panels"]
    codes = stocks["code"]
    hl = extra["listed_long"]  # 已修正断点的后复权长表；pctChg、close==high 不受缩放影响

    def wide(df, col):
        return to_wide(df, cal, col).reindex(columns=codes)

    trading, is_st = lp["trading"], lp["is_st"]
    La = limit_pct_approx(is_st)
    up_a = limit_up_approx(wide(hl, "pctChg"), wide(hl, "close"), wide(hl, "high"), trading, La)
    down_a = limit_down_approx(wide(hl, "pctChg"), wide(hl, "close"), wide(hl, "low"), trading, La)
    scope = (listed_mask(stocks, cal).reindex(columns=codes) & trading).loc[fd]

    def cnt(m):
        return int((m.loc[fd] & scope).values.sum())

    up_n, down_n = lp["up"], lp["down"]
    rows = [
        ("涨停", cnt(up_a), cnt(up_n), cnt(up_a & up_n), cnt(up_a & ~up_n), cnt(~up_a & up_n)),
        ("跌停", cnt(down_a), cnt(down_n), cnt(down_a & down_n), cnt(down_a & ~down_n), cnt(~down_a & down_n)),
    ]
    tab = pd.DataFrame(rows, columns=["", "旧（S1-10 近似）", "新（S1-19 精确）", "两者都判是", "只有旧判是", "只有新判是"])
    diff = ((up_a ^ up_n) | (down_a ^ down_n)).loc[fd] & scope
    n_diff = int(diff.values.sum())

    # 抽 5 个不一致的样本点，列出当天数据
    where = np.argwhere(diff.to_numpy())
    rng = random.Random(seed)
    picks = rng.sample(range(len(where)), min(5, len(where)))
    raw_l = extra["listed_long_raw"].set_index(["date", "code"])
    hfq_l = hl.set_index(["date", "code"])
    detail = []
    for k in sorted(picks):
        i, j = where[k]
        d, c = diff.index[i], diff.columns[j]
        r, h = raw_l.loc[(d, c)], hfq_l.loc[(d, c)]
        detail.append(
            {
                "date": f"{d:%Y-%m-%d}",
                "code": c,
                "isST": r["isST"],
                "L_新": int(lp["L"].at[d, c]),
                "L_旧": La.at[d, c],
                "不复权preclose": r["preclose"],
                "不复权close": r["close"],
                "不复权high": r["high"],
                "不复权low": r["low"],
                "涨停价": lp["up_cents"].at[d, c] / 100,
                "跌停价": lp["down_cents"].at[d, c] / 100,
                "pctChg": h["pctChg"],
                "旧涨/跌": f"{int(up_a.at[d, c])}/{int(down_a.at[d, c])}",
                "新涨/跌": f"{int(up_n.at[d, c])}/{int(down_n.at[d, c])}",
            }
        )
    # 不一致的原因粗分类
    gem302 = np.array([c.startswith("sz.302") for c in codes])
    gem_st = np.array([c.startswith(("sz.300", "sz.301", "sz.302", "sh.688")) for c in codes])[None, :] & is_st.to_numpy()
    d_np = diff.to_numpy()
    st_gem_n = int((d_np & gem_st[cal.get_indexer(fd)]).sum())
    n302 = int((d_np & gem302[None, :]).sum())
    lines = [
        "# 涨跌停新旧判断对比（S1-19 精确 vs S1-10 近似）",
        "",
        "由 scripts/s1_3_build_factor.py 生成，不要手改。",
        "",
        "范围：因子日 × 当天上市且 tradestatus = 1 的 (日期, 股票)，共 " + str(int(scope.values.sum())) + " 个。",
        "旧：后复权 pctChg ≥ L − 0.5 且 close = high（跌停对称），L 按 S1-10。新：不复权 close = 按不复权 preclose 算的涨跌停价，L 按 S1-19（退市整理期首日不判断）。",
        "",
        tab.to_string(index=False),
        "",
        f"判断结果不同（涨停或跌停任一不同）的 (日期, 股票)：{n_diff} 个。"
        f"其中创业板/科创板 ST（阈值旧 5%、新 20%）{st_gem_n} 个，sz.302132（旧 10%、新 20%）{n302} 个，其余 {n_diff - st_gem_n - n302} 个。",
        "",
        f"随机抽 5 个不一致的（--seed {seed}）：",
        "",
        pd.DataFrame(detail).to_string(index=False) if detail else "无",
        "",
    ]
    return lines


def first_day_effect(extra, sample, cal, fd) -> list[str]:
    """S1-19 的整理期首日规则改变了多少个 ret_exec：不加这条重算一遍，逐个比较。"""
    lp, pn = extra["limit_panels"], extra["panels"]
    fdm = lp["first_day"]
    n_up = int((lp["up_before_first_day_rule"] & fdm).values.sum())
    n_dn = int((lp["down_before_first_day_rule"] & fdm).values.sum())
    r0, lag0, _ = forward_return_exec(
        pn["close"], pn["trading"], pn["listed"], lp["up_before_first_day_rule"], lp["down_before_first_day_rule"], pn["dpx"], cal
    )
    rows = cal.get_indexer(pd.DatetimeIndex(sample["date"]))
    cols = r0.columns.get_indexer(sample["code"])
    old = r0.to_numpy()[rows, cols]
    new = sample["ret_exec"].to_numpy()
    changed = ~((np.isnan(old) & np.isnan(new)) | np.isclose(old, new, rtol=0, atol=1e-12))
    usable = sample["mom20"].notna().to_numpy()
    lines = [
        f"整理期首日共 {int(fdm.values.sum())} 个 (日期, 股票)；不加 S1-19 首日规则时，其中判成涨停 {n_up} 个、跌停 {n_dn} 个。",
        f"S1-19 首日规则改变的 ret_exec 样本点：{int(changed.sum())} 个（其中 MOM20 非空的 {int((changed & usable).sum())} 个）；"
        f"原来是 NaN、现在有值的 {int((changed & np.isnan(old)).sum())} 个，数值改变的 {int((changed & ~np.isnan(old) & ~np.isnan(new)).sum())} 个。",
    ]
    if changed.any():
        x = sample.loc[changed, ["date", "code", "mom20", "ret_exec", "exec_lag"]].copy()
        x["ret_exec_不加首日规则"] = old[changed]
        x["exec_lag_不加首日规则"] = lag0.to_numpy()[rows, cols][changed]
        lines += ["", x.head(15).to_string(index=False)]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cal = load_calendar()
    fd = factor_dates(cal, SAMPLE_START, SAMPLE_END)  # 决策 S0-03
    require_margin(cal, fd, before=MOM_WINDOW, after=RET_END_LAG)

    stocks = stock_pool(a_share_stocks(load_stock_basic()), cal)  # 决策 S0-02、S1-03
    long = pd.read_parquet(paths.PROCESSED / "daily_hfq_long.parquet")
    long_raw = pd.read_parquet(paths.PROCESSED / "daily_raw_long.parquet")  # 决策 S1-14
    for name, df in [("后复权", long), ("不复权", long_raw)]:
        missing = sorted(set(stocks["code"]) - set(df["code"]))
        if missing:
            raise RuntimeError(f"有 {len(missing)} 只股票没有{name}日线，先补拉：{missing[:10]}")
    long = long[long["code"].isin(stocks["code"])]
    long_raw = long_raw[long_raw["code"].isin(stocks["code"])]

    sample, extra = build_sample(long, stocks, cal, fd, long_raw)
    sample.to_parquet(OUT_FILE, index=False)
    extra["breaks"].to_csv(paths.OUTPUTS / "s1_3_hfq_breaks.csv", index=False)
    extra["delist_periods"].to_csv(paths.OUTPUTS / "s1_3_delist_periods.csv", index=False)

    lines = funnel(sample)
    lines.insert(lines.index("## 原始版收益 ret_raw（S1-17，阶段 2 用）") - 1, window_21_diff(long, sample, cal))
    per = extra["delist_periods"]
    dp_codes = sample.loc[sample["excluded_delist_period"], "code"].nunique()
    fd_lines = first_day_effect(extra, sample, cal, fd)
    lines += [
        "## 退市整理期（S1-18）",
        "",
        f"识别出 {len(per)} 只（isST 1→0 后 pos(outDate) − pos(1→0) ≤ {DELIST_PERIOD_MAX_GAP}）；因子日内命中 {dp_codes} 只、{int(sample['excluded_delist_period'].sum())} 个样本点。",
        f"gap = pos(outDate) − pos(isST 1→0 那天) 的分布：{ {int(k): int(v) for k, v in per['gap'].value_counts().sort_index().items()} }",
        "清单：outputs/s1_3_delist_periods.csv",
        "",
    ] + fd_lines + [
        "## 后复权断点修正（S1-06）",
        "",
        extra["breaks"].to_string(index=False) if len(extra["breaks"]) else "无",
        "",
        "## 分布",
        "",
        sample[["mom20", "ret_raw", "ret_exec"]].describe(percentiles=[0.01, 0.5, 0.99]).to_string(),
        "",
        "## 绝对值最大的 5 个（核对用）",
        "",
    ]
    for col in ["mom20", "ret_raw", "ret_exec"]:
        top = sample.loc[sample[col].abs().nlargest(5).index, ["date", "code", col]]
        lines += [f"{col}：", top.to_string(index=False), ""]
    out = paths.OUTPUTS / "s1_3_sample_funnel.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    cmp_lines = limit_compare(extra, long, stocks, cal, fd, args.seed)
    cmp_out = paths.OUTPUTS / "s1_3_limit_compare.md"
    cmp_out.write_text("\n".join(cmp_lines), encoding="utf-8")
    print("\n".join(cmp_lines))
    print(f"写出 {OUT_FILE}（{len(sample)} 行）、{out}、{cmp_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
