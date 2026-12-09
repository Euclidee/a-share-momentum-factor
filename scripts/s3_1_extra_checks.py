"""S3-1 上线前补充检查（作者 2026-12-08 要求的三项），只做检查，不改任何决策口径。

1. 用 ret_raw 再做一遍 5 组分组，与 ret_exec 并排：各组年化、多空年化；每组被"t+1 涨停买不进"剔除的样本数。
2. 可实现版用退市终点价的样本从 467（S1-2 版）变成 915（现版）的原因，按来源拆开。
3. 每组每期平均换手率，以及"第 1 组 − 全市场等权"超额归零时的单边成本（估算）。

读：
  data/processed/factor_return.parquet（scripts/s1_3_build_factor.py 生成）
  data/processed/daily_hfq_long.parquet、daily_raw_long.parquet（第 2 项按旧口径重算 R_exec 用）
写：
  outputs/s3_1_extra_checks.md

用法：uv run python scripts/s3_1_extra_checks.py
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from momentum import paths
from momentum.backtest import group_period_returns, nav, perf_stats, rebalance_dates
from momentum.config import N_GROUPS, REBALANCE_STEP, SAMPLE_END, SAMPLE_START
from momentum.factors import mom_with_rules
from momentum.panel import factor_dates, to_wide
from momentum.rawdata import load_calendar, load_stock_basic
from momentum.returns import forward_return_exec
from momentum.sample import build_sample
from momentum.tradability import limit_down_approx, limit_pct_approx, limit_up_approx
from momentum.universe import a_share_stocks, new_stock_mask, stock_pool

IN_FILE = paths.PROCESSED / "factor_return.parquet"
OUT_MD = paths.OUTPUTS / "s3_1_extra_checks.md"


def pc(x):
    return f"{x:+.2%}"


# ---------- 1. ret_raw vs ret_exec ----------
def check_raw_vs_exec(sample, rd) -> list[str]:
    out = {}
    for ret in ["ret_exec", "ret_raw"]:
        gr, det = group_period_returns(sample, rd, ret=ret)
        all_eq = det.groupby("date")[ret].mean().reindex(rd)
        row = {f"第 {k} 组": perf_stats(gr[k])["ann_ret"] for k in range(1, N_GROUPS + 1)}
        row["多空（第 5 组 − 第 1 组）"] = perf_stats(gr[N_GROUPS] - gr[1])["ann_ret"]
        row["第 1 组 − 全市场等权"] = perf_stats(gr[1] - all_eq)["ann_ret"]
        row["全市场等权"] = perf_stats(all_eq)["ann_ret"]
        out[ret] = (row, det)
    tab = pd.DataFrame({"R_exec（S3 主结果）": out["ret_exec"][0], "R_raw（参考）": out["ret_raw"][0]})
    tab["R_raw − R_exec"] = tab["R_raw（参考）"] - tab["R_exec（S3 主结果）"]
    tab = tab.map(pc)

    # 涨停买不进的样本按 R_raw 分组口径归组（R_raw 保留涨停样本，所以它们在 R_raw 的分组里有组号）
    det_raw = out["ret_raw"][1]
    lu = det_raw[det_raw["buy_limit_up"]]
    g = det_raw.groupby("group")
    lu_tab = pd.DataFrame(
        {
            "R_raw 口径样本数": g.size(),
            "t+1 涨停买不进": lu.groupby("group").size(),
            "涨停样本平均 R_raw": lu.groupby("group")["ret_raw"].mean(),
            "非涨停样本平均 R_raw": det_raw[~det_raw["buy_limit_up"]].groupby("group")["ret_raw"].mean(),
        }
    ).fillna(0)
    lu_tab["占比"] = (lu_tab["t+1 涨停买不进"] / lu_tab["R_raw 口径样本数"]).map("{:.2%}".format)
    for c in ["涨停样本平均 R_raw", "非涨停样本平均 R_raw"]:
        lu_tab[c] = lu_tab[c].map("{:+.4f}".format)
    lu_tab["t+1 涨停买不进"] = lu_tab["t+1 涨停买不进"].astype(int)
    lu_tab.index = [f"第 {k} 组" for k in lu_tab.index]
    s_rd = sample[sample["date"].isin(rd) & sample["mom20"].notna()]
    lu_all = int(s_rd["buy_limit_up"].sum())
    lu_nan_raw = int((s_rd["buy_limit_up"] & s_rd["ret_raw"].isna()).sum())
    return [
        "## 1. 用 R_raw 再分一遍组，与 R_exec 并排",
        "",
        "两版分组都按 S3-01~S3-04：调仓日 d_0, d_5, …（97 期），按当天 MOM20 分 5 组，组内等权，年化按 S3-04。",
        "区别只在收益和样本：R_exec 组只用 MOM20、R_exec 都非空的股票；R_raw 组只用 MOM20、R_raw 都非空的股票（S1-17 原始版：t+1 涨停照样买入，t+6 跌停照样卖出）。",
        "",
        tab.to_string(),
        "",
        "每组被\"t+1 涨停买不进\"剔除的样本数。组号用 R_raw 口径的分组（这些样本 R_exec 为空，在 R_exec 分组里没有组号）：",
        "",
        lu_tab[["R_raw 口径样本数", "t+1 涨停买不进", "占比", "涨停样本平均 R_raw", "非涨停样本平均 R_raw"]].to_string(),
        "",
        f"97 个调仓日、MOM20 非空的样本里，t+1 涨停共 {lu_all} 个；其中 {lu_nan_raw} 个 R_raw 也为空（t+6 停牌），不在上表里。",
        "",
    ]


# ---------- 2. 退市终点价 467 → 915 ----------
def check_delist_count(sample) -> list[str]:
    cal = load_calendar()
    fd = factor_dates(cal, SAMPLE_START, SAMPLE_END)
    stocks = stock_pool(a_share_stocks(load_stock_basic()), cal)
    long = pd.read_parquet(paths.PROCESSED / "daily_hfq_long.parquet")
    long_raw = pd.read_parquet(paths.PROCESSED / "daily_raw_long.parquet")
    long = long[long["code"].isin(stocks["code"])]
    long_raw = long_raw[long_raw["code"].isin(stocks["code"])]
    _, extra = build_sample(long, stocks, cal, fd, long_raw)
    lp, pn = extra["limit_panels"], extra["panels"]
    codes = stocks["code"]
    hl = extra["listed_long"]

    def wide(col):
        return to_wide(hl, cal, col).reindex(columns=codes)

    trading, is_st = lp["trading"], lp["is_st"]
    La = limit_pct_approx(is_st)
    up_old = limit_up_approx(wide("pctChg"), wide("close"), wide("high"), trading, La)  # S1-10
    down_old = limit_down_approx(wide("pctChg"), wide("close"), wide("low"), trading, La)
    up_new, down_new = lp["up"], lp["down"]  # S1-19

    rows = sample[["date", "code"]]
    ri = cal.get_indexer(pd.DatetimeIndex(rows["date"]))
    ci = pd.Index(codes).get_indexer(rows["code"])

    def exec_delist(up, down):
        _, _, d = forward_return_exec(pn["close"], trading, pn["listed"], up, down, pn["dpx"], cal)
        return d.to_numpy()[ri, ci]

    a = exec_delist(up_old, down_old)  # S1-2 版口径
    b = exec_delist(up_old, down_new)  # 只换跌停判断
    c = exec_delist(up_new, down_new)  # 现版
    if not np.array_equal(c, sample["exec_delist"].to_numpy()):
        raise RuntimeError("现版重算结果与 factor_return.parquet 不一致")

    # MOM20 非空口径：旧版 MOM20 没有 S1-18 整理期剔除
    f = mom_with_rules(pn["close"], trading, cal)
    new = new_stock_mask(stocks, cal).reindex(columns=codes)
    f_old = f.where(~(is_st | new)).to_numpy()[ri, ci]
    m_old = ~np.isnan(f_old)
    m_new = sample["mom20"].notna().to_numpy()
    in_dp = sample["excluded_delist_period"].to_numpy()

    # 新增样本：卖不出的原因，看从 t+6 到退市，旧规则下第一个可卖日为什么在新规则下不可卖
    gained = c & ~a
    lost = a & ~c
    g_codes = sample.loc[gained, "code"]
    T = len(cal)
    sell_old = (pn["listed"] & trading & ~down_old).to_numpy()
    dn_new = down_new.to_numpy()
    reason = []
    st_np = is_st.to_numpy()
    raw_close = to_wide(extra["listed_long_raw"], cal, "close").reindex(columns=codes).to_numpy(float)
    for r_, c_ in zip(ri[gained], ci[gained]):
        e = r_ + 6
        q = e + int(np.argmax(sell_old[e:, c_])) if sell_old[e:, c_].any() else None
        if q is None:
            reason.append(("旧规则下也找不到可卖日", "", np.nan))
            continue
        board = "创业板/科创板" if codes.iloc[c_].startswith(("sz.300", "sz.301", "sz.302", "sh.688")) else "主板"
        why = "新规则判跌停、旧规则没判" if dn_new[q, c_] else "其他"
        reason.append((why, f"{board}{' ST' if st_np[q, c_] else ''}", raw_close[q, c_]))
    rs = pd.DataFrame(reason, columns=["原因", "板块", "旧规则可卖日的不复权收盘价"])
    by_why = rs.groupby(["原因", "板块"]).agg(样本数=("原因", "size"), 价格中位数=("旧规则可卖日的不复权收盘价", "median"))
    by_stock = g_codes.value_counts()

    lines = [
        "## 2. 可实现版退市终点价样本：467 → 915",
        "",
        "467 是 S1-2 版（2026-12-06）的数，915 是现版；两个数都按全部样本点数（因子日 × 当天上市），不管 MOM20 是否为空。",
        "做法：用现在的数据，只把涨跌停判断换回 S1-10 近似，重算 R_exec，逐个样本比较。",
        "",
        "| 口径 | 用退市终点价的样本数 | 相对上一行 |",
        "|---|---|---|",
        f"| S1-10 涨停 + S1-10 跌停（S1-2 版口径） | {int(a.sum())} | |",
        f"| S1-10 涨停 + S1-19 跌停 | {int(b.sum())} | {int(b.sum() - a.sum()):+d} |",
        f"| S1-19 涨停 + S1-19 跌停（现版） | {int(c.sum())} | {int(c.sum() - b.sum()):+d} |",
        "",
        "按来源：",
        f"- S1-17 原始版：0。S1-17 只改原始版 R_raw（t+6 停牌直到退市改用终点价），可实现版本来就用终点价（S1-09 起如此）。原始版自己的退市终点价样本 89 → {int(sample['raw_delist'].sum())}，增加的 {int(sample['raw_delist'].sum()) - 89} 个来自 S1-17。",
        "- S1-18 整理期剔除：0。它只把 MOM20 置空，不改 R_exec；影响的是\"MOM20 非空\"的子集，见下。",
        "- S1-19 整理期首日规则：0（outputs/s1_3_sample_funnel.md）。",
        f"- 其他，即涨跌停改为精确判断（S1-10 → S1-19）：{int(c.sum() - a.sum()):+d}。其中跌停判断 {int(b.sum() - a.sum()):+d}，涨停判断 {int(c.sum() - b.sum()):+d}。",
        f"- 逐个比较：现版有、旧口径没有的 {int(gained.sum())} 个；旧口径有、现版没有的 {int(lost.sum())} 个。",
        "",
        "新增样本卖不出的原因：取旧口径下从 t+6 起第一个可卖日，看它在新口径下为什么不能卖。",
        "",
        by_why.to_string(),
        "",
        f"新增样本涉及 {by_stock.size} 只股票，样本数最多的 10 只：{', '.join(f'{k}（{v}）' for k, v in by_stock.head(10).items())}。",
        "",
        "MOM20 非空的子集（阶段 3 实际用得上的）：",
        f"- 旧口径（S1-10 涨跌停、没有 S1-18）：{int((a & m_old).sum())} 个。",
        f"- 现版：{int((c & m_new).sum())} 个；其中被 S1-18 整理期剔除掉的（现版 MOM20 为空、旧口径非空）{int((c & m_old & ~m_new).sum())} 个，均在整理期内：{bool(((c & m_old & ~m_new) <= in_dp).all())}。",
        "",
    ]
    return lines


# ---------- 3. 换手率与成本 ----------
def check_turnover(sample, rd) -> list[str]:
    gr, det = group_period_returns(sample, rd)
    all_eq = det.groupby("date")["ret_exec"].mean().reindex(rd)
    hold: dict = {k: [set(det.loc[(det["date"] == d) & (det["group"] == k), "code"]) for d in rd] for k in range(1, N_GROUPS + 1)}
    hold["全市场等权"] = [set(det.loc[det["date"] == d, "code"]) for d in rd]

    def turnover(sets):
        # 本期持仓中上期没有的股票占比；第 1 期没有上期，不算
        return np.array([len(sets[j] - sets[j - 1]) / len(sets[j]) for j in range(1, len(sets))])

    tau: dict = {k: turnover(v) for k, v in hold.items()}
    to_tab = pd.DataFrame(
        {"每期平均换手率": {k if isinstance(k, str) else f"第 {k} 组": v.mean() for k, v in tau.items()},
         "中位数": {k if isinstance(k, str) else f"第 {k} 组": np.median(v) for k, v in tau.items()},
         "最大": {k if isinstance(k, str) else f"第 {k} 组": v.max() for k, v in tau.items()}}
    ).map("{:.1%}".format)

    ex = (gr[1] - all_eq).to_numpy()
    st = perf_stats(pd.Series(ex))
    t1 = np.concatenate([[0.0], tau[1]])
    ta = np.concatenate([[0.0], tau["全市场等权"]])

    def final_nav(cost, bench_cost):
        # 每期成本 = 2 × 单边成本 × 换手率（卖出上期有、本期没有的，买入本期新进的，金额各约为换手率）
        r = ex - 2 * cost * t1 + (2 * cost * ta if bench_cost else 0)
        return nav(pd.Series(r)).iloc[-1] - 1

    be_a = brentq(lambda x: final_nav(x, False), 0, 0.05)
    be_b = brentq(lambda x: final_nav(x, True), 0, 0.05)
    approx = ex.mean() / (2 * tau[1].mean())
    return [
        "## 3. 换手率与交易成本估算",
        "",
        "换手率：第 j 期第 k 组持仓里，第 j−1 期该组没有的股票所占比例 |G_{k,j} − G_{k,j−1}| / |G_{k,j}|。第 1 期没有上期，不算，所以是 96 期的平均。",
        "",
        to_tab.to_string(),
        "",
        f"\"第 1 组 − 全市场等权\"每期超额（不扣成本）：每期平均 {ex.mean():+.4%}，按 S3-04 年化 {st['ann_ret']:+.2%}，年化波动 {st['ann_vol']:.2%}，最大回撤 {st['max_dd']:.2%}。",
        "",
        "估算方法：每期成本 = 2 × c × 换手率（卖出离开的股票、买入新进的股票，金额各约为组合的换手率那么多；c 为单边成本）。从每期超额里扣掉，复利 97 期，求让净值终值回到 1 的 c。",
        f"- 只扣第 1 组的成本：c = {be_a * 1e4:.1f} 个基点。",
        f"- 第 1 组和全市场等权各扣各的成本（全市场等权换手率 {tau['全市场等权'].mean():.1%}）：c = {be_b * 1e4:.1f} 个基点。",
        f"- 不复利的粗算：每期平均超额 / (2 × 第 1 组平均换手率) = {ex.mean():.4%} / (2 × {tau[1].mean():.1%}) = {approx * 1e4:.1f} 个基点。",
        "",
        "这个估算没算的：等权组合每期把留下的股票调回等权的交易、建仓和最后清仓的两次交易、冲击成本随股票流动性的差别、顺延卖出期间资金被占用。前两项会让实际成本更高，所以上面的 c 偏高（判断）。",
        "",
    ]


def main():
    sample = pd.read_parquet(IN_FILE)
    days = pd.DatetimeIndex(sorted(sample["date"].unique()))
    rd = rebalance_dates(days, REBALANCE_STEP, 0)
    lines = [
        "# S3-1 补充检查",
        "",
        "由 scripts/s3_1_extra_checks.py 生成，不要手改。只做检查，不改 S3-01~S3-04 的口径和结论。",
        "",
    ]
    lines += check_raw_vs_exec(sample, rd)
    lines += check_delist_count(sample)
    lines += check_turnover(sample, rd)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"写出 {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
