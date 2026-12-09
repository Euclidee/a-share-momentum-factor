"""S3-1 分组回测与多空组合。

口径：S3-01（5 组，第 1 组 MOM20 最低，并列取平均名次）、S3-02（每 5 个因子日调仓，起点 d_0；
组收益 = 该组 R_exec 均值；顺延卖出照样计入）、S3-03（组内等权）、S3-04（年化、波动、夏普、回撤公式；
多空 = 第 5 组 − 第 1 组，另报第 1 组 − 第 5 组作说明）。收益用 R_exec（S1-17 可实现版）。

读：
  data/processed/factor_return.parquet（scripts/s1_3_build_factor.py 生成）
写：
  outputs/s3_1_group_period_returns.csv   每期各组收益、多空收益（起点 d_0）
  outputs/s3_1_group_backtest.md          各组和多空的指标表、单调性评价、顺延/退市样本占比、起点敏感性
  outputs/s3_1_nav.png                    各组净值曲线 + 多空净值曲线

用法：uv run python scripts/s3_1_group_backtest.py
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy import stats  # noqa: E402

from momentum import paths  # noqa: E402
from momentum.backtest import group_period_returns, nav, perf_stats, rebalance_dates  # noqa: E402
from momentum.config import ANNUAL_DAYS, N_GROUPS, REBALANCE_STEP, RET_END_LAG  # noqa: E402

IN_FILE = paths.PROCESSED / "factor_return.parquet"
OUT_CSV = paths.OUTPUTS / "s3_1_group_period_returns.csv"
OUT_MD = paths.OUTPUTS / "s3_1_group_backtest.md"
OUT_PNG = paths.OUTPUTS / "s3_1_nav.png"


def set_cjk_font():
    for name in ["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def stats_table(gr: pd.DataFrame, all_eq: pd.Series) -> tuple[pd.DataFrame, dict]:
    series = {f"第 {k} 组": gr[k] for k in range(1, N_GROUPS + 1)}
    series[f"多空（第 {N_GROUPS} 组 − 第 1 组）"] = gr[N_GROUPS] - gr[1]  # 决策 S3-04：不翻转符号
    series[f"说明：第 1 组 − 第 {N_GROUPS} 组"] = gr[1] - gr[N_GROUPS]
    series["参考：全部样本等权"] = all_eq  # 不是决策要求的指标，只用来看各组收益里有多少是全市场共同的
    series["第 1 组 − 全部样本等权"] = gr[1] - all_eq  # 作者 2026-12-08 要求单列：第 1 组相对全市场等权的超额
    rows = []
    for name, r in series.items():
        s = perf_stats(r)
        rows.append([name, s["periods"], s["days"], s["final_nav"], s["ann_ret"], s["ann_vol"], s["sharpe"], s["max_dd"], s["mean_period_ret"], s["win_ratio"]])
    tab = pd.DataFrame(rows, columns=["组合", "期数", "交易天数 D", "净值终值", "年化收益", "年化波动", "夏普", "最大回撤", "每期平均收益", "每期为正占比"])
    return tab, series


def fmt_table(tab: pd.DataFrame) -> str:
    t = tab.copy()
    for c in ["年化收益", "年化波动", "最大回撤", "每期平均收益", "每期为正占比"]:
        t[c] = t[c].map("{:+.2%}".format if c in ("年化收益", "每期平均收益") else "{:.2%}".format)
    t["净值终值"] = t["净值终值"].map("{:.4f}".format)
    t["夏普"] = t["夏普"].map("{:+.3f}".format)
    return t.to_string(index=False)


def monotonic_sentence(ann: list[float]) -> str:
    diffs = np.diff(ann)
    rho = stats.spearmanr(range(1, len(ann) + 1), ann).statistic
    if (diffs < 0).all():
        shape = "从第 1 组到第 5 组严格单调递减"
    elif (diffs > 0).all():
        shape = "从第 1 组到第 5 组严格单调递增"
    else:
        bad = [f"第 {i + 1}→{i + 2} 组" for i, x in enumerate(diffs) if x > 0] if rho < 0 else [f"第 {i + 1}→{i + 2} 组" for i, x in enumerate(diffs) if x < 0]
        shape = f"整体{'递减' if rho < 0 else '递增'}但不严格单调（{', '.join(bad)} 方向相反）"
    return f"各组年化收益{shape}；组号与年化收益的 Spearman 相关 = {rho:+.2f}。"


def main():
    sample = pd.read_parquet(IN_FILE)
    days = pd.DatetimeIndex(sorted(sample["date"].unique()))

    # 决策 S3-02：起点 d_0，每 5 个因子日调仓
    rd = rebalance_dates(days, REBALANCE_STEP, 0)
    gr, detail = group_period_returns(sample, rd)
    if gr.isna().any().any():
        raise RuntimeError(f"有调仓日某组没有股票：{gr[gr.isna().any(axis=1)].index.tolist()[:5]}")
    all_eq = detail.groupby("date")["ret_exec"].mean().reindex(rd)  # 同一批股票不分组、等权
    tab, series = stats_table(gr, all_eq)

    out = gr.copy()
    out.columns = [f"g{k}" for k in out.columns]
    out["ls_5m1"] = gr[N_GROUPS] - gr[1]
    out["n"] = detail.groupby("date").size().reindex(rd).values
    out.to_csv(OUT_CSV)

    # 顺延卖出、退市终点价样本在各组的占比（决策 S3-02）
    detail["rolled"] = detail["exec_lag"] > RET_END_LAG
    occ = detail.groupby("group").agg(
        样本数=("code", "size"),
        顺延卖出=("rolled", "sum"),
        退市终点价=("exec_delist", "sum"),
        每期平均只数=("code", lambda s: len(s) / len(rd)),
    )
    occ["顺延占比"] = (occ["顺延卖出"] / occ["样本数"]).map("{:.2%}".format)
    occ["退市终点价占比"] = (occ["退市终点价"] / occ["样本数"]).map("{:.3%}".format)
    occ["每期平均只数"] = occ["每期平均只数"].map("{:.1f}".format)
    occ.index = [f"第 {k} 组" for k in occ.index]
    rolled_ret = detail.groupby(["group", "rolled"])["ret_exec"].mean().unstack("rolled")
    rolled_ret.columns = ["未顺延样本平均 R_exec", "顺延样本平均 R_exec"]
    rolled_ret.index = [f"第 {k} 组" for k in rolled_ret.index]
    n_per = detail.groupby("date").size()

    # 起点敏感性（d_1~d_4 只作参考）
    sens = []
    for k in range(REBALANCE_STEP):
        g_k, _ = group_period_returns(sample, rebalance_dates(days, REBALANCE_STEP, k))
        ann = [perf_stats(g_k[j])["ann_ret"] for j in range(1, N_GROUPS + 1)]
        ls = perf_stats(g_k[N_GROUPS] - g_k[1])
        sens.append([f"d_{k}", len(g_k)] + [f"{a:+.1%}" for a in ann] + [f"{ls['ann_ret']:+.1%}", f"{ls['sharpe']:+.2f}", f"{ls['max_dd']:.1%}"])
    sens = pd.DataFrame(sens, columns=["起点", "期数"] + [f"第 {k} 组年化" for k in range(1, N_GROUPS + 1)] + ["多空年化", "多空夏普", "多空最大回撤"])

    ann = tab["年化收益"].iloc[:N_GROUPS].tolist()
    ls = tab.iloc[N_GROUPS]
    lines = [
        "# S3-1 分组回测",
        "",
        "由 scripts/s3_1_group_backtest.py 生成，不要手改。",
        "",
        f"每 {REBALANCE_STEP} 个因子日调仓一次，起点 d_0 = {rd[0]:%Y-%m-%d}，共 {len(rd)} 期（S3-02）。每期按调仓日 t 的 MOM20 分 {N_GROUPS} 组，第 1 组最低；"
        "只用 MOM20 和 R_exec 都非空的股票；组内等权，组收益 = 该组 R_exec 的均值（S3-01、S3-03）。",
        "R_exec：t+1 收盘买入、t+6 收盘卖出；t+1 停牌或涨停买不进则不计入；t+6 停牌或跌停顺延卖出；到退市都卖不出用退市前最后成交价（S1-17、S1-19）。",
        f"每期可用股票数：最少 {n_per.min()}，中位数 {int(n_per.median())}，最多 {n_per.max()}。",
        "",
        f"指标（S3-04）：年化收益 = 净值终值^({ANNUAL_DAYS}/D) − 1，D = 5 × 期数；年化波动 = 每期收益标准差 × √({ANNUAL_DAYS}/5)；"
        "夏普 = 年化收益 / 年化波动，无风险利率记为 0；最大回撤按每期净值（含起点 1）计算。不计交易成本。",
        "",
        fmt_table(tab),
        "",
        "\"参考：全部样本等权\"不是决策要求的指标：同一批股票不分组、等权，同样每 5 日调仓，用来看各组收益里有多少是全市场共同涨跌。"
        "\"第 1 组 − 全部样本等权\"是每期第 1 组收益减全部样本等权收益，再按 S3-04 复利和年化。",
        "",
        "## 单调性",
        "",
        monotonic_sentence(ann),
        "",
        f"## 多空组合（第 {N_GROUPS} 组 − 第 1 组，S3-04，结果照实报告、不翻转符号）",
        "",
        f"- 年化收益 {ls['年化收益']:+.2%}，夏普 {ls['夏普']:+.3f}，最大回撤 {ls['最大回撤']:.2%}，年化波动 {ls['年化波动']:.2%}。",
        f"- 说明：反过来的第 1 组 − 第 {N_GROUPS} 组，年化收益 {tab.iloc[N_GROUPS + 1]['年化收益']:+.2%}，夏普 {tab.iloc[N_GROUPS + 1]['夏普']:+.3f}，"
        f"最大回撤 {tab.iloc[N_GROUPS + 1]['最大回撤']:.2%}。两者不是简单的相反数：多空每期收益相减后再复利，复利不对称。",
        "",
        "## 顺延卖出、退市终点价样本的占比（S3-02）",
        "",
        occ[["每期平均只数", "样本数", "顺延卖出", "顺延占比", "退市终点价", "退市终点价占比"]].to_string(),
        "",
        rolled_ret.map(lambda x: f"{x:+.4f}").to_string(),
        "",
        "## 起点敏感性（d_1~d_4 只作参考，S3-02）",
        "",
        sens.to_string(index=False),
        "",
        "图：outputs/s3_1_nav.png。每期明细：outputs/s3_1_group_period_returns.csv。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    font = set_cjk_font()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    x = list(rd) + [days[min(days.get_loc(rd[-1]) + REBALANCE_STEP, len(days) - 1)]]  # 第 j 期末的净值画在下一个调仓日
    colors = ["#b2182b", "#ef8a62", "#636363", "#67a9cf", "#2166ac"]  # 深色，避免浅黄看不清
    for k in range(1, N_GROUPS + 1):
        ax1.plot(x, nav(gr[k]).values, color=colors[k - 1], lw=1.6, label=f"第 {k} 组（年化 {ann[k - 1]:+.1%}）")
    ax1.axhline(1, color="black", lw=0.6)
    ax1.set_ylabel("净值（起点 1）")
    ax1.legend(loc="upper left", fontsize=9, framealpha=1)
    ax1.set_title(f"MOM20 五分组净值（每 5 日调仓，组内等权，R_exec，不计成本），{rd[0]:%Y-%m}~{days[-1]:%Y-%m}")
    rev = tab.iloc[N_GROUPS + 1]
    # 图里用"减"字：字体没有 U+2212 减号
    ax2.plot(x, nav(series[f"多空（第 {N_GROUPS} 组 − 第 1 组）"]).values, color="#c0392b", lw=1.8, label=f"多空：第 5 组减第 1 组（年化 {ls['年化收益']:+.1%}）")
    ax2.plot(x, nav(series[f"说明：第 1 组 − 第 {N_GROUPS} 组"]).values, color="#7f8c8d", lw=1.2, ls="--", label=f"反向，仅作说明：第 1 组减第 5 组（年化 {rev['年化收益']:+.1%}）")
    ax2.axhline(1, color="black", lw=0.6)
    ax2.set_ylabel("多空净值（起点 1）")
    ax2.legend(loc="upper left", fontsize=9, framealpha=1)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"写出 {OUT_CSV}、{OUT_MD}、{OUT_PNG}（字体 {font}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
