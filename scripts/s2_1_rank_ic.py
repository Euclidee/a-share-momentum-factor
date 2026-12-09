"""S2-1 RankIC 序列与统计量。

口径：S2-01（RankIC 为主、普通 IC 参考）、S2-02（每日序列画均值和曲线；每 5 天取一个点算 t 检验和 IR）、
S2-03（当天可用股票 < 100 跳过）。因子 MOM20、收益 R_raw（原始版，S1-17）。

读：
  data/processed/factor_return.parquet（scripts/s1_3_build_factor.py 生成）
写：
  outputs/s2_1_ic_daily.csv     每个因子日：n、rank_ic、ic、skipped、累计值
  outputs/s2_1_ic_summary.md    统计量表、跳过的天数、累计曲线变平或反向的区间
  outputs/s2_1_rank_ic.png      RankIC 每日柱状图 + 累计曲线（普通 IC 累计曲线作参考）

用法：uv run python scripts/s2_1_rank_ic.py
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from momentum import paths  # noqa: E402
from momentum.config import IC_MIN_N, IC_SUBSAMPLE_STEP  # noqa: E402
from momentum.evaluation import daily_ic, ic_summary, subsample  # noqa: E402

IN_FILE = paths.PROCESSED / "factor_return.parquet"
OUT_CSV = paths.OUTPUTS / "s2_1_ic_daily.csv"
OUT_MD = paths.OUTPUTS / "s2_1_ic_summary.md"
OUT_PNG = paths.OUTPUTS / "s2_1_rank_ic.png"


def set_cjk_font():
    for name in ["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def fmt(r: dict) -> list:
    return [r["n"], f"{r['mean']:.4f}", f"{r['std']:.4f}", f"{r['ir']:.3f}", f"{r['t']:.2f}", f"{r['p']:.3g}", f"{r['pos_ratio']:.1%}"]


def monthly_table(ic: pd.DataFrame) -> pd.DataFrame:
    """按月汇总：RankIC 月均值、月内累计、IC>0 占比。用来找累计曲线变平或反向的区间。"""
    g = ic.dropna(subset=["rank_ic"]).groupby(ic["date"].dt.to_period("M"))["rank_ic"]
    return pd.DataFrame({"天数": g.size(), "月均 RankIC": g.mean(), "月内累计": g.sum(), "IC>0 占比": g.apply(lambda s: (s > 0).mean())})


def main():
    sample = pd.read_parquet(IN_FILE)
    ic = daily_ic(sample)  # 决策 S2-01、S2-03
    ic["cum_rank_ic"] = ic["rank_ic"].fillna(0).cumsum()
    ic["cum_ic"] = ic["ic"].fillna(0).cumsum()
    ic.to_csv(OUT_CSV, index=False)

    # 决策 S2-02：每日序列；每 5 天取一个点（起点 d_0 为主，d_1~d_4 作参考）
    rows = []
    for col, label in [("rank_ic", "RankIC"), ("ic", "普通 IC（参考）")]:
        rows.append([label, "每日（相邻收益区间重叠，t 和 IR 仅作参考）"] + fmt(ic_summary(ic[col])))
        rows.append([label, f"每 {IC_SUBSAMPLE_STEP} 天取一点，起点 d_0（主结果）"] + fmt(ic_summary(subsample(ic, IC_SUBSAMPLE_STEP, 0)[col])))
    cols = ["指标", "采样", "天数", "均值", "标准差", "IR", "t", "p（双侧）", "IC>0 占比"]
    tab = pd.DataFrame(rows, columns=cols)

    sens = []
    for k in range(IC_SUBSAMPLE_STEP):
        r = ic_summary(subsample(ic, IC_SUBSAMPLE_STEP, k)["rank_ic"])
        sens.append([f"d_{k}"] + fmt(r))
    sens = pd.DataFrame(sens, columns=["起点", "天数", "均值", "标准差", "IR", "t", "p（双侧）", "IC>0 占比"])

    mon = monthly_table(ic)
    mon_fmt = mon.copy()
    mon_fmt["月均 RankIC"] = mon_fmt["月均 RankIC"].map("{:+.4f}".format)
    mon_fmt["月内累计"] = mon_fmt["月内累计"].map("{:+.3f}".format)
    mon_fmt["IC>0 占比"] = mon_fmt["IC>0 占比"].map("{:.0%}".format)

    # 累计曲线的阶段：相邻月份同号的合并成一段，列出每段起止和累计变化
    sign = np.sign(mon["月内累计"])
    seg_id = (sign != sign.shift()).cumsum()
    segs = (
        mon.assign(seg=seg_id.values)
        .reset_index()
        .groupby("seg")
        .agg(起=("date", "first"), 止=("date", "last"), 月数=("天数", "size"), 累计变化=("月内累计", "sum"))
    )
    segs["方向"] = np.where(segs["累计变化"] > 0, "上升", "下降")
    segs["累计变化"] = segs["累计变化"].map("{:+.3f}".format)

    skipped = ic[ic["skipped"]]
    lines = [
        "# S2-1 RankIC 统计",
        "",
        "由 scripts/s2_1_rank_ic.py 生成，不要手改。",
        "",
        "因子 MOM20、收益 R_raw（原始版，S1-17）。RankIC = 当天横截面 Spearman 秩相关（并列取平均名次）；普通 IC = Pearson 相关，作参考（S2-01）。",
        f"因子日 {len(ic)} 个；当天可用股票 < {IC_MIN_N} 而跳过的 {len(skipped)} 天{('：' + ', '.join(f'{d:%Y-%m-%d}' for d in skipped['date'])) if len(skipped) else ''}（S2-03）。",
        f"每天可用股票数：最少 {ic.loc[~ic['skipped'], 'n'].min()}，中位数 {int(ic.loc[~ic['skipped'], 'n'].median())}，最多 {ic['n'].max()}。",
        "",
        "## 统计量（S2-02）",
        "",
        "IR = 均值 / 标准差，不年化。t = 均值 / (标准差 / √天数)，检验 IC 均值是否为 0。",
        "",
        tab.to_string(index=False),
        "",
        f"每 {IC_SUBSAMPLE_STEP} 天取一点时换起点的敏感性（RankIC）：",
        "",
        sens.to_string(index=False),
        "",
        "## 按月（找累计曲线变平或反向的区间）",
        "",
        mon_fmt.to_string(),
        "",
        "相邻月份月内累计同号的合并成一段：",
        "",
        segs.to_string(index=False),
        "",
        "图：outputs/s2_1_rank_ic.png。每日明细：outputs/s2_1_ic_daily.csv。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    font = set_cjk_font()
    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    ax1.bar(ic["date"], ic["rank_ic"], width=1.0, color="#9db4d0", label="每日 RankIC（左轴）")
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set_ylabel("每日 RankIC")
    ax2 = ax1.twinx()
    ax2.plot(ic["date"], ic["cum_rank_ic"], color="#c0392b", lw=1.8, label="RankIC 累计（右轴）")
    ax2.plot(ic["date"], ic["cum_ic"], color="#7f8c8d", lw=1.2, ls="--", label="普通 IC 累计（右轴，参考）")
    ax2.axhline(0, color="#c0392b", lw=0.6, ls=":")  # 右轴的 0，和左轴的 0 不在同一高度
    ax2.set_ylabel("累计")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9, framealpha=1)
    m = ic_summary(ic["rank_ic"])
    sub = ic_summary(subsample(ic, IC_SUBSAMPLE_STEP, 0)["rank_ic"])
    ax1.set_title(
        f"MOM20 对未来 5 日收益（t+1→t+6）的 RankIC，2024-01~2025-12\n"
        f"每日均值 {m['mean']:.4f}，标准差 {m['std']:.4f}；每 5 日取一点 IR {sub['ir']:.3f}，t = {sub['t']:.2f}"
    )
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"写出 {OUT_CSV}、{OUT_MD}、{OUT_PNG}（字体 {font}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
