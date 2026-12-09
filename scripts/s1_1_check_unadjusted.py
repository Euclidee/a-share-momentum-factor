"""S1-14 检查补拉的不复权日线，并合成长表。只统计、只报告，不改 data/raw。

检查项：
  (0) 不复权与后复权的行是否一一对应：(code, date, tradestatus, isST) 完全一致；不复权价格是否都是"分"的整数倍。
  (a) 后复权 close / 不复权 close 这个比值，只在除权日变化，其余日子不变。列出比值在非除权日也跳变的股票。
  (b) 抽 3 只有分红的股票，核对除权日不复权 preclose < 前一日不复权 close。

口径（决策 S1-14 里写明，只影响本报告）：
  除权日：不复权 preclose(d) ≠ 不复权 close(d−1)，d−1 是这只股票上一个有行情的日子。
  比值跳变：|ratio(d) / ratio(d−1) − 1| > 1e-6。
只看上市期内的行（S1-03）。(a) 用原始后复权数据（S1-06 修正之前），另外报告修正之后还剩哪些。

读：
  data/raw/baostock/k_d_raw_<起>_<止>/*.csv、data/processed/daily_hfq_long.parquet
  data/raw/baostock/stock_basic_<最新>.csv、trade_dates_<起>_<止>.csv
写：
  data/processed/daily_raw_long.parquet   不复权日线长表（只转类型）
  outputs/s1_1_unadjusted_check.md

用法：uv run python scripts/s1_1_check_unadjusted.py [--seed 0]
"""

import argparse
import random
import sys

import numpy as np
import pandas as pd

from momentum import paths
from momentum.cleaning import fix_hfq_breaks, listed_rows
from momentum.rawcheck import to_typed
from momentum.rawdata import load_calendar, load_stock_basic
from momentum.universe import a_share_stocks, stock_pool

OUT = paths.OUTPUTS / "s1_1_unadjusted_check.md"
JUMP_TOL = 1e-6


def load_raw_long(codes):
    frames, missing = [], []
    for c in codes:
        p = paths.daily_raw_csv(c)
        if not p.exists():
            missing.append(c)
            continue
        frames.append(pd.read_csv(p, dtype=str, keep_default_na=False))
    return to_typed(pd.concat(frames, ignore_index=True)), missing


def ratio_table(hfq, raw):
    k = ["code", "date"]
    m = hfq[k + ["close"]].merge(raw[k + ["close", "preclose"]], on=k, suffixes=("_hfq", "_raw"), validate="1:1")
    m = m.sort_values(k).reset_index(drop=True)
    g = m.groupby("code", sort=False)
    m["prev_raw_close"] = g["close_raw"].shift(1)
    m["ratio"] = m["close_hfq"] / m["close_raw"]
    m["ratio_chg"] = m["ratio"] / g["ratio"].shift(1) - 1
    m["ex_day"] = m["prev_raw_close"].notna() & (m["preclose"] != m["prev_raw_close"])
    m["jump"] = m["ratio_chg"].abs() > JUMP_TOL
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cal = load_calendar()
    stocks = stock_pool(a_share_stocks(load_stock_basic()), cal)
    raw, missing = load_raw_long(stocks["code"])
    raw.to_parquet(paths.PROCESSED / "daily_raw_long.parquet", index=False)
    hfq = pd.read_parquet(paths.PROCESSED / "daily_hfq_long.parquet")
    hfq = hfq[hfq["code"].isin(stocks["code"])]

    # (0) 行对齐、价格精度（全部原始行，不限上市期）
    k = ["code", "date", "tradestatus", "isST"]
    a = hfq[k].sort_values(k[:2]).reset_index(drop=True)
    b = raw[k].sort_values(k[:2]).reset_index(drop=True)
    rows_same = len(a) == len(b) and a.equals(b)
    px = raw[["open", "high", "low", "close", "preclose"]].to_numpy(float) * 100
    off_cent = np.isfinite(px) & (np.abs(px - np.rint(px)) > 1e-6)
    n_off_cent = int(off_cent.any(axis=1).sum())
    off_rows = raw.loc[off_cent.any(axis=1), ["code", "date", "close", "preclose"]].head(5)

    hfq_l, raw_l = listed_rows(hfq, stocks), listed_rows(raw, stocks)
    m = ratio_table(hfq_l, raw_l)
    hfq_fixed, _ = fix_hfq_breaks(hfq_l)
    m_fixed = ratio_table(hfq_fixed, raw_l)

    # (a) 比值在非除权日跳变
    bad = m[m["jump"] & ~m["ex_day"]]
    bad_fixed = m_fixed[m_fixed["jump"] & ~m_fixed["ex_day"]]
    ex_no_jump = m[m["ex_day"] & ~m["jump"]]
    nonex = m[~m["ex_day"] & m["ratio_chg"].notna()]["ratio_chg"].abs()
    by_code = (
        bad.groupby("code")
        .agg(n=("date", "size"), first=("date", "min"), max_abs_chg=("ratio_chg", lambda s: s.abs().max()))
        .sort_values("max_abs_chg", ascending=False)
    )

    # (b) 抽 3 只有分红（除权日 preclose < 前一日 close）的股票
    ex = m[m["ex_day"]]
    div = ex[ex["preclose"] < ex["prev_raw_close"]]
    up_ex = ex[ex["preclose"] > ex["prev_raw_close"]]
    rng = random.Random(args.seed)
    picks = rng.sample(sorted(div["code"].unique()), 3)
    pick_rows = div[div["code"].isin(picks)].sort_values(["code", "date"])

    lines = [
        "# S1-14 不复权日线检查",
        "",
        "由 scripts/s1_1_check_unadjusted.py 生成，不要手改。",
        "",
        f"- 不复权文件：{len(stocks) - len(missing)} 只，缺 {len(missing)} 只 {missing[:10]}；总行数 {len(raw)}（后复权 {len(hfq)}）",
        f"- (0) 与后复权的 (code, date, tradestatus, isST) 完全一致：{'是' if rows_same else '否'}",
        f"- (0) 不复权价格不是 0.01 元整数倍的行：{n_off_cent}" + (f"，例如\n\n{off_rows.to_string(index=False)}\n" if n_off_cent else ""),
        "",
        "## (a) 后复权 close / 不复权 close 的比值",
        "",
        f"只看上市期内的行，共 {len(m)} 行。除权日（不复权 preclose ≠ 前一日不复权 close）{int(m['ex_day'].sum())} 个，涉及 {m.loc[m['ex_day'], 'code'].nunique()} 只。",
        "",
        f"- 非除权日里比值跳变（|变化| > {JUMP_TOL}）：{len(bad)} 行，涉及 {bad['code'].nunique()} 只",
        f"- 用 S1-06 修正后的后复权价再算：{len(bad_fixed)} 行，涉及 {bad_fixed['code'].nunique()} 只 {sorted(bad_fixed['code'].unique())[:10]}",
        f"- 非除权日比值变化的分布：中位数 {nonex.median():.1e}，99.9% 分位 {nonex.quantile(0.999):.1e}，最大 {nonex.max():.1e}",
        f"- 反过来：除权日但比值没变的 {len(ex_no_jump)} 行，涉及 {ex_no_jump['code'].nunique()} 只（后复权没有反映这次除权）",
        "",
        "非除权日比值跳变的股票（按最大跳变排序，前 20）：",
        "",
        by_code.head(20).to_string() if len(by_code) else "无",
        "",
        "跳变行明细（前 20）：",
        "",
        bad[["code", "date", "close_hfq", "close_raw", "preclose", "prev_raw_close", "ratio", "ratio_chg"]].head(20).to_string(index=False)
        if len(bad)
        else "无",
        "",
        "除权日但比值没变的行（前 10）：",
        "",
        ex_no_jump[["code", "date", "close_raw", "preclose", "prev_raw_close", "ratio", "ratio_chg"]].head(10).to_string(index=False)
        if len(ex_no_jump)
        else "无",
        "",
        "## (b) 有分红的股票：除权日不复权 preclose < 前一日不复权 close",
        "",
        f"除权日里 preclose < 前一日 close 的 {len(div)} 个，preclose > 前一日 close 的 {len(up_ex)} 个。",
        f"随机抽 3 只（--seed {args.seed}）：{picks}",
        "",
        pick_rows[["code", "date", "prev_raw_close", "preclose", "close_raw", "ratio", "ratio_chg"]].to_string(index=False),
        "",
        f"- 这 3 只的除权日 preclose 全部 < 前一日 close：{'是' if (pick_rows['preclose'] < pick_rows['prev_raw_close']).all() else '否'}",
        "",
        "preclose > 前一日 close 的除权日（前 10）：",
        "",
        up_ex[["code", "date", "prev_raw_close", "preclose", "close_raw"]].head(10).to_string(index=False) if len(up_ex) else "无",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
