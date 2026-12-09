"""S1-1 检查拉下来的原始数据。只统计、只报告，不改 data/raw。

读：
  data/raw/baostock/stock_basic_<最新>.csv
  data/raw/baostock/trade_dates_<起>_<止>.csv
  data/raw/baostock/k_d_hfq_<起>_<止>/*.csv
写：
  outputs/s1_1_raw_check/summary.md            汇总数字
  outputs/s1_1_raw_check/coverage_issues.csv   上市日缺行、日历外日期、重复行的股票
  outputs/s1_1_raw_check/hfq_issues.csv        后复权价不连续的行
  outputs/s1_1_raw_check/duplicate_pairs.csv   按价格序列找到的疑似同一公司的两个代码
  data/processed/daily_hfq_long.parquet        所有日线合成一张长表（类型已转换，内容不变）

用法：uv run python scripts/s1_1_check_raw.py
"""

import sys

import pandas as pd

from momentum import paths
from momentum.config import SAMPLE_END, SAMPLE_START
from momentum.rawcheck import coverage, duplicate_pairs, hfq_consistency, to_typed
from momentum.rawdata import latest_stock_basic_path, load_calendar, load_daily, load_stock_basic
from momentum.universe import a_share_stocks, stock_pool

OUT = paths.OUTPUTS / "s1_1_raw_check"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)

    cal = load_calendar()
    basic_path = latest_stock_basic_path()
    basic = load_stock_basic(basic_path)
    stocks_all = a_share_stocks(basic)
    pool = stock_pool(stocks_all, cal)
    have = [c for c in pool["code"] if paths.daily_csv(c).exists()]
    missing_files = sorted(set(pool["code"]) - set(have))

    frames = [load_daily(c) for c in have]
    long = to_typed(pd.concat(frames, ignore_index=True))
    long.to_parquet(paths.PROCESSED / "daily_hfq_long.parquet", index=False)

    stocks = pool[pool["code"].isin(have)].reset_index(drop=True)
    cov = coverage(long, stocks, cal)
    cov_issue = cov[(cov["n_missing_on_listed"] != 0) | (cov["n_off_calendar"] != 0) | (cov["n_dup"] != 0)]
    cov_issue.to_csv(OUT / "coverage_issues.csv")

    hfq = hfq_consistency(long)
    hfq.to_csv(OUT / "hfq_issues.csv", index=False)

    pairs = duplicate_pairs(long)
    name = basic.set_index("code")["code_name"]
    out_d = basic.set_index("code")["outDate"]
    for s in ("a", "b"):
        pairs[f"name_{s}"] = pairs[f"code_{s}"].map(name)
        pairs[f"outDate_{s}"] = pairs[f"code_{s}"].map(out_d)
    pairs.to_csv(OUT / "duplicate_pairs.csv", index=False)

    # 被 S1-04、S1-05 剔除的代码，以及粗筛但不在池里的代码，单独列出便于核对
    coarse = basic[basic["type"] == "1"]
    dropped = sorted(set(coarse["code"]) - set(stocks_all["code"]))
    sample = cal[(cal >= SAMPLE_START) & (cal <= SAMPLE_END)]
    delisted_in_sample = pool[pool["outDate"].notna() & (pool["outDate"] <= SAMPLE_END)]
    ipo_in_sample = pool[pool["ipoDate"] >= SAMPLE_START]

    in_listed = long.merge(
        pd.DataFrame({"code": stocks["code"], "ipo": stocks["ipoDate"], "out": stocks["outDate"]}), on="code"
    )
    in_listed = in_listed[(in_listed["date"] >= in_listed["ipo"]) & (in_listed["out"].isna() | (in_listed["date"] < in_listed["out"]))]
    in_listed_sample = in_listed[in_listed["date"].isin(sample)]
    n_susp = (in_listed_sample["tradestatus"] == "0").sum()
    n_close_nan = in_listed_sample["close"].isna().sum()

    lines = [
        "# S1-1 原始数据检查",
        "",
        "由 scripts/s1_1_check_raw.py 生成，不要手改。",
        "",
        f"- 股票列表快照：{basic_path.name}，共 {len(basic)} 条，其中 type=1（股票）{len(coarse)} 条",
        f"- 剔除的 type=1 代码（B 股 / CDR / 改代码旧代码，决策 S0-02、S1-04、S1-05）：{dropped}",
        f"- 股票池（决策 S0-02、S1-03）：{len(pool)} 只；其中样本期内退市 {len(delisted_in_sample)} 只，样本期内上市 {len(ipo_in_sample)} 只",
        f"- 交易日历：{cal[0]:%Y-%m-%d}~{cal[-1]:%Y-%m-%d} 共 {len(cal)} 个交易日；因子日 {len(sample)} 个",
        f"- 日线文件：已有 {len(have)} 只，缺 {len(missing_files)} 只 {missing_files[:20]}",
        f"- 日线总行数：{len(long)}",
        f"- 上市日（S1-03）里缺行的股票：{(cov['n_missing_on_listed'] != 0).sum()} 只；缺行总数 {cov['n_missing_on_listed'].sum()}",
        f"- 日历外日期的行：{cov['n_off_calendar'].sum()}；重复 (code, date) 行：{cov['n_dup'].sum()}",
        f"- 非上市日（退市日当天及之后、上市前）的行：{cov['n_rows_not_listed'].sum()}，涉及 {(cov['n_rows_not_listed'] != 0).sum()} 只",
        f"- 因子日 × 上市股票的 (日期, 股票) 共 {len(in_listed_sample)} 个；其中停牌（tradestatus=0）{n_susp} 个，收盘价为空 {n_close_nan} 个",
        f"- 后复权一致性不满足的行（preclose≠前一行 close，或 close/preclose−1≠pctChg/100，相对误差 > 1e-6）：{len(hfq)} 行，涉及 {hfq['code'].nunique() if len(hfq) else 0} 只；"
        f"其中相对误差 > 1e-4 的 {int((hfq['err'] > 1e-4).sum()) if len(hfq) else 0} 行：{sorted(hfq.loc[hfq['err'] > 1e-4, 'code'].unique()) if len(hfq) else []}",
        f"- 按价格序列找到的疑似同一公司的代码对（同日 close、volume、amount 全同）：{len(pairs)} 对",
        "",
        "## 疑似同一公司的代码对（前 30）",
        "",
        pairs.head(30).to_string(index=False) if len(pairs) else "无",
        "",
        "## 后复权不一致的行（前 30）",
        "",
        hfq.head(30).to_string(index=False) if len(hfq) else "无",
        "",
        "## 上市日缺行等覆盖问题（前 30）",
        "",
        cov_issue.head(30).to_string() if len(cov_issue) else "无",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
