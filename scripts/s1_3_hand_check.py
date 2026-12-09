"""S1-3 手工核对：从原始 CSV 独立重算 MOM20、R_raw、R_exec，和表比对。

"独立"的意思：不调用 momentum 包里的任何计算函数（只用 momentum.paths 找文件位置），
只用 csv 和 Python 内置类型，在交易日历列表里数下标，按决策文件逐条实现规则。
核对单里列出用到的每一行原始数据，供人拿计算器再算一遍。

两部分：
1. 验收项：随机抽 3 只股票 × 3 个因子日（从 MOM20 和 R_raw 都非空的样本里抽）。
2. 特殊情形：每条规则的边界各挑一个样本（顺延卖出、涨停买不进、跌停顺延、退市终点价、
   t+6 停牌直到退市、后复权断点、窗口交易 15/14 天、ST、退市整理期、新股 59/60 天），
   外加一个涨停日、一个跌停日，按不复权 preclose 用 Decimal 手算涨跌停价（S1-19），
   以及一个 t+6 落在退市整理期首日的样本（S1-19 首日不判断涨跌停）。

读：
  data/processed/factor_return.parquet、outputs/s1_3_delist_periods.csv（scripts/s1_3_build_factor.py 生成；
    后者只用来挑"t+6 是整理期首日"的样本，手算本身按 S1-18 从原始 isST 独立识别）
  data/raw/baostock/trade_dates_<起>_<止>.csv、stock_basic_<最新>.csv
  data/raw/baostock/k_d_hfq_<起>_<止>/<code>.csv、k_d_raw_<起>_<止>/<code>.csv
写：
  outputs/s1_3_hand_check.md

用法：uv run python scripts/s1_3_hand_check.py [--seed 0]
"""

import argparse
import csv
import math
import random
import sys
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from momentum import paths

TOL = 1e-9
# 以下常量照抄决策文件，故意不从 momentum.config 导入
BREAK_TOL = 1e-4  # S1-06
MIN_TRADE, WIN = 15, 20  # S1-08
MIN_AGE = 60  # S1-11
MAIN = ("sh.600", "sh.601", "sh.603", "sh.605", "sz.000", "sz.001", "sz.002", "sz.003")  # S1-19
GEM_STAR = ("sz.300", "sz.301", "sz.302", "sh.688")  # S1-19
DELIST_GAP = 25  # S1-18


def load_calendar():
    with open(paths.TRADE_DATES_CSV, encoding="utf-8") as fh:
        return sorted(r["calendar_date"] for r in csv.DictReader(fh) if r["is_trading_day"] == "1")


def load_basic():
    p = sorted(paths.RAW_BAOSTOCK.glob(paths.STOCK_BASIC_GLOB))[-1]
    with open(p, encoding="utf-8") as fh:
        return {r["code"]: r for r in csv.DictReader(fh)}


class Stock:
    """一只股票的原始行，只保留上市期 ipoDate <= d < outDate（S1-03），并按 S1-06 修正断点。"""

    def __init__(self, code, basic):
        self.code = code
        self.ipo = basic[code]["ipoDate"]
        self.out = basic[code]["outDate"] or "9999-99-99"
        with open(paths.daily_csv(code), encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if self.ipo <= r["date"] < self.out]
        rows.sort(key=lambda r: r["date"])
        with open(paths.daily_raw_csv(code), encoding="utf-8") as fh:
            self.raw = {r["date"]: r for r in csv.DictReader(fh) if self.ipo <= r["date"] < self.out}
        if sorted(self.raw) != [r["date"] for r in rows]:
            raise RuntimeError(f"{code} 后复权与不复权的日期对不上")
        # S1-06：断点 b 处 k = preclose(b)/close(b-1)；日期 d 的乘数 = d 之后所有断点 k 之积
        ks = [1.0] * len(rows)
        self.breaks = []
        for j in range(1, len(rows)):
            k = float(rows[j]["preclose"]) / float(rows[j - 1]["close"])
            if abs(k - 1) > BREAK_TOL:
                ks[j] = k
                self.breaks.append((rows[j]["date"], k))
        mult, m = [1.0] * len(rows), 1.0
        for j in range(len(rows) - 1, -1, -1):
            mult[j] = m
            m *= ks[j]
        self.row = {r["date"]: r for r in rows}
        self.mult = {r["date"]: mult[j] for j, r in enumerate(rows)}
        self._first_day = None

    def set_calendar(self, cal, idx):
        self._first_day = self.delist_period_start(cal, idx)
        return self

    def P(self, d):
        return float(self.row[d]["close"]) * self.mult[d]

    def trading(self, d):
        return d in self.row and self.row[d]["tradestatus"] == "1"

    def limit(self, d):  # S1-19，判断日当天的 isST
        if self.code.startswith(GEM_STAR):
            return 20
        if self.code.startswith(MAIN):
            return 5 if self.row[d]["isST"] == "1" else 10
        raise ValueError(f"不认识的代码前缀 {self.code}")

    def limit_prices(self, d):
        """S1-19：不复权 preclose × (1 ± L)，Decimal ROUND_HALF_UP 到 0.01 元。"""
        pre = Decimal(self.raw[d]["preclose"])
        L = Decimal(self.limit(d)) / 100
        q = Decimal("0.01")
        return (pre * (1 + L)).quantize(q, ROUND_HALF_UP), (pre * (1 - L)).quantize(q, ROUND_HALF_UP)

    def first_day(self, d):  # S1-19：退市整理期首日不判断涨跌停
        return self._first_day is not None and d == self._first_day

    def up(self, d):
        return self.trading(d) and not self.first_day(d) and Decimal(self.raw[d]["close"]) == self.limit_prices(d)[0]

    def down(self, d):
        return self.trading(d) and not self.first_day(d) and Decimal(self.raw[d]["close"]) == self.limit_prices(d)[1]

    def delist_period_start(self, cal, idx):
        """S1-18：在 isST 由 1 变 0、且 pos(outDate) − pos(d) ≤ 25 的日子里取最早的。没有则 None。"""
        if self.out > cal[-1]:
            return None
        out_pos = next(j for j, x in enumerate(cal) if x >= self.out)
        ds = sorted(self.row)
        for a, b in zip(ds, ds[1:]):
            if self.row[a]["isST"] == "1" and self.row[b]["isST"] == "0" and 0 <= out_pos - idx[b] <= DELIST_GAP:
                return b
        return None

    def last_trade(self):  # S1-13：outDate 之前最后一个 tradestatus = 1 的日子
        ds = [d for d in self.row if self.row[d]["tradestatus"] == "1"]
        return max(ds) if ds else None


def hand(stock, t, cal, idx):
    """按决策逐条手算。返回 (结果 dict, 用到的日期 dict, 说明列表)。"""
    i = idx[t]
    used, notes = {}, []
    res = {"mom20": math.nan, "ret_raw": math.nan, "ret_exec": math.nan, "exec_lag": math.nan}

    # ---- MOM20 ----
    age = i - idx[stock.ipo] if stock.ipo >= cal[0] else 10**6
    n_tr = sum(stock.trading(cal[j]) for j in range(i - WIN + 1, i + 1)) if i >= WIN - 1 else None
    used.update({"t−20": cal[i - 20], "t−19": cal[i - 19], "t": t})
    if stock.row[t]["isST"] == "1":
        notes.append("t 日 isST=1 → MOM20 剔除（S1-12）")
    elif age < MIN_AGE:
        notes.append(f"t 日 age = pos(t) − pos(ipoDate) = {age} < 60 → 剔除（S1-11）")
    elif (dps := stock.delist_period_start(cal, idx)) and t >= dps:
        notes.append(f"t 在退市整理期 [{dps}, {stock.out}) 内 → 剔除（S1-18）")
    elif not stock.trading(t):
        notes.append("t 日停牌 → MOM20 为 NaN（S1-07）")
    elif n_tr is None or n_tr < MIN_TRADE:
        notes.append(f"[t−19, t] 内交易 {n_tr} 天 < 15 → NaN（S1-08）")
    elif cal[i - 20] not in stock.row:
        notes.append("t−20 日没有行情 → NaN（S0-01）")
    else:
        res["mom20"] = stock.P(t) / stock.P(cal[i - 20]) - 1
        a = age if age < 10**6 else "早于数据"
        notes.append(f"age = {a}，[t−19, t] 内交易 {n_tr} 天 → MOM20 = P(t)/P(t−20) − 1")

    # ---- R_raw（S1-17 原始版、S1-13）----
    if i + 6 >= len(cal):
        notes.append("日历里没有 t+6 → 收益 NaN")
        return res, used, notes
    s, e = cal[i + 1], cal[i + 6]
    used.update({"t+1": s, "t+6": e})
    if not stock.trading(s):
        notes.append("t+1 停牌或已退市 → 两版收益都是 NaN")
        return res, used, notes
    lt = stock.last_trade() if stock.out <= cal[-1] else None
    if e in stock.row:
        if stock.trading(e):
            res["ret_raw"] = stock.P(e) / stock.P(s) - 1
            notes.append("R_raw = P(t+6)/P(t+1) − 1")
        elif lt and lt < e:
            used["退市前最后成交日"] = lt
            res["ret_raw"] = stock.P(lt) / stock.P(s) - 1
            notes.append(f"t+6 停牌且之后到退市（{stock.out}）再没成交 → R_raw 用 {lt} 的收盘价（S1-17）")
        else:
            notes.append("t+6 停牌（仍在上市期），之后还会成交或没退市 → R_raw 为 NaN（S1-17）")
    elif e >= stock.out and lt:
        used["退市前最后成交日"] = lt
        res["ret_raw"] = stock.P(lt) / stock.P(s) - 1
        notes.append(f"t+6 已退市（outDate {stock.out}）→ R_raw 用退市前最后成交日 {lt} 的收盘价（S1-13）")

    # ---- R_exec（S1-17 可实现版、S1-19、S1-13）----
    if stock.up(s):
        u, _ = stock.limit_prices(s)
        notes.append(
            f"t+1 涨停：不复权 preclose {stock.raw[s]['preclose']} × (1 + {stock.limit(s)}%) = {u}，"
            f"不复权 close {stock.raw[s]['close']} → R_exec 为 NaN（S1-19）"
        )
        return res, used, notes
    for j in range(i + 6, len(cal)):
        d = cal[j]
        if d >= stock.out:
            break
        if stock.trading(d) and stock.down(d):
            _, dn = stock.limit_prices(d)
            notes.append(f"{d} 跌停：不复权 preclose {stock.raw[d]['preclose']} × (1 − {stock.limit(d)}%) = {dn}，不复权 close {stock.raw[d]['close']}（S1-19）")
        if stock.trading(d) and not stock.down(d):
            res["ret_exec"] = stock.P(d) / stock.P(s) - 1
            res["exec_lag"] = j - i
            if j > i + 6:
                used["卖出日 E′"] = d
                notes.append(f"t+6 起停牌或跌停，卖出顺延到 t+{j - i}（{d}）")
            else:
                notes.append("R_exec：t+6 可卖，E′ = t+6")
            return res, used, notes
    if lt:
        used["退市前最后成交日"] = lt
        res["ret_exec"] = stock.P(lt) / stock.P(s) - 1
        notes.append(f"到退市都没有可卖的日子 → R_exec 用退市前最后成交日 {lt} 的收盘价（S1-13）")
    else:
        notes.append("到数据截止日都卖不出、也没退市 → R_exec 为 NaN")
    return res, used, notes


def same(a, b):
    if isinstance(a, float) and math.isnan(a):
        return pd.isna(b)
    return not pd.isna(b) and abs(a - b) <= TOL


def section(stock, t, cal, idx, table, title):
    res, used, notes = hand(stock, t, cal, idx)
    row = table.loc[(pd.Timestamp(t), stock.code)]
    lines = [
        f"## {title}：{stock.code}，t = {t}",
        "",
        "| 位置 | 下标 | 日期 | 后复权收盘价（原始） | 断点修正乘数 | tradestatus | isST | 不复权 preclose | 不复权 close | 涨停价 | 跌停价 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, d in used.items():
        r = stock.row.get(d)
        if r is None:
            lines.append(f"| {k} | {idx[d]} | {d} | （无行情行或已退市） | | | | | | | |")
        else:
            rw = stock.raw[d]
            u, dn = stock.limit_prices(d)
            lines.append(
                f"| {k} | {idx[d]} | {d} | {r['close']} | {stock.mult[d]:.6f} | {r['tradestatus']} | {r['isST']} | "
                f"{rw['preclose']} | {rw['close']} | {u} | {dn} |"
            )
    if stock.breaks:
        lines += ["", f"本股后复权断点（S1-06）：{[(d, round(k, 6)) for d, k in stock.breaks]}"]
    lines.append("")
    lines += [f"- {n}" for n in notes]
    n_bad = 0
    for col in ["mom20", "ret_raw", "ret_exec", "exec_lag"]:
        ok = same(res[col], row[col])
        n_bad += not ok
        lines.append(f"- {col}：手算 {res[col]:.10f}；表中 {row[col]:.10f}；{'一致' if ok else '不一致'}")
    lines.append("")
    return lines, n_bad


def pick_special(table, rng, first_days=None):
    """每种情形挑一个样本，挑不到就跳过。"""
    t = table.reset_index()
    picks = []

    def take(mask, title):
        c = t[mask]
        if len(c):
            r = c.iloc[rng.randrange(len(c))]
            picks.append((r["code"], f"{r['date']:%Y-%m-%d}", title))

    take(t["mom20"].notna() & (t["exec_lag"] > 6) & t["sell_susp_t6"], "t+6 停牌、卖出顺延")
    take(t["mom20"].notna() & (t["exec_lag"] > 6) & t["sell_down_t6"], "t+6 跌停、卖出顺延")
    take(t["mom20"].notna() & t["buy_limit_up"] & ~t["buy_susp"], "t+1 涨停、买不进")
    take(t["raw_delist"] & ~t["sell_susp_t6"], "t+6 已退市、用退市前最后成交价")
    take(t["raw_delist"] & t["sell_susp_t6"] & t["mom20"].notna(), "t+6 停牌直到退市（S1-17）")
    take(t["exec_delist"] & ~t["raw_delist"], "到退市一直卖不出")
    is302 = t["code"] == "sz.302132"
    take(is302 & (t["date"] >= "2025-02-18") & (t["date"] <= "2025-03-17") & t["mom20"].notna(), "MOM20 窗口跨过后复权断点")
    take(is302 & (t["date"] >= "2025-02-10") & (t["date"] <= "2025-02-14"), "收益区间跨过后复权断点")
    clean = t["trading"] & ~t["excluded_st"] & ~t["excluded_new"]
    take(clean & (t["n_trade_20"] == 15), "[t−19, t] 交易 15 天（保留）")
    take(clean & (t["n_trade_20"] == 14), "[t−19, t] 交易 14 天（剔除）")
    take(t["excluded_st"], "ST 当天剔除")
    take(t["excluded_delist_period"] & ~t["excluded_st"], "退市整理期剔除（S1-18）")
    if first_days is not None:
        cal_list = pd.DatetimeIndex(sorted(t["date"].unique()))  # 因子日，样本期内与交易日历一致
        pos = {d: i for i, d in enumerate(cal_list)}
        key = set()
        for c, d0 in first_days:
            # 找 t 使得 t+6 = d0（因子日内）
            if d0 in pos and pos[d0] - 6 >= 0:
                key.add((cal_list[pos[d0] - 6], c))
        m = pd.Series([(d, c) in key for d, c in zip(t["date"], t["code"])], index=t.index)
        # 只挑 t+1 买得进的，这样 R_exec 才真的走到"t+6 能不能卖"这一步
        take(m & ~t["buy_susp"] & ~t["buy_limit_up"], "t+6 是退市整理期首日（S1-19 首日不判断涨跌停）")
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    table = pd.read_parquet(paths.PROCESSED / "factor_return.parquet").set_index(["date", "code"])
    cal = load_calendar()
    idx = {d: i for i, d in enumerate(cal)}
    basic = load_basic()
    rng = random.Random(args.seed)

    ok = table[table["mom20"].notna() & table["ret_raw"].notna()]
    codes = rng.sample(sorted(ok.index.get_level_values("code").unique()), 3)
    body, n_bad, n_items = [], 0, 0
    for code in codes:
        st = Stock(code, basic).set_calendar(cal, idx)
        dates = sorted(f"{d:%Y-%m-%d}" for d in ok.xs(code, level="code").index)
        for t in sorted(rng.sample(dates, 3)):
            lines, bad = section(st, t, cal, idx, table, "随机抽样")
            body += lines
            n_bad += bad
            n_items += 4

    special = []
    per = pd.read_csv(paths.OUTPUTS / "s1_3_delist_periods.csv", parse_dates=["start"])
    first_days = list(zip(per["code"], per["start"]))
    for code, t, title in pick_special(table, rng, first_days):
        lines, bad = section(Stock(code, basic).set_calendar(cal, idx), t, cal, idx, table, "特殊情形·" + title)
        special += lines
        n_bad += bad
        n_items += 4
    # 新股边界：找一只上市后第 59、60 个交易日都在因子日内的股票
    all_codes = table.index.get_level_values("code").unique()
    new_codes = sorted(c for c in all_codes if basic[c]["ipoDate"] >= "2024-01-02")
    for code in rng.sample(new_codes, len(new_codes)):
        j = idx.get(basic[code]["ipoDate"])
        if j is None or j + 60 >= len(cal):
            continue
        if all((pd.Timestamp(cal[j + a]), code) in table.index for a in (59, 60)):
            st = Stock(code, basic).set_calendar(cal, idx)
            for a in (59, 60):
                lines, bad = section(st, cal[j + a], cal, idx, table, f"特殊情形·新股 age = {a}")
                special += lines
                n_bad += bad
                n_items += 4
            break

    # 涨停日、跌停日各一个：直接在原始文件里挑，按不复权 preclose 用 Decimal 手算涨跌停价（S1-19）
    lim_lines = []
    lp = table.reset_index()
    for col, title in [("buy_limit_up", "涨停"), ("sell_down_t6", "跌停")]:
        c = lp[lp[col] & lp["mom20"].notna()]
        r = c.iloc[rng.randrange(len(c))]
        code = r["code"]
        i = idx[f"{r['date']:%Y-%m-%d}"]
        d = cal[i + 1] if col == "buy_limit_up" else cal[i + 6]
        st = Stock(code, basic).set_calendar(cal, idx)
        rw = st.raw[d]
        u, dn = st.limit_prices(d)
        L = st.limit(d)
        is_up, is_dn = st.up(d), st.down(d)
        want = is_up if title == "涨停" else is_dn
        n_bad += not want
        n_items += 1
        lim_lines += [
            f"## {title}日：{code}，{d}（因子日 t = {r['date']:%Y-%m-%d} 的 {'t+1' if title == '涨停' else 't+6'}）",
            "",
            f"- 板块与阈值：{'创业板/科创板' if code.startswith(GEM_STAR) else '主板'}，isST = {rw['isST']} → L = {L}%",
            f"- 不复权 preclose = {rw['preclose']}，不复权 close = {rw['close']}，high = {rw['high']}，low = {rw['low']}，tradestatus = {rw['tradestatus']}",
            f"- 涨停价 = {rw['preclose']} × {1 + L / 100:g} = {Decimal(rw['preclose']) * (100 + L) / 100} → ROUND_HALF_UP → {u}",
            f"- 跌停价 = {rw['preclose']} × {1 - L / 100:g} = {Decimal(rw['preclose']) * (100 - L) / 100} → ROUND_HALF_UP → {dn}",
            f"- 手算：涨停 {is_up}，跌停 {is_dn}；表中该样本 {col} = {bool(r[col])}；{'一致' if want == bool(r[col]) else '不一致'}",
            "",
        ]

    head = [
        "# S1-3 手工核对",
        "",
        f"由 scripts/s1_3_hand_check.py --seed {args.seed} 生成，不要手改。",
        "",
        "按决策文件逐条手算，不调用 momentum 包的计算函数：",
        "- MOM20 = P(t)/P(t−20) − 1（S0-01）；ST、新股（age < 60）、退市整理期、t 日停牌、[t−19, t] 交易 < 15 天时为 NaN（S1-07、S1-08、S1-11、S1-12、S1-18）。",
        "- R_raw = P(E)/P(t+1) − 1：t+1 停牌为 NaN；E = t+6；t+6 停牌且之后到退市再没成交，或 t+6 已退市时，E = 退市前最后成交日；其余 t+6 停牌为 NaN（S1-13、S1-17）。",
        "- R_exec = P(E′)/P(t+1) − 1：t+1 停牌或涨停为 NaN；E′ = t+6 起第一个非停牌且非跌停的日子；到退市都没有则用退市前最后成交价（S1-13、S1-17、S1-19）。",
        "- 涨跌停：不复权 close = 不复权 preclose × (1 ± L) 按 Decimal ROUND_HALF_UP 到 0.01 元；退市整理期首日不判断（S1-19）。",
        "- MOM20 另外剔除退市整理期：在 isST 1→0 且 pos(outDate) − pos(1→0) ≤ 25 的 1→0 里取最早一次，从那天到 outDate 前一天（S1-18）。",
        "- P = 原始后复权收盘价 × 断点修正乘数（S1-06）；t±k 在全市场交易日历里数下标。",
        "",
        f"结果：共核对 {n_items} 个数（每个样本 mom20、ret_raw、ret_exec、exec_lag 四个，涨跌停日各 1 个判断），不一致 {n_bad} 个（容差 {TOL}，NaN 与 NaN 算一致）。",
        "",
        "# 一、验收项：随机抽 3 只股票 × 3 个因子日",
        "",
    ]
    lines = head + body + ["# 二、特殊情形", ""] + special + ["# 三、涨跌停价手算（S1-19）", ""] + lim_lines
    out = paths.OUTPUTS / "s1_3_hand_check.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(head[:11]))
    print(f"写出 {out}")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
