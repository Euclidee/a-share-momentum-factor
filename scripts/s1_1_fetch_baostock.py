"""S1-1 从 Baostock 拉原始数据。

读：Baostock 接口（联网）。
写（data/raw 只增不改，已存在的文件不覆盖）：
  data/raw/baostock/stock_basic_<拉取日>.csv      股票列表快照（含已退市），原样保存
  data/raw/baostock/trade_dates_<起>_<止>.csv      交易日历，原样保存
  data/raw/baostock/k_d_hfq_<起>_<止>/<code>.csv   每只股票的后复权日线，原样保存（--adjust hfq，默认）
  data/raw/baostock/k_d_raw_<起>_<止>/<code>.csv   每只股票的不复权日线，原样保存（--adjust raw，决策 S1-14）
  data/logs/s1_1_fetch_<时间>.log                  拉取日志（失败的代码也记在这里）

可重复运行：已拉过的股票跳过，只补缺的。股票列表默认用已有的最新快照（保证股票池不变），
加 --refresh-basic 才重新拉一份新快照。

--adjust raw 时：股票列表固定用后复权那次的快照（paths.HFQ_PULL_BASIC），并检查股票池和
后复权目录里的文件一一对应，不一致就停，保证两份数据的股票池完全一样（决策 S1-14）。

用法：
  uv run python scripts/s1_1_fetch_baostock.py                       # 后复权全量
  uv run python scripts/s1_1_fetch_baostock.py --limit 20            # 只拉前 20 只，试跑
  uv run python scripts/s1_1_fetch_baostock.py --adjust raw          # 不复权全量（S1-14）
"""

import argparse
import datetime as dt
import logging
import os
import sys
import time
from multiprocessing import Pool

from momentum import baostock_io as bio
from momentum import paths
from momentum.config import ADJUSTFLAG_HFQ, ADJUSTFLAG_RAW, DAILY_FIELDS, FETCH_END, FETCH_START
from momentum.rawdata import latest_stock_basic_path, load_calendar, load_stock_basic
from momentum.universe import a_share_stocks, stock_pool

START = f"{FETCH_START:%Y-%m-%d}"  # 决策 S0-03
END = f"{FETCH_END:%Y-%m-%d}"
MAX_TRIES = 4
# --adjust 取值 → (adjustflag, 输出路径函数)
ADJUST = {
    "hfq": (ADJUSTFLAG_HFQ, paths.daily_csv),  # 决策 S1-02 / S1-14
    "raw": (ADJUSTFLAG_RAW, paths.daily_raw_csv),  # 决策 S1-14
}

log = logging.getLogger("fetch")


def write_new(df, path):
    """只写新文件：先写临时文件再改名，中途断掉不会留下半个文件；目标已存在就报错。"""
    if path.exists():
        raise FileExistsError(f"{path} 已存在，data/raw 只增不改")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def ensure_stock_basic(refresh: bool):
    if not refresh:
        try:
            p = latest_stock_basic_path()
            log.info("股票列表：用已有快照 %s", p.name)
            return p
        except FileNotFoundError:
            pass
    p = paths.stock_basic_csv(f"{dt.date.today():%Y-%m-%d}")
    if p.exists():
        log.info("股票列表：今天的快照已存在 %s", p.name)
        return p
    with bio.session():
        df = bio.stock_basic()
    write_new(df, p)
    log.info("股票列表：新拉快照 %s，%d 行", p.name, len(df))
    return p


def ensure_trade_dates():
    p = paths.TRADE_DATES_CSV
    if p.exists():
        log.info("交易日历：用已有文件 %s", p.name)
        return
    with bio.session():
        df = bio.trade_dates(START, END)
    write_new(df, p)
    log.info("交易日历：新拉 %s，%d 行", p.name, len(df))


# ---------- 并行拉日线 ----------


_ADJ = None


def _worker_init(adjust):
    global _ADJ
    _ADJ = adjust
    sys.stdout = open(os.devnull, "w")  # baostock 会打印登录信息
    bio.login()


def _fetch_one(code):
    flag, path_of = ADJUST[_ADJ]
    path = path_of(code)
    if path.exists():
        return code, "skip", None
    err = None
    for k in range(MAX_TRIES):
        try:
            # 决策 S1-14：后复权 / 不复权日线，字段相同（DAILY_FIELDS）
            df = bio.daily_k(code, START, END, DAILY_FIELDS, flag)
            write_new(df, path)
            return code, "ok", len(df)
        except bio.BaostockError as e:
            err = str(e)
            time.sleep(2 * (k + 1))
            try:  # 长时间运行后登录可能失效，重新登录再试
                bio.logout()
                bio.login()
            except Exception as e2:  # noqa: BLE001
                err += f" | 重新登录失败：{e2}"
    return code, "fail", err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="只拉前 N 只（试跑用）")
    ap.add_argument("--refresh-basic", action="store_true", help="重新拉一份股票列表快照")
    ap.add_argument("--adjust", choices=sorted(ADJUST), default="hfq", help="hfq 后复权（默认），raw 不复权")
    args = ap.parse_args()
    _, path_of = ADJUST[args.adjust]

    paths.LOGS.mkdir(parents=True, exist_ok=True)
    logfile = paths.LOGS / f"s1_1_fetch_{args.adjust}_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(logfile, encoding="utf-8"), logging.StreamHandler()],
    )

    if args.adjust == "raw":
        if args.refresh_basic:
            raise SystemExit("--adjust raw 必须用后复权那次的快照，不能 --refresh-basic")
        basic_path = paths.RAW_BAOSTOCK / paths.HFQ_PULL_BASIC
        log.info("股票列表：用后复权那次的快照 %s（决策 S1-14）", basic_path.name)
    else:
        basic_path = ensure_stock_basic(args.refresh_basic)
    ensure_trade_dates()

    cal = load_calendar()
    pool = stock_pool(a_share_stocks(load_stock_basic(basic_path)), cal)
    codes = pool["code"].tolist()
    log.info("股票池 %d 只（快照 %s）", len(codes), basic_path.name)
    if args.adjust == "raw":
        # 决策 S1-14：股票池必须和后复权那次完全一样
        hfq_codes = sorted(f.stem for f in paths.DAILY_HFQ_DIR.glob("*.csv"))
        if hfq_codes != sorted(codes):
            extra, miss = set(codes) - set(hfq_codes), set(hfq_codes) - set(codes)
            raise SystemExit(f"股票池和后复权目录不一致：池里多 {sorted(extra)[:5]}，池里少 {sorted(miss)[:5]}")
        log.info("股票池与后复权目录的 %d 个文件一一对应", len(hfq_codes))
    if args.limit:
        codes = codes[: args.limit]
    todo = [c for c in codes if not path_of(c).exists()]
    log.info("本次要拉 %d 只，已有 %d 只", len(todo), len(codes) - len(todo))

    t0 = time.time()
    n_ok, fails = 0, []
    with Pool(args.workers, initializer=_worker_init, initargs=(args.adjust,)) as p:
        for i, (code, status, info) in enumerate(p.imap_unordered(_fetch_one, todo), 1):
            if status == "ok":
                n_ok += 1
                if info == 0:
                    log.info("空结果：%s 0 行", code)
            elif status == "fail":
                fails.append(code)
                log.info("失败：%s %s", code, info)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - t0
                log.info("进度 %d/%d，用时 %.0f 秒，预计还要 %.0f 分钟", i, len(todo), el, el / i * (len(todo) - i) / 60)
    log.info("完成：成功 %d，失败 %d：%s", n_ok, len(fails), fails)
    log.info("日志：%s", logfile)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
