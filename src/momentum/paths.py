"""项目内的数据和输出路径。只是文件位置，不涉及研究口径。"""

from pathlib import Path

from .config import ADJUSTFLAG_HFQ, ADJUSTFLAG_RAW, FETCH_END, FETCH_START

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_BAOSTOCK = DATA / "raw" / "baostock"
PROCESSED = DATA / "processed"
LOGS = DATA / "logs"
OUTPUTS = ROOT / "outputs"

_RANGE = f"{FETCH_START:%Y-%m-%d}_{FETCH_END:%Y-%m-%d}"
_ADJ_NAME = {"1": "hfq", "2": "qfq", "3": "raw"}

TRADE_DATES_CSV = RAW_BAOSTOCK / f"trade_dates_{_RANGE}.csv"
STOCK_BASIC_GLOB = "stock_basic_*.csv"  # 文件名里是拉取日，例如 stock_basic_2026-12-05.csv
DAILY_HFQ_DIR = RAW_BAOSTOCK / f"k_d_{_ADJ_NAME[ADJUSTFLAG_HFQ]}_{_RANGE}"
DAILY_RAW_DIR = RAW_BAOSTOCK / f"k_d_{_ADJ_NAME[ADJUSTFLAG_RAW]}_{_RANGE}"  # 不复权（S1-14）
# 后复权那次全量拉取用的股票列表快照；不复权补拉必须用同一份（S1-14）
HFQ_PULL_BASIC = "stock_basic_2026-12-06.csv"


def stock_basic_csv(snapshot_day: str) -> Path:
    return RAW_BAOSTOCK / f"stock_basic_{snapshot_day}.csv"


def daily_csv(code: str) -> Path:
    return DAILY_HFQ_DIR / f"{code}.csv"


def daily_raw_csv(code: str) -> Path:
    return DAILY_RAW_DIR / f"{code}.csv"
