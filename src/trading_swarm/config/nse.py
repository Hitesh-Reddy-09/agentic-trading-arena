from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from decimal import ROUND_HALF_UP, Decimal
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
NSE_TICK_PAISE = 5  # ₹0.05 tick size for NSE equities
MARKET_OPEN = time(9, 15)
MIS_SQUARE_OFF_START = time(15, 15)
MARKET_CLOSE = time(15, 30)

# Example default holiday set (configurable/extendable per year)
DEFAULT_NSE_HOLIDAYS: frozenset[str] = frozenset(
    {
        "2026-01-26",
        "2026-03-03",
        "2026-03-26",
        "2026-03-31",
        "2026-04-03",
        "2026-04-14",
        "2026-05-01",
        "2026-08-15",
        "2026-10-02",
        "2026-11-09",
        "2026-12-25",
    }
)


def is_valid_nse_tick(price_paise: int, tick_paise: int = NSE_TICK_PAISE) -> bool:
    return price_paise > 0 and (price_paise % tick_paise == 0)


def is_nse_market_open(
    ts_utc: datetime,
    holidays: frozenset[str] = DEFAULT_NSE_HOLIDAYS,
) -> bool:
    ts_ist = ts_utc.astimezone(IST)
    if ts_ist.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    if ts_ist.strftime("%Y-%m-%d") in holidays:
        return False
    t = ts_ist.time()
    return MARKET_OPEN <= t <= MARKET_CLOSE


def should_square_off_mis(ts_utc: datetime) -> bool:
    ts_ist = ts_utc.astimezone(IST)
    return ts_ist.time() >= MIS_SQUARE_OFF_START


@dataclass(frozen=True)
class FeeBreakdown:
    brokerage_paise: int = 0
    stt_paise: int = 0
    exchange_txn_paise: int = 0
    sebi_paise: int = 0
    stamp_duty_paise: int = 0
    gst_paise: int = 0

    @property
    def total_paise(self) -> int:
        return (
            self.brokerage_paise
            + self.stt_paise
            + self.exchange_txn_paise
            + self.sebi_paise
            + self.stamp_duty_paise
            + self.gst_paise
        )


def _round_paise(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def calculate_nse_fees_paise(
    *,
    turnover_paise: int,
    side: str,
    product: str,
    fee_model: str = "REALISTIC_NSE",
) -> FeeBreakdown:
    """Compute NSE equity statutory charges in integer paise.

    Rates reflect standard Indian discount-broker equity schedules:
      - CNC (delivery): ₹0 brokerage, 0.1% STT both sides, 0.015% stamp on buy.
      - MIS (intraday): min(₹20, 0.03%) brokerage, 0.025% STT on sell, 0.003% stamp on buy.
      - Exchange txn: 0.00297%, SEBI: 0.0001%, GST: 18% on (brokerage + exchange + SEBI).
    """
    if fee_model == "ZERO_FEE" or turnover_paise <= 0:
        return FeeBreakdown()

    t = Decimal(turnover_paise)
    side_u = side.upper()
    prod_u = product.upper()

    if prod_u == "MIS":
        brokerage = min(2000, _round_paise(t * Decimal("0.0003")))  # ₹20 = 2000 paise cap
        stt = _round_paise(t * Decimal("0.00025")) if side_u == "SELL" else 0
        stamp = _round_paise(t * Decimal("0.00003")) if side_u == "BUY" else 0
    else:  # CNC delivery
        brokerage = 0
        stt = _round_paise(t * Decimal("0.001"))
        stamp = _round_paise(t * Decimal("0.00015")) if side_u == "BUY" else 0

    exch = _round_paise(t * Decimal("0.0000297"))
    sebi = _round_paise(t * Decimal("0.000001"))
    gst = _round_paise(Decimal(brokerage + exch + sebi) * Decimal("0.18"))

    return FeeBreakdown(
        brokerage_paise=brokerage,
        stt_paise=stt,
        exchange_txn_paise=exch,
        sebi_paise=sebi,
        stamp_duty_paise=stamp,
        gst_paise=gst,
    )
