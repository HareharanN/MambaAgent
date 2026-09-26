"""Price calculations for inventory items."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def to_money(value) -> Decimal:
    """Convert a number to a Decimal rounded to the cent."""
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def apply_discount(price, percent) -> Decimal:
    """Return ``price`` reduced by ``percent`` percent, rounded to the cent."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return to_money(Decimal(str(price)) * Decimal(str(percent)) / 100)


def add_tax(price, rate) -> Decimal:
    """Return ``price`` with a fractional tax ``rate`` (e.g. 0.18) added."""
    return to_money(Decimal(str(price)) * (1 + Decimal(str(rate))))
