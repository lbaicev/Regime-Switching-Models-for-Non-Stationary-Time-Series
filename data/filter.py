"""
The stocks kept for the experiments: those with a traded price on every
trading day of the range and no daily return at or over a bound

Run from the repository root as python -m data.filter
"""
import argparse
import os

from utils.panel import FIELDS, PROCESSED_DIR, RAW_DIR, read_frame


def filter_universe(panel, max_return):
    """Whether each stock lacks a traded price on some day, and whether one
    of its daily returns is at or over max_return"""
    missing = panel['volume'].fillna(0.) == 0.
    for field in FIELDS:
        missing |= panel[field].isna()
    incomplete = missing.any()
    extreme = (panel['close'].pct_change() >= max_return).any()

    return incomplete, extreme


parser = argparse.ArgumentParser(description='Universe filter')
parser.add_argument('--max_return', type=float, default=1.,
                    help='Drop a stock with a daily return at or over this, '
                    '1 being 100 percent')
args = parser.parse_args()

# The trading days are the days the index has a price on
market = read_frame(RAW_DIR, 'market')
days = market['index'].dropna().index
panel = {field: read_frame(RAW_DIR, field).reindex(days) for field in FIELDS}

incomplete, extreme = filter_universe(panel, args.max_return)
keep = ~incomplete & ~extreme
print("Dropped %d stocks without a traded price on every day and %d with a "
      "daily return at or over %g%%" % (incomplete.sum(),
                                        (extreme & ~incomplete).sum(),
                                        100 * args.max_return))

os.makedirs(PROCESSED_DIR, exist_ok=True)
for field in FIELDS:
    panel[field].loc[:, keep].to_csv(os.path.join(PROCESSED_DIR,
                                                  field + '.csv'))
market.reindex(days).ffill().to_csv(os.path.join(PROCESSED_DIR, 'market.csv'))
print("Kept %d stocks over %d days, %s to %s"
      % (keep.sum(), len(days), days[0].date(), days[-1].date()))
