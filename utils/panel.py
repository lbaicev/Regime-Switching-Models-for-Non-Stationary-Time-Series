"""
The filtered price panel, its log returns and the fit and evaluation windows
of every split
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(ROOT, 'data', 'processed')
FIELDS = ('open', 'high', 'low', 'close', 'volume')

# First day of the fit window, first and last evaluation day of every split,
# a calendar year fitted on the FIT_YEARS years before it
YEARS = (2020, 2021, 2022)
FIT_YEARS = 3
SPLITS = {str(year): ('%d-01-01' % (year - FIT_YEARS), '%d-01-01' % year,
                      '%d-12-31' % year)
          for year in YEARS}


def read_frame(folder, name):
    """A days x columns frame of a data folder"""
    return pd.read_csv(os.path.join(folder, name + '.csv'), index_col=0,
                       parse_dates=True)


def load_panel(split):
    """The filtered frames (days x stocks) of every field over the fit and
    evaluation windows of a split, and the market"""
    start, _, end = SPLITS[split]
    panel = {field: read_frame(PROCESSED_DIR, field).loc[start:end]
             for field in FIELDS}
    panel['market'] = read_frame(PROCESSED_DIR, 'market').loc[start:end]
    return panel


def log_returns(close):
    """Daily log returns, the first day missing"""
    return np.log(close).diff()


def split_days(dates, split):
    """Positions of the first and last evaluation day of a split"""
    _, first, last = SPLITS[split]
    return (dates.searchsorted(pd.Timestamp(first)),
            dates.searchsorted(pd.Timestamp(last), side='right') - 1)


def forecast_origins(dates, split):
    """Positions of the days every model forecasts from, a forecast made on
    day t using the data through t and targeting the days after it"""
    first, last = split_days(dates, split)
    return np.arange(first - 1, last)


def evaluated_days(dates, split, horizon):
    """Origins of a split whose whole target lies in its evaluation window"""
    origins = forecast_origins(dates, split)
    return dates[origins[:len(origins) - horizon + 1]]
