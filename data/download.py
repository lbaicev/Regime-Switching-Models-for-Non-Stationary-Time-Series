"""
The daily prices of the S&P 500 stocks, the S&P 500 index and the VIX from
Yahoo Finance

The tickers are the members at the end of 2022, read from the Wikipedia list
of S&P 500 companies as it stood then and kept in data/tickers.csv. A member
that Yahoo Finance does not list under that ticker comes back empty and is
dropped by the filter.

Run from the repository root as python -m data.download
"""
import argparse
import os
import time
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

from utils.panel import FIELDS, RAW_DIR, ROOT

# Revision of 28 December 2022 of the list of S&P 500 companies
WIKI_ADDRESS = ('https://en.wikipedia.org/w/index.php'
                '?title=List_of_S%26P_500_companies&oldid=1130173030')
USER_AGENT = 'regime-switching-models/1.0 (research script)'
TICKERS_PATH = os.path.join(ROOT, 'data', 'tickers.csv')
MARKET = {'^GSPC': 'index', '^VIX': 'vix'}
RETRY_PAUSE = 60


def get_sp500_tickers():
    """The S&P 500 tickers, a share class spelled with a dash as on Yahoo"""
    if os.path.isfile(TICKERS_PATH):
        return pd.read_csv(TICKERS_PATH)['ticker'].tolist()

    resp = requests.get(WIKI_ADDRESS, headers={'User-Agent': USER_AGENT},
                        timeout=30)
    resp.raise_for_status()
    symbols = pd.read_html(StringIO(resp.text))[0]['Symbol']
    tickers = sorted(symbols.str.replace('.', '-', regex=False))
    pd.Series(tickers, name='ticker').to_csv(TICKERS_PATH, index=False)

    return tickers


def download_prices(tickers, start_date, end_date):
    """Adjusted daily prices and volumes, with (field, ticker) columns"""
    end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    prices = yf.download(tickers, start=start_date, end=end,
                         auto_adjust=True, progress=False)

    # A rate limited ticker comes back empty and is downloaded once more
    close = prices['Close'].reindex(columns=tickers)
    empty = close.columns[close.isna().all()].tolist()
    if empty:
        print("Retrying %d empty tickers in %d seconds"
              % (len(empty), RETRY_PAUSE))
        time.sleep(RETRY_PAUSE)
        prices.update(yf.download(empty, start=start_date, end=end,
                                  auto_adjust=True, progress=False))

    return prices


parser = argparse.ArgumentParser(description='S&P 500 daily prices')
parser.add_argument('--start_date', default='2017-01-01',
                    help='First day, in YYYY-MM-DD format')
parser.add_argument('--end_date', default='2022-12-31',
                    help='Last day, in YYYY-MM-DD format')
args = parser.parse_args()

if os.path.isfile(os.path.join(RAW_DIR, 'close.csv')):
    raise SystemExit("Skipping download, %s already holds the prices"
                     % RAW_DIR)

tickers = get_sp500_tickers()
print("Downloading the daily prices of %d stocks" % len(tickers))
prices = download_prices(tickers + list(MARKET), args.start_date,
                         args.end_date)

os.makedirs(RAW_DIR, exist_ok=True)
for field in FIELDS:
    frame = prices[field.capitalize()].reindex(columns=tickers)
    frame.to_csv(os.path.join(RAW_DIR, field + '.csv'))
market = prices['Close'][list(MARKET)].rename(columns=MARKET)
market.to_csv(os.path.join(RAW_DIR, 'market.csv'))
print("Wrote the prices of %d days into %s" % (len(prices), RAW_DIR))
