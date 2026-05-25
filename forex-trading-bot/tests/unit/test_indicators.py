import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
import pandas as pd

from bot.indicators import bollinger_bands, ema, macd, rsi, volatility


def test_ema_calculation():
    prices = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = ema(prices, period=3)
    expected = pd.Series([1.000000, 1.500000, 2.250000, 3.125000, 4.062500, 5.031250])
    pd.testing.assert_series_equal(result, expected)


def test_bollinger_bands_calculation():
    prices = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    upper, middle, lower = bollinger_bands(prices, period=3, std_multiplier=2.0)

    expected_middle = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0])
    expected_std = pd.Series([np.nan, np.nan, np.sqrt(2 / 3), np.sqrt(2 / 3), np.sqrt(2 / 3)])
    expected_upper = expected_middle + 2.0 * expected_std
    expected_lower = expected_middle - 2.0 * expected_std

    pd.testing.assert_series_equal(middle, expected_middle)
    pd.testing.assert_series_equal(upper, expected_upper)
    pd.testing.assert_series_equal(lower, expected_lower)


def test_rsi_calculation():
    prices = pd.Series([45.0, 46.0, 47.0, 46.0, 45.0, 46.0, 47.0])
    result = rsi(prices, period=3)

    expected = pd.Series([
        np.nan,
        np.nan,
        np.nan,
        66.66666666666666,
        44.44444444444444,
        62.96296296296296,
        75.30864197530864,
    ])

    assert np.allclose(result[3:].values, expected[3:].values, atol=1e-8, equal_nan=True)


def test_macd_calculation():
    prices = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    macd_line, signal_line, histogram = macd(prices, fast_period=2, slow_period=4, signal_period=3)

    expected_fast = ema(prices, period=2)
    expected_slow = ema(prices, period=4)
    expected_macd = expected_fast - expected_slow
    expected_signal = expected_macd.ewm(span=3, adjust=False).mean()
    expected_hist = expected_macd - expected_signal

    pd.testing.assert_series_equal(macd_line, expected_macd)
    pd.testing.assert_series_equal(signal_line, expected_signal)
    pd.testing.assert_series_equal(histogram, expected_hist)


def test_volatility_calculation():
    prices = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
    result = volatility(prices, period=3)

    returns = np.log(prices / prices.shift(1))
    expected = returns.rolling(3, min_periods=3).std(ddof=0) * np.sqrt(3)

    pd.testing.assert_series_equal(result, expected)
