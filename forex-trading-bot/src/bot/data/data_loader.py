import time
from datetime import datetime
from typing import Optional, Tuple

import MetaTrader5 as mt5
import pandas as pd


class MetaTrader5ConnectionError(Exception):
    pass


def initialize_mt5(
    login: int,
    password: str,
    server: str,
    path: Optional[str] = None,
    timeout: int = 10,
    retries: int = 3,
    retry_delay: float = 2.0,
) -> None:
    """Initialize MetaTrader5 and connect to the Exness demo account.

    Args:
        login: Demo account login number.
        password: Account password.
        server: Exness demo server name.
        path: Optional path to MetaTrader 5 terminal executable.
        timeout: Connection timeout in seconds.
        retries: Number of connection attempts.
        retry_delay: Delay between retries in seconds.

    Raises:
        MetaTrader5ConnectionError: If connection cannot be established.
    """
    if path:
        mt5.initialize(path)
    else:
        mt5.initialize()

    for attempt in range(1, retries + 1):
        connected = mt5.login(login, password, server)
        if connected:
            if mt5.wait_for_terminal(timeout):
                return
            mt5.shutdown()

        if attempt < retries:
            time.sleep(retry_delay)
            if path:
                mt5.initialize(path)
            else:
                mt5.initialize()

    raise MetaTrader5ConnectionError(
        f"Failed to connect to MT5 server '{server}' after {retries} attempts."
    )


def shutdown_mt5() -> None:
    """Shut down the MetaTrader5 connection cleanly."""
    if mt5.initialize():
        mt5.shutdown()


def is_connected() -> bool:
    """Return True when MT5 is initialized and logged in."""
    return mt5.initialize() and mt5.terminal_info().trade_allowed


def _validate_range(start: Optional[datetime], end: Optional[datetime]) -> Tuple[datetime, datetime]:
    if start is None and end is None:
        raise ValueError("Either start or end datetime must be provided.")

    if start is None:
        start = datetime.utcfromtimestamp(0)
    if end is None:
        end = datetime.utcnow()
    if start >= end:
        raise ValueError("start must be earlier than end.")
    return start, end


def fetch_candles(
    symbol: str,
    timeframe: int,
    count: Optional[int] = 100,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch OHLCV candle data from MetaTrader5.

    Args:
        symbol: Trading instrument symbol (e.g. 'EURUSD').
        timeframe: MT5 timeframe constant like mt5.TIMEFRAME_M1.
        count: Number of candles to retrieve when start/end omitted.
        start: Optional UTC start datetime.
        end: Optional UTC end datetime.
        timeout: Timeout in seconds for the MT5 terminal.

    Returns:
        pandas.DataFrame with columns ['time', 'open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume'].

    Raises:
        MetaTrader5ConnectionError: If MT5 is not connected.
        ValueError: If arguments are invalid or no data is returned.
    """
    if not mt5.initialize():
        raise MetaTrader5ConnectionError("MetaTrader5 is not initialized.")

    if not mt5.wait_for_terminal(timeout):
        raise MetaTrader5ConnectionError("MT5 terminal did not become ready within timeout.")

    if start is not None or end is not None:
        start, end = _validate_range(start, end)
        rates = mt5.copy_rates_range(symbol, timeframe, start, end)
    else:
        if count is None or count <= 0:
            raise ValueError("count must be a positive integer when start/end are omitted.")
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)

    if rates is None:
        raise ValueError(f"No candle data returned for {symbol}.")

    data = pd.DataFrame(rates)
    if data.empty:
        raise ValueError(f"No candle rows returned for {symbol}.")

    data["time"] = pd.to_datetime(data["time"], unit="s", utc=True)
    data = data.rename(columns={"tick_volume": "volume"})
    return data[["time", "open", "high", "low", "close", "volume", "spread", "real_volume"]]


def fetch_latest_ohlcv(
    symbol: str,
    timeframe: int,
    count: int = 100,
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch the latest OHLCV candles for a symbol."""
    return fetch_candles(symbol=symbol, timeframe=timeframe, count=count, timeout=timeout)
