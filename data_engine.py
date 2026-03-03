"""
Lazarus-BTC Data Engine
Asynchronous Data Ingestion Pipeline using CCXT, DuckDB, and Pandas.

Author: Senior Python Quant Developer
Stack: ccxt.async_support, duckdb, pandas, asyncio
Version: 1.1 (Fixed Exchange Integration)
"""

import asyncio
import os
from datetime import datetime, timezone
from typing import Optional, Tuple, Dict, Any
import logging

import pandas as pd
import duckdb

# CCXT Async Support
try:
    import ccxt.async_support as ccxt
except ImportError:
    raise ImportError("ccxt is required. Install with: pip install ccxt")

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# STEP 1: DATABASE INITIALIZATION
# =============================================================================

class DuckDBManager:
    """
    Manages DuckDB database operations for the Lazarus-BTC platform.
    Handles initialization, table creation, and data persistence.
    """
    
    def __init__(self, db_path: str = "lazarus.db"):
        """
        Initialize DuckDBManager with database path.
        
        Args:
            db_path: Path to the DuckDB database file
        """
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self) -> None:
        """
        Initialize the database and create tables if they don't exist.
        """
        conn = duckdb.connect(self.db_path)
        try:
            # Create btc_ohlcv_4h table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS btc_ohlcv_4h (
                    timestamp BIGINT PRIMARY KEY,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE
                )
            """)
            
            # Create market_metrics table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_metrics (
                    timestamp BIGINT PRIMARY KEY,
                    funding_rate DOUBLE,
                    open_interest DOUBLE,
                    global_mcap_change DOUBLE,
                    order_book_imbalance DOUBLE
                )
            """)
            
            conn.commit()
            logger.info(f"Database initialized: {self.db_path}")
            
        except Exception as e:
            logger.error(f"Database initialization error: {e}")
            raise
        finally:
            conn.close()
    
    def upsert_ohlcv(self, df: pd.DataFrame) -> None:
        """
        Upsert OHLCV data into the database.
        
        Args:
            df: DataFrame with columns [timestamp, open, high, low, close, volume]
        """
        if df.empty:
            logger.warning("Empty OHLCV DataFrame, skipping upsert")
            return
        
        conn = duckdb.connect(self.db_path)
        try:
            # Register the DataFrame as a temporary view
            conn.register("temp_ohlcv", df)
            
            # Upsert using INSERT OR REPLACE (DuckDB syntax)
            conn.execute("""
                INSERT OR REPLACE INTO btc_ohlcv_4h
                SELECT * FROM temp_ohlcv
            """)
            
            conn.commit()
            logger.debug(f"Upserted {len(df)} OHLCV records")
            
        except Exception as e:
            logger.error(f"OHLCV upsert error: {e}")
            raise
        finally:
            conn.close()
    
    def insert_market_metrics(
        self,
        timestamp: int,
        funding_rate: float,
        open_interest: float,
        global_mcap_change: float,
        order_book_imbalance: float
    ) -> None:
        """
        Insert market metrics into the database.
        
        Args:
            timestamp: Unix timestamp in milliseconds
            funding_rate: Current funding rate
            open_interest: Open interest value
            global_mcap_change: Global market cap change percentage
            order_book_imbalance: Calculated OBI value
        """
        conn = duckdb.connect(self.db_path)
        try:
            conn.execute("""
                INSERT OR REPLACE INTO market_metrics 
                (timestamp, funding_rate, open_interest, global_mcap_change, order_book_imbalance)
                VALUES (?, ?, ?, ?, ?)
            """, (timestamp, funding_rate, open_interest, global_mcap_change, order_book_imbalance))
            
            conn.commit()
            logger.debug("Inserted market metrics")
            
        except Exception as e:
            logger.error(f"Market metrics insert error: {e}")
            raise
        finally:
            conn.close()


# =============================================================================
# STEP 2: ASYNC DATA FETCHING (CCXT)
# =============================================================================

class CryptoDataFetcher:
    """
    Asynchronous cryptocurrency data fetcher using CCXT.
    Fetches OHLCV, market metrics, and order book data from Bybit (more reliable for public data).
    """
    
    def __init__(self, exchange_id: str = "bybit"):
        """
        Initialize the fetcher with specified exchange.
        
        Args:
            exchange_id: CCXT exchange identifier (default: bybit - better public API support)
        """
        self.exchange_id = exchange_id
        self.exchange: Optional[Any] = None
        self.symbol = "BTC/USDT:USDT"  # Linear perpetual format for bybit
        self.max_retries = 3
        self.retry_delay = 2  # seconds
    
    async def initialize(self) -> None:
        """
        Initialize the exchange connection.
        """
        try:
            exchange_class = getattr(ccxt, self.exchange_id)
            self.exchange = exchange_class({
                'enableRateLimit': True,  # Respect exchange rate limits
                'options': {
                    'defaultType': 'swap',  # Use perpetual contracts
                }
            })
            await self.exchange.load_markets()
            
            # Check if symbol exists, if not try alternative format
            if self.symbol not in self.exchange.markets:
                # Try alternative symbol format
                alt_symbol = "BTC/USDT"
                if alt_symbol in self.exchange.markets:
                    self.symbol = alt_symbol
                    logger.info(f"Using alternative symbol: {self.symbol}")
                else:
                    logger.warning(f"Symbol {self.symbol} not found in markets")
            
            logger.info(f"Initialized exchange: {self.exchange_id} | Symbol: {self.symbol}")
        except Exception as e:
            logger.error(f"Exchange initialization error: {e}")
            raise
    
    async def close(self) -> None:
        """
        Close the exchange connection gracefully.
        """
        if self.exchange:
            await self.exchange.close()
            logger.info("Exchange connection closed")
    
    async def _fetch_with_retry(self, fetch_func, *args, **kwargs) -> Any:
        """
        Helper method to fetch data with retry logic and exponential backoff.
        
        Args:
            fetch_func: Async function to call
            *args, **kwargs: Arguments to pass to fetch_func
            
        Returns:
            Result from fetch_func
        """
        for attempt in range(self.max_retries):
            try:
                return await fetch_func(*args, **kwargs)
            except ccxt.NetworkError as e:
                wait_time = self.retry_delay * (2 ** attempt)
                logger.warning(f"Network error on attempt {attempt + 1}/{self.max_retries}: {e}")
                logger.warning(f"Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            except ccxt.ExchangeError as e:
                logger.error(f"Exchange error: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                raise
        
        raise Exception(f"Failed after {self.max_retries} attempts")
    
    async def fetch_historical_4h(self, limit: int = 100) -> pd.DataFrame:
        """
        Fetch the last N periods of 4H OHLCV data for BTC/USDT.
        
        Args:
            limit: Number of candles to fetch (default: 100)
            
        Returns:
            DataFrame with columns [timestamp, open, high, low, close, volume]
        """
        logger.debug(f"Fetching {limit} 4H candles for {self.symbol}")
        
        ohlcv = await self._fetch_with_retry(
            self.exchange.fetch_ohlcv,
            self.symbol,
            timeframe='4h',
            limit=limit
        )
        
        # Convert to DataFrame
        # CCXT OHLCV format: [[timestamp, open, high, low, close, volume], ...]
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        
        # Ensure timestamp is int64 (milliseconds)
        df['timestamp'] = df['timestamp'].astype('int64')
        
        logger.info(f"Fetched {len(df)} OHLCV records")
        return df
    
    async def fetch_market_metrics(self) -> Dict[str, float]:
        """
        Fetch current market metrics: Funding Rate and Open Interest.
        
        Returns:
            Dictionary with funding_rate, open_interest, and timestamp
        """
        logger.debug("Fetching market metrics")
        
        funding_rate = 0.0
        open_interest = 0.0
        
        # Fetch funding rate - try multiple methods
        try:
            # Method 1: Try fetch_funding_rate
            try:
                funding_data = await self._fetch_with_retry(
                    self.exchange.fetch_funding_rate,
                    self.symbol
                )
                funding_rate = funding_data.get('fundingRate', 0.0) or 0.0
                logger.debug(f"Funding rate from fetch_funding_rate: {funding_rate}")
            except Exception as e1:
                logger.debug(f"fetch_funding_rate failed: {e1}")
                
                # Method 2: Try to get from ticker
                try:
                    ticker = await self._fetch_with_retry(
                        self.exchange.fetch_ticker,
                        self.symbol
                    )
                    funding_rate = ticker.get('fundingRate', 0.0) or 0.0
                    if not funding_rate:
                        # Some exchanges store it in info
                        info = ticker.get('info', {})
                        funding_rate = float(info.get('fundingRate', 0.0) or 0.0)
                    logger.debug(f"Funding rate from ticker: {funding_rate}")
                except Exception as e2:
                    logger.warning(f"Could not fetch funding rate from ticker: {e2}")
        except Exception as e:
            logger.warning(f"Could not fetch funding rate: {e}")
        
        # Fetch open interest
        try:
            oi_data = await self._fetch_with_retry(
                self.exchange.fetch_open_interest,
                self.symbol
            )
            open_interest = oi_data.get('openInterestAmount', 0.0) or 0.0
            
            # Convert to proper value if needed (some exchanges return in base currency)
            if open_interest and open_interest > 0:
                # If OI seems to be in BTC (value < 100,000), multiply by price to get USD value
                if open_interest < 100000:
                    # Get current price for conversion
                    ticker = await self._fetch_with_retry(
                        self.exchange.fetch_ticker,
                        self.symbol
                    )
                    price = ticker.get('last', 0.0) or 0.0
                    if price > 0:
                        open_interest = open_interest * price
            
            logger.debug(f"Open interest: {open_interest:,.0f}")
        except Exception as e:
            logger.warning(f"Could not fetch open interest: {e}")
            open_interest = 0.0
        
        # Global market cap change - placeholder
        # In production, fetch this from CoinGecko or CoinMarketCap
        global_mcap_change = 0.0
        
        timestamp = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        metrics = {
            'timestamp': timestamp,
            'funding_rate': funding_rate,
            'open_interest': open_interest,
            'global_mcap_change': global_mcap_change
        }
        
        logger.info(f"Market metrics - Funding: {funding_rate:.8f}, OI: {open_interest:,.0f}")
        return metrics
    
    async def fetch_order_book_imbalance(self, depth: int = 10) -> float:
        """
        Fetch L2 Order Book and calculate Order Book Imbalance (OBI).
        
        OBI = (Total Bid Volume - Total Ask Volume) / (Total Bid Volume + Total Ask Volume)
        
        Args:
            depth: Order book depth to fetch (default: 10)
            
        Returns:
            Order Book Imbalance value (-1.0 to 1.0)
        """
        logger.debug(f"Fetching order book (depth={depth})")
        
        order_book = await self._fetch_with_retry(
            self.exchange.fetch_order_book,
            self.symbol,
            limit=depth
        )
        
        bids = order_book.get('bids', [])
        asks = order_book.get('asks', [])
        
        # Calculate total volumes
        # bids/asks format: [[price, amount], ...]
        total_bid_volume = sum(bid[1] for bid in bids) if bids else 0
        total_ask_volume = sum(ask[1] for ask in asks) if asks else 0
        
        total_volume = total_bid_volume + total_ask_volume
        
        if total_volume == 0:
            logger.warning("Zero total volume in order book")
            return 0.0
        
        # Calculate OBI
        obi = (total_bid_volume - total_ask_volume) / total_volume
        
        logger.info(f"Order Book Imbalance: {obi:.4f} (Bid: {total_bid_volume:.4f}, Ask: {total_ask_volume:.4f})")
        return obi


# =============================================================================
# STEP 3: THE UPDATE LOOP (DAEMON)
# =============================================================================

async def run_data_pipeline() -> None:
    """
    Main async function that runs the continuous data ingestion pipeline.
    
    This function:
    1. Initializes the database and fetcher
    2. Runs a continuous loop fetching and storing data
    3. Sleeps for 60 seconds between iterations
    """
    logger.info("=" * 60)
    logger.info("LAZARUS-BTC Data Pipeline Starting...")
    logger.info("=" * 60)
    
    # Initialize components
    db = DuckDBManager(db_path="lazarus.db")
    fetcher = CryptoDataFetcher(exchange_id="bybit")  # Using Bybit for better public API support
    
    await fetcher.initialize()
    
    try:
        while True:
            try:
                iteration_start = datetime.now()
                logger.info("-" * 60)
                logger.info(f"Starting data fetch cycle at {iteration_start.strftime('%Y-%m-%d %H:%M:%S')}")
                
                # 1. Fetch and upsert OHLCV data
                ohlcv_df = await fetcher.fetch_historical_4h(limit=100)
                db.upsert_ohlcv(ohlcv_df)
                
                # 2. Fetch market metrics
                metrics = await fetcher.fetch_market_metrics()
                
                # 3. Fetch order book imbalance
                obi = await fetcher.fetch_order_book_imbalance(depth=10)
                
                # 4. Insert market metrics with OBI
                db.insert_market_metrics(
                    timestamp=metrics['timestamp'],
                    funding_rate=metrics['funding_rate'],
                    open_interest=metrics['open_interest'],
                    global_mcap_change=metrics['global_mcap_change'],
                    order_book_imbalance=obi
                )
                
                # Success log
                cycle_duration = (datetime.now() - iteration_start).total_seconds()
                logger.info(f"✓ Data cycle completed successfully in {cycle_duration:.2f}s")
                logger.info(f"  - OHLCV records: {len(ohlcv_df)}")
                logger.info(f"  - Latest price: ${ohlcv_df['close'].iloc[-1]:,.2f}")
                logger.info(f"  - Funding rate: {metrics['funding_rate']:.8f}")
                logger.info(f"  - OI: ${metrics['open_interest']:,.0f}")
                logger.info(f"  - OBI: {obi:.4f}")
                
            except Exception as e:
                logger.error(f"Error in data cycle: {e}")
                # Continue to next iteration even if this one failed
            
            # Sleep for 60 seconds before next iteration
            logger.info("Sleeping for 60 seconds...")
            await asyncio.sleep(60)
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    finally:
        await fetcher.close()
        logger.info("Pipeline shutdown complete")


# =============================================================================
# STEP 4: BRIDGE FUNCTION FOR STREAMLIT
# =============================================================================

def get_latest_market_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Synchronous bridge function for Streamlit to fetch latest data.
    
    Connects to the database in read-only mode and retrieves:
    - Latest 100 rows of OHLCV data as a pandas DataFrame
    - Latest single row of market metrics as a dictionary
    
    Returns:
        Tuple of (df_ohlcv, dict_metrics)
        If data is not available, returns empty DataFrame and default metrics dict
    """
    db_path = "lazarus.db"
    
    # Check if database exists
    if not os.path.exists(db_path):
        logger.warning(f"Database not found: {db_path}")
        return _get_default_data()
    
    try:
        # Connect in read-only mode
        conn = duckdb.connect(db_path, read_only=True)
        
        # Query latest 100 OHLCV rows
        ohlcv_df = conn.execute("""
            SELECT * FROM btc_ohlcv_4h
            ORDER BY timestamp DESC
            LIMIT 100
        """).fetchdf()
        
        # Reverse to have chronological order
        ohlcv_df = ohlcv_df.sort_values('timestamp').reset_index(drop=True)
        
        # Query latest market metrics
        metrics_result = conn.execute("""
            SELECT * FROM market_metrics
            ORDER BY timestamp DESC
            LIMIT 1
        """).fetchdf()
        
        conn.close()
        
        # Convert metrics to dictionary
        if not metrics_result.empty:
            metrics_dict = metrics_result.iloc[0].to_dict()
        else:
            metrics_dict = _get_default_metrics()
        
        logger.debug(f"Retrieved {len(ohlcv_df)} OHLCV records and latest metrics")
        return ohlcv_df, metrics_dict
        
    except Exception as e:
        logger.error(f"Error fetching data from database: {e}")
        return _get_default_data()


def _get_default_metrics() -> Dict[str, Any]:
    """
    Return default metrics when database is unavailable.
    """
    return {
        'timestamp': int(datetime.now(timezone.utc).timestamp() * 1000),
        'funding_rate': 0.0,
        'open_interest': 0.0,
        'global_mcap_change': 0.0,
        'order_book_imbalance': 0.0
    }


def _get_default_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Return default data when database is unavailable.
    """
    df = pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df, _get_default_metrics()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    """
    Run the data pipeline when executed directly.
    Usage: python data_engine.py
    """
    try:
        asyncio.run(run_data_pipeline())
    except KeyboardInterrupt:
        logger.info("Pipeline terminated by user")
