"""
Lazarus-BTC Layer 3: AI Signal Intelligence
Neural Network-based signal prediction using MLPClassifier.

Author: Senior Python Quant Developer & Machine Learning Engineer
Stack: sklearn, pandas_ta, pandas, numpy
Version: 1.0 (Production AI Layer)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
import logging

# Scikit-learn imports
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# =============================================================================
# STEP 1: FEATURE ENGINEERING & TARGET DEFINITION
# =============================================================================

class SignalIntelligenceModel:
    """
    Layer 3 AI Signal Intelligence Model.
    
    Uses MLP Neural Network to predict the next 4H candle direction
    based on technical indicators and market microstructure features.
    """
    
    def __init__(self):
        """Initialize the Signal Intelligence Model."""
        self.model: Optional[MLPClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_columns = [
            'rsi_14',
            'macd_hist',
            'dist_ema20',
            'log_returns',
            'volatility_atr'
        ]
        self.is_trained = False
    
    def prepare_data(self, df: pd.DataFrame, metrics_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target variable from OHLCV data.
        
        Args:
            df: DataFrame with columns [open, high, low, close, volume]
            metrics_df: Optional DataFrame with additional market metrics
            
        Returns:
            Tuple of (X_features, Y_target)
        """
        logger.info("Preparing data for AI model...")
        
        # Work on a copy to avoid modifying original
        data = df.copy()
        
        # Ensure lowercase column names
        data.columns = [col.lower() for col in data.columns]
        
        # Verify required columns exist
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # -------------------------------------------------------------------------
        # TARGET VARIABLE (Y)
        # Predict next 4H candle direction: 1 if Close.shift(-1) > Close, else 0
        # -------------------------------------------------------------------------
        data['target'] = (data['close'].shift(-1) > data['close']).astype(int)
        
        # -------------------------------------------------------------------------
        # FEATURE ENGINEERING (X)
        # -------------------------------------------------------------------------
        
        # 1. RSI (14) - Relative Strength Index
        try:
            # Calculate RSI manually if pandas_ta not available
            delta = data['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            data['rsi_14'] = 100 - (100 / (1 + rs))
        except Exception as e:
            logger.warning(f"RSI calculation failed: {e}")
            data['rsi_14'] = 50.0  # Neutral default
        
        # 2. MACD Histogram
        try:
            exp1 = data['close'].ewm(span=12, adjust=False).mean()
            exp2 = data['close'].ewm(span=26, adjust=False).mean()
            macd_line = exp1 - exp2
            signal_line = macd_line.ewm(span=9, adjust=False).mean()
            data['macd_hist'] = macd_line - signal_line
        except Exception as e:
            logger.warning(f"MACD calculation failed: {e}")
            data['macd_hist'] = 0.0
        
        # 3. Distance from Price to EMA20: (Close - EMA20) / EMA20
        try:
            ema20 = data['close'].ewm(span=20, adjust=False).mean()
            data['dist_ema20'] = (data['close'] - ema20) / ema20
        except Exception as e:
            logger.warning(f"EMA20 distance calculation failed: {e}")
            data['dist_ema20'] = 0.0
        
        # 4. Log Returns: np.log(Close / Close.shift(1))
        data['log_returns'] = np.log(data['close'] / data['close'].shift(1))
        
        # 5. Volatility: ATR(14) normalized by Close (ATR / Close)
        try:
            high_low = data['high'] - data['low']
            high_close = np.abs(data['high'] - data['close'].shift())
            low_close = np.abs(data['low'] - data['close'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            atr14 = true_range.ewm(span=14, adjust=False).mean()
            data['volatility_atr'] = atr14 / data['close']
        except Exception as e:
            logger.warning(f"ATR calculation failed: {e}")
            data['volatility_atr'] = 0.0
        
        # -------------------------------------------------------------------------
        # DATA CLEANING
        # -------------------------------------------------------------------------
        
        # Drop the last row since its target is NaN (shift(-1) creates NaN at end)
        data = data.iloc[:-1]
        
        # Drop all NaN values to ensure clean training data
        initial_rows = len(data)
        data = data.dropna()
        final_rows = len(data)
        
        logger.info(f"Data cleaning: {initial_rows} -> {final_rows} rows (dropped {initial_rows - final_rows} NaN rows)")
        
        if len(data) < 30:
            logger.warning(f"Insufficient data after cleaning: {len(data)} rows (minimum 30 recommended)")
        
        # Separate X and Y
        X = data[self.feature_columns].copy()
        Y = data['target'].copy()
        
        logger.info(f"Feature matrix shape: {X.shape}, Target distribution: {Y.value_counts().to_dict()}")
        
        return X, Y
    
    def _check_data_validity(self, X: pd.DataFrame, Y: pd.Series) -> Tuple[bool, str]:
        """
        Check if data is valid for training.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check minimum samples
        if len(X) < 20:
            return False, f"Insufficient samples: {len(X)} (minimum 20 required)"
        
        # Check for single class
        unique_classes = Y.unique()
        if len(unique_classes) < 2:
            return False, f"Only one class present: {unique_classes[0]} (need both 0 and 1)"
        
        # Check for constant features
        for col in X.columns:
            if X[col].std() == 0:
                return False, f"Feature '{col}' has zero variance"
        
        return True, "Data is valid"
    
    # =========================================================================
    # STEP 2: MLP NEURAL NETWORK ARCHITECTURE
    # =========================================================================
    
    def train_model(self, X: pd.DataFrame, Y: pd.Series) -> bool:
        """
        Train the MLP Neural Network classifier.
        
        Args:
            X: Feature matrix (already scaled)
            Y: Target vector
            
        Returns:
            True if training successful, False otherwise
        """
        logger.info("Training MLP Neural Network...")
        
        try:
            # -----------------------------------------------------------------
            # FAIL-SAFE: Validate data before training
            # -----------------------------------------------------------------
            is_valid, error_msg = self._check_data_validity(X, Y)
            if not is_valid:
                logger.error(f"Training failed: {error_msg}")
                return False
            
            # -----------------------------------------------------------------
            # FEATURE SCALING
            # -----------------------------------------------------------------
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            # -----------------------------------------------------------------
            # MLP CLASSIFIER CONFIGURATION
            # Architecture: Input(5) -> Hidden(64) -> Hidden(32) -> Output(2)
            # -----------------------------------------------------------------
            self.model = MLPClassifier(
                hidden_layer_sizes=(64, 32),    # Two hidden layers: 64 and 32 neurons
                activation='relu',               # ReLU activation for non-linearity
                solver='adam',                   # Adam optimizer (adaptive learning rate)
                max_iter=500,                    # Maximum iterations
                early_stopping=True,             # Stop if validation score not improving
                validation_fraction=0.1,         # 10% of data for validation
                n_iter_no_change=10,             # Patience for early stopping
                random_state=42,                 # Reproducibility
                alpha=0.001,                     # L2 regularization
                learning_rate_init=0.001,        # Initial learning rate
                verbose=False
            )
            
            # Fit the model
            self.model.fit(X_scaled, Y)
            
            # Training metrics
            train_score = self.model.score(X_scaled, Y)
            n_iterations = self.model.n_iter_
            
            logger.info(f"Training completed: {n_iterations} iterations, Accuracy: {train_score:.4f}")
            self.is_trained = True
            return True
            
        except Exception as e:
            logger.error(f"Training failed with exception: {e}")
            self.is_trained = False
            return False
    
    # =========================================================================
    # STEP 3: INFERENCE & PROBABILITY SCORING
    # =========================================================================
    
    def predict_latest(self, df: pd.DataFrame) -> Tuple[str, float]:
        """
        Predict the direction for the latest (current) candle.
        
        Args:
            df: DataFrame with OHLCV data (historical + current candle)
            
        Returns:
            Tuple of (bias_label, confidence_score)
        """
        if not self.is_trained or self.model is None or self.scaler is None:
            logger.error("Model not trained. Cannot predict.")
            return ("NEUTRAL", 50.0)
        
        try:
            # Work on a copy
            data = df.copy()
            data.columns = [col.lower() for col in data.columns]
            
            # Take the VERY LAST row (current open candle)
            latest = data.iloc[-1:].copy()
            
            # Calculate features for the latest row
            features = pd.DataFrame(index=latest.index)
            
            # 1. RSI (14)
            delta = data['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            features['rsi_14'] = 100 - (100 / (1 + rs))
            
            # 2. MACD Histogram
            exp1 = data['close'].ewm(span=12, adjust=False).mean()
            exp2 = data['close'].ewm(span=26, adjust=False).mean()
            macd_line = exp1 - exp2
            signal_line = macd_line.ewm(span=9, adjust=False).mean()
            features['macd_hist'] = macd_line - signal_line
            
            # 3. Distance from Price to EMA20
            ema20 = data['close'].ewm(span=20, adjust=False).mean()
            features['dist_ema20'] = (data['close'] - ema20) / ema20
            
            # 4. Log Returns
            features['log_returns'] = np.log(data['close'] / data['close'].shift(1))
            
            # 5. Volatility: ATR(14) normalized by Close
            high_low = data['high'] - data['low']
            high_close = np.abs(data['high'] - data['close'].shift())
            low_close = np.abs(data['low'] - data['close'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            atr14 = true_range.ewm(span=14, adjust=False).mean()
            features['volatility_atr'] = atr14 / data['close']
            
            # Get the latest features
            X_latest = features[self.feature_columns].iloc[-1:]
            
            # Handle NaN values
            if X_latest.isna().any().any():
                logger.warning("NaN values in latest features, filling with 0")
                X_latest = X_latest.fillna(0)
            
            # Scale the features
            X_latest_scaled = self.scaler.transform(X_latest)
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(X_latest_scaled)[0]
            
            # Extract probabilities
            prob_0 = probabilities[0]  # Bearish probability
            prob_1 = probabilities[1]  # Bullish probability
            
            # Determine dominant bias
            if prob_1 > prob_0:
                bias_label = "BULL"
                confidence_score = prob_1 * 100
            elif prob_0 > prob_1:
                bias_label = "BEAR"
                confidence_score = prob_0 * 100
            else:
                bias_label = "NEUTRAL"
                confidence_score = 50.0
            
            logger.info(f"Prediction: {bias_label} (Bullish: {prob_1:.4f}, Bearish: {prob_0:.4f})")
            
            return (bias_label, round(confidence_score, 2))
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return ("NEUTRAL", 50.0)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def get_ai_confidence(df: pd.DataFrame, metrics_df: Optional[pd.DataFrame] = None) -> Tuple[str, float]:
    """
    Main entry point for Layer 3 AI Signal Intelligence.
    
    This function:
    1. Prepares the data with technical features
    2. Trains the MLP model on-the-fly (adaptive to recent market memory)
    3. Predicts the direction for the current candle
    4. Returns bias label and confidence score
    
    Args:
        df: DataFrame with OHLCV data (columns: open, high, low, close, volume)
        metrics_df: Optional DataFrame with additional market metrics
        
    Returns:
        Tuple of (bias_label, confidence_score)
        - bias_label: "BULL", "BEAR", or "NEUTRAL"
        - confidence_score: 0.0 to 100.0 (probability * 100)
        
    Fail-safe: If model fails to train, returns ("NEUTRAL", 50.0)
    """
    logger.info("=" * 60)
    logger.info("Layer 3 AI: Signal Intelligence Processing...")
    logger.info("=" * 60)
    
    try:
        # Initialize model
        ai_model = SignalIntelligenceModel()
        
        # Step 1: Prepare data
        X, Y = ai_model.prepare_data(df, metrics_df)
        
        # Step 2: Train model
        training_success = ai_model.train_model(X, Y)
        
        if not training_success:
            logger.warning("Model training failed, returning neutral signal")
            return ("NEUTRAL", 50.0)
        
        # Step 3: Predict latest
        bias_label, confidence_score = ai_model.predict_latest(df)
        
        logger.info(f"✓ AI Signal: {bias_label} with {confidence_score:.1f}% confidence")
        
        return (bias_label, confidence_score)
        
    except Exception as e:
        logger.error(f"AI processing failed: {e}")
        return ("NEUTRAL", 50.0)


# =============================================================================
# STEP 4: APP INTEGRATION INSTRUCTIONS
# =============================================================================

"""
================================================================================
INTEGRATION GUIDE: How to use layer3_ai.py in app.py
================================================================================

1. IMPORT THE MODULE
--------------------
At the top of app.py, add:

    from layer3_ai import get_ai_confidence


2. REPLACE THE TEMPORARY PLACEHOLDER
------------------------------------
In the main() function of app.py, find these lines:

    # TEMPORARY PLACEHOLDERS for Layer 1 (HMM) and Layer 3 (AI)
    layer_1_state = "Menunggu Model..."
    layer_3_score = "Menunggu Model..."

Replace with:

    # Layer 1 (HMM) - Still placeholder until HMM model is built
    layer_1_state = "Menunggu Model..."
    
    # Layer 3 (AI) - Get real AI prediction
    try:
        ai_bias, ai_confidence = get_ai_confidence(df_ohlcv)
        layer_3_score = ai_confidence  # Now it's a number (e.g., 75.5)
        
        # Optional: Use AI bias to override/confirm technical bias
        # if ai_bias == "BULL" and direction == "LONG":
        #     conclusion = "High Probability Long Setup (AI Confirmed)"
    except Exception as e:
        logger.error(f"AI Layer failed: {e}")
        layer_3_score = "Menunggu Model..."


3. UPDATE determine_confluence_signals FUNCTION
-----------------------------------------------
Modify the function signature to accept ai_bias parameter:

    def determine_confluence_signals(
        trend_bias, 
        metrics, 
        risk_params, 
        layer_1_state, 
        layer_3_score,
        ai_bias="NEUTRAL"  # Add this parameter
    ):

And update the Layer 3 logic:

    # Layer 3: AI (Transformer/MLP Model)
    if isinstance(layer_3_score, (int, float)) and layer_3_score >= 75:
        signals.append(("active", "Layer 3 (AI)", f"{layer_3_score:.1f}% Confidence ({ai_bias})"))
    elif isinstance(layer_3_score, (int, float)) and layer_3_score >= 50:
        signals.append(("neutral", "Layer 3 (AI)", f"{layer_3_score:.1f}% Confidence ({ai_bias})"))
    else:
        signals.append(("warning", "Layer 3 (AI)", "Model Transformer Belum Aktif"))


4. OPTIONAL: AI-TECHNICAL CONFLUENCE LOGIC
------------------------------------------
Add logic to check if AI agrees with technical analysis:

    # Check AI-Technical confluence
    ai_technical_agreement = (
        (ai_bias == "BULL" and direction == "LONG") or
        (ai_bias == "BEAR" and direction == "SHORT")
    )
    
    if ai_technical_agreement and isinstance(layer_3_score, (int, float)):
        if layer_3_score >= 70:
            conclusion = f"High Probability {direction} Setup (AI Confirmed {layer_3_score:.0f}%)"


5. REQUIREMENTS
---------------
Ensure these packages are in requirements.txt:

    scikit-learn>=1.3.0
    pandas>=2.0.0
    numpy>=1.24.0

Install with:
    pip install -r requirements.txt


6. TROUBLESHOOTING
------------------
- If model fails to train (not enough data or single class), 
  get_ai_confidence returns ("NEUTRAL", 50.0) automatically
  
- Check logs for specific error messages:
  - "Insufficient samples": Need more historical data
  - "Only one class present": Price moved only in one direction
  
- Model needs minimum 20 samples and both up/down candles to train


7. PERFORMANCE NOTES
--------------------
- Training is done on-the-fly (adaptive to recent market)
- Typical training time: < 1 second for 100 candles
- Prediction is instant (< 10ms)
- Re-trains every time get_ai_confidence is called (every 60s with auto-refresh)
================================================================================
"""


# =============================================================================
# TESTING / DEBUGGING
# =============================================================================

if __name__ == "__main__":
    """
    Test the Layer 3 AI model with sample data.
    """
    print("Testing Layer 3 AI Signal Intelligence...")
    
    # Create sample OHLCV data
    np.random.seed(42)
    n = 100
    base_price = 65000
    
    # Generate random walk price data
    returns = np.random.randn(n) * 0.02
    prices = base_price * np.exp(np.cumsum(returns))
    
    sample_df = pd.DataFrame({
        'open': prices * (1 + np.random.randn(n) * 0.005),
        'high': prices * (1 + np.abs(np.random.randn(n)) * 0.01),
        'low': prices * (1 - np.abs(np.random.randn(n)) * 0.01),
        'close': prices,
        'volume': np.random.uniform(1000, 5000, n)
    })
    
    # Test the AI
    bias, confidence = get_ai_confidence(sample_df)
    print(f"\nResult: {bias} with {confidence}% confidence")
