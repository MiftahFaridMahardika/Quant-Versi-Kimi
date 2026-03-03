"""
Lazarus-BTC Signal Intelligence Platform
A professional quant-style terminal dashboard for Bitcoin market analysis.
Arkham Intelligence Style Redesign - Live Data Integration

Author: Senior Python Quant Developer
Stack: Streamlit, pandas, numpy, duckdb
Version: 2.1 (Live Data Pipeline Integration)
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta

# =============================================================================
# STEP 0: IMPORT DATA ENGINE (LIVE DATA) & AI LAYERS
# =============================================================================
import os
import warnings
from dotenv import load_dotenv

# Suppress Python version warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Python version.*")

# Load environment variables from .env file
load_dotenv()

from data_engine import get_latest_market_data
from layer3_ai import get_ai_confidence
from gemini_agent import get_gemini_synthesis, format_market_state

# Check for Gemini API Key
GEMINI_AVAILABLE = bool(os.environ.get("GEMINI_API_KEY"))

# =============================================================================
# STEP 1: STREAMLIT PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Lazarus-BTC | Signal Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =============================================================================
# STEP 2: TECHNICAL INDICATORS (Pure Pandas Implementation)
# =============================================================================

def calculate_ema(series, span):
    """
    Calculate Exponential Moving Average using pandas ewm.
    """
    return series.ewm(span=span, adjust=False).mean()


def calculate_atr(df, period=14):
    """
    Calculate Average True Range (ATR) using pure pandas.
    """
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    atr = true_range.ewm(span=period, adjust=False).mean()
    
    return atr


# =============================================================================
# STEP 3: LAYER 2 & 4 ENGINE (TECHNICALS & RISK)
# =============================================================================

def calculate_signals_and_risk(df):
    """
    Calculate Layer 2 technical signals and Layer 4 risk parameters.
    
    Returns:
        dict: Complete technical and risk analysis
    """
    df_copy = df.copy()
    
    # Ensure we have the required columns
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in required_cols:
        if col not in df_copy.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")
    
    # Layer 2: Technical Indicators
    df_copy['EMA_20'] = calculate_ema(df_copy['close'], span=20)
    df_copy['EMA_50'] = calculate_ema(df_copy['close'], span=50)
    df_copy['ATR_14'] = calculate_atr(df_copy, period=14)
    
    # Current and previous values
    current = df_copy.iloc[-1]
    previous = df_copy.iloc[-2] if len(df_copy) > 1 else current
    
    current_price = current['close']
    current_ema20 = current['EMA_20']
    current_ema50 = current['EMA_50']
    current_atr = current['ATR_14']
    
    prev_ema20 = previous['EMA_20']
    prev_ema50 = previous['EMA_50']
    
    # Trend Bias Determination
    ema20_below_ema50 = current_ema20 < current_ema50
    price_below_ema20 = current_price < current_ema20
    price_above_ema20 = current_price > current_ema20
    
    if ema20_below_ema50 and price_below_ema20:
        trend_bias = "BEARISH"
        trend_bias_id = "turun (bearish)"
        direction = "SHORT"
    elif not ema20_below_ema50 and price_above_ema20:
        trend_bias = "BULLISH"
        trend_bias_id = "naik (bullish)"
        direction = "LONG"
    else:
        trend_bias = "NEUTRAL"
        trend_bias_id = "sideways (netral)"
        direction = "WAIT"
    
    # Momentum Analysis
    price_ema20_diff = abs(current_price - current_ema20) / current_ema20 * 100
    
    if trend_bias == "BEARISH":
        momentum_desc = "Kuat (Bearish)" if price_below_ema20 and price_ema20_diff > 0.5 else "Lemah"
    elif trend_bias == "BULLISH":
        momentum_desc = "Kuat (Bullish)" if price_above_ema20 and price_ema20_diff > 0.5 else "Lemah"
    else:
        momentum_desc = "Sideways"
    
    ema_structure = "EMA20 di bawah EMA50" if ema20_below_ema50 else "EMA20 di atas EMA50"
    
    # Layer 4: Risk Parameters
    
    # Entry Zone: Current Price +/- (0.2 * ATR)
    entry_buffer = 0.2 * current_atr
    if trend_bias == "BEARISH":
        entry_zone_start = current_price
        entry_zone_end = current_price - entry_buffer
    elif trend_bias == "BULLISH":
        entry_zone_start = current_price
        entry_zone_end = current_price + entry_buffer
    else:
        entry_zone_start = current_price - entry_buffer
        entry_zone_end = current_price + entry_buffer
    
    # Stop Loss: 1.5 * ATR from entry
    sl_distance = 1.5 * current_atr
    if trend_bias == "BEARISH":
        sl_price = current_price + sl_distance
    elif trend_bias == "BULLISH":
        sl_price = current_price - sl_distance
    else:
        sl_price = current_price - sl_distance
    
    # Take Profits with R:R ratios
    # Risk = |Entry - SL|, Reward 1 = 1.5x Risk, Reward 2 = 2.5x Risk
    risk_distance = abs(current_price - sl_price)
    tp1_distance = risk_distance * 1.5
    tp2_distance = risk_distance * 2.5
    
    if trend_bias == "BEARISH":
        tp1_price = current_price - tp1_distance
        tp2_price = current_price - tp2_distance
    else:
        tp1_price = current_price + tp1_distance
        tp2_price = current_price + tp2_distance
    
    # Dynamic Leverage: 2x - 7x based on volatility (ATR)
    volatility_normalized = min(current_atr / current_price * 100, 5.0)  # Cap at 5%
    if volatility_normalized < 1.0:
        leverage = np.random.randint(5, 8)  # Low vol = high leverage
    elif volatility_normalized < 2.5:
        leverage = np.random.randint(3, 6)
    else:
        leverage = np.random.randint(2, 4)  # High vol = low leverage
    
    return {
        # Current values
        'current_price': current_price,
        'current_ema20': current_ema20,
        'current_ema50': current_ema50,
        'current_atr': current_atr,
        
        # Previous values
        'prev_ema20': prev_ema20,
        'prev_ema50': prev_ema50,
        
        # Trend analysis
        'trend_bias': trend_bias,
        'trend_bias_id': trend_bias_id,
        'direction': direction,
        'momentum_desc': momentum_desc,
        'ema_structure': ema_structure,
        'ema20_below_ema50': ema20_below_ema50,
        
        # Risk parameters (Layer 4)
        'entry_zone_start': entry_zone_start,
        'entry_zone_end': entry_zone_end,
        'sl_price': sl_price,
        'tp1_price': tp1_price,
        'tp2_price': tp2_price,
        'leverage': leverage,
        'risk_distance': risk_distance,
        'volatility_level': "Tinggi" if current_atr / current_price > 0.02 else "Rendah",
    }


# =============================================================================
# STEP 4: HELPER FUNCTIONS
# =============================================================================

def get_sentiment_label(score):
    """Convert sentiment score to label."""
    if score <= 20:
        return "Extreme Fear"
    elif score <= 40:
        return "Fear"
    elif score <= 60:
        return "Neutral"
    elif score <= 80:
        return "Greed"
    else:
        return "Extreme Greed"


def get_funding_pressure(funding_rate):
    """Determine funding rate pressure description."""
    abs_rate = abs(funding_rate)
    if abs_rate < 0.00005:
        return "kecil"
    elif abs_rate < 0.0001:
        return "sedang"
    else:
        return "besar"


def get_oi_direction(oi_change):
    """Get OI direction in Indonesian."""
    return "naik" if oi_change > 0 else "turun" if oi_change < 0 else "stabil"


def format_currency(value):
    """Format value as currency."""
    return f"${value:,.2f}"


def format_number(value):
    """Format number with separators."""
    return f"{value:,.0f}"


def format_percentage(value):
    """Format percentage with sign."""
    return f"{value:+.2f}%"


def determine_confluence_signals(trend_bias, metrics, risk_params, layer_1_state, layer_3_score, layer_3_bias="NEUTRAL"):
    """
    Determine confluence signals for each layer.
    Returns list of tuples: (status, layer_name, description)
    
    Args:
        trend_bias: Current trend bias (BULLISH/BEARISH/NEUTRAL)
        metrics: Dictionary with market metrics
        risk_params: Dictionary with risk parameters
        layer_1_state: Layer 1 HMM state (temporary placeholder)
        layer_3_score: Layer 3 AI score (number or placeholder string)
        layer_3_bias: Layer 3 AI bias ("BULL", "BEAR", or "NEUTRAL")
    """
    volatility = risk_params['volatility_level']
    signals = []
    
    # Layer 1: Regime (HMM Model - Temporary Placeholder)
    if layer_1_state == "Menunggu Model...":
        signals.append(("neutral", "Layer 1 (Regime)", "Model HMM Belum Aktif"))
    elif "Bullish" in layer_1_state and trend_bias == "BULLISH":
        signals.append(("active", "Layer 1 (Regime)", layer_1_state))
    elif "Bearish" in layer_1_state and trend_bias == "BEARISH":
        signals.append(("active", "Layer 1 (Regime)", layer_1_state))
    else:
        signals.append(("neutral", "Layer 1 (Regime)", layer_1_state))
    
    # Layer 2: Technical
    if trend_bias in ["BULLISH", "BEARISH"]:
        signals.append(("active", "Layer 2 (Technical)", f"Struktur {trend_bias.title()} Terkonfirmasi"))
    else:
        signals.append(("neutral", "Layer 2 (Technical)", "Struktur Belum Jelas"))
    
    # Layer 3: AI (MLP Neural Network)
    if layer_3_score == "Menunggu Model...":
        signals.append(("neutral", "Layer 3 (AI)", "Model AI Belum Aktif"))
    elif isinstance(layer_3_score, (int, float)) and layer_3_score >= 75:
        signals.append(("active", "Layer 3 (AI)", f"{layer_3_score:.1f}% Confidence ({layer_3_bias})"))
    elif isinstance(layer_3_score, (int, float)) and layer_3_score >= 50:
        signals.append(("neutral", "Layer 3 (AI)", f"{layer_3_score:.1f}% Confidence ({layer_3_bias})"))
    else:
        signals.append(("warning", "Layer 3 (AI)", f"{layer_3_score:.1f}% Confidence ({layer_3_bias})"))
    
    # Layer 4: Risk
    if volatility == "Rendah" or risk_params['current_atr'] / risk_params['current_price'] < 0.03:
        signals.append(("active", "Layer 4 (Risk)", f"Volatilitas {volatility}, SL Aman"))
    else:
        signals.append(("neutral", "Layer 4 (Risk)", f"Volatilitas {volatility}, Perhatikan Sizing"))
    
    return signals


def generate_conclusion(trend_bias, signals):
    """Generate conclusion summary based on signals."""
    active_count = sum(1 for s in signals if s[0] == "active")
    
    if trend_bias == "BEARISH" and active_count >= 3:
        return "High Probability Short Setup"
    elif trend_bias == "BULLISH" and active_count >= 3:
        return "High Probability Long Setup"
    elif active_count >= 2:
        return "Moderate Probability Setup"
    else:
        return "Low Probability Setup"


def get_probability_badge_class(probability):
    """Get badge class for probability."""
    if "High" in probability:
        return "badge-green"
    elif "Moderate" in probability:
        return "badge-yellow"
    else:
        return "badge-red"


# =============================================================================
# STEP 5: ARKHAM STYLE CSS
# =============================================================================

def get_arkham_css():
    """Return Arkham Intelligence style CSS."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    :root {
        --arkham-bg: #0a0b0d;
        --arkham-card: #111318;
        --arkham-border: #1e2128;
        --arkham-cyan: #00d4aa;
        --arkham-blue: #00b4d8;
        --arkham-green: #22c55e;
        --arkham-red: #ef4444;
        --arkham-yellow: #f59e0b;
        --arkham-text: #f8fafc;
        --arkham-muted: #94a3b8;
    }
    
    .stApp {
        background-color: var(--arkham-bg);
        font-family: 'Inter', system-ui, sans-serif;
    }
    
    /* Header Styles */
    .arkham-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 0;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid var(--arkham-border);
    }
    
    .arkham-logo {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    
    .arkham-logo-icon {
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #00d4aa, #00b4d8);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
    }
    
    .arkham-logo-text {
        display: flex;
        flex-direction: column;
    }
    
    .arkham-logo-title {
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    
    .arkham-logo-title .gradient {
        background: linear-gradient(135deg, #00d4aa, #00b4d8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .arkham-logo-title .suffix {
        color: #94a3b8;
    }
    
    .arkham-logo-subtitle {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .arkham-header-badges {
        display: flex;
        gap: 0.5rem;
    }
    
    /* Card Styles */
    .card-arkham {
        background: #111318;
        border: 1px solid #1e2128;
        border-radius: 8px;
        padding: 1rem;
        transition: border-color 0.2s ease;
    }
    
    .card-arkham:hover {
        border-color: #2a2e36;
    }
    
    .card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.75rem;
    }
    
    .card-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #64748b;
        font-weight: 600;
    }
    
    .card-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.25rem;
    }
    
    .card-value-large {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
    }
    
    /* Section Styles */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
        font-size: 0.875rem;
        font-weight: 600;
        color: #f8fafc;
    }
    
    .section-icon {
        width: 16px;
        height: 16px;
    }
    
    /* Badge Styles */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .badge-green {
        background: rgba(34, 197, 94, 0.1);
        border: 1px solid rgba(34, 197, 94, 0.2);
        color: #22c55e;
    }
    
    .badge-red {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.2);
        color: #ef4444;
    }
    
    .badge-yellow {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.2);
        color: #f59e0b;
    }
    
    .badge-cyan {
        background: rgba(0, 212, 170, 0.1);
        border: 1px solid rgba(0, 212, 170, 0.2);
        color: #00d4aa;
    }
    
    .badge-blue {
        background: rgba(0, 180, 216, 0.1);
        border: 1px solid rgba(0, 180, 216, 0.2);
        color: #00b4d8;
    }
    
    .badge-gray {
        background: rgba(148, 163, 184, 0.1);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #94a3b8;
    }
    
    /* Status Dot */
    .status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }
    
    .dot-green { background-color: #22c55e; }
    .dot-red { background-color: #ef4444; }
    .dot-yellow { background-color: #f59e0b; }
    .dot-gray { background-color: #64748b; }
    
    /* List Item */
    .list-item {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #1e2128;
    }
    
    .list-item:last-child {
        border-bottom: none;
    }
    
    .list-label {
        color: #94a3b8;
        font-size: 0.8rem;
    }
    
    .list-value {
        margin-left: auto;
        font-size: 0.8rem;
        color: #f8fafc;
        font-weight: 500;
    }
    
    /* Info Box */
    .info-box {
        background: rgba(34, 197, 94, 0.05);
        border: 1px solid rgba(34, 197, 94, 0.2);
        border-radius: 6px;
        padding: 0.75rem;
        margin-top: 0.5rem;
    }
    
    .info-box-title {
        font-size: 0.75rem;
        font-weight: 600;
        color: #22c55e;
        margin-bottom: 0.5rem;
    }
    
    .info-box-cyan {
        background: rgba(0, 212, 170, 0.05);
        border: 1px solid rgba(0, 212, 170, 0.2);
    }
    
    .info-box-cyan .info-box-title {
        color: #00d4aa;
    }
    
    /* Layer Card */
    .layer-card {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.75rem;
        background: #111318;
        border: 1px solid #1e2128;
        border-radius: 6px;
    }
    
    .layer-icon {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    
    .layer-content {
        flex: 1;
        min-width: 0;
    }
    
    .layer-name {
        font-size: 0.75rem;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.125rem;
    }
    
    .layer-desc {
        font-size: 0.7rem;
        color: #64748b;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    
    /* Separator */
    .separator {
        height: 1px;
        background: #1e2128;
        margin: 1rem 0;
    }
    
    /* Footer */
    .arkham-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 0;
        margin-top: 1.5rem;
        border-top: 1px solid #1e2128;
        font-size: 0.7rem;
        color: #64748b;
    }
    
    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa, #00b4d8) !important;
        color: #0a0b0d !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.875rem !important;
        transition: all 0.2s ease !important;
    }
    
    .stButton > button:hover {
        opacity: 0.9;
        box-shadow: 0 0 20px rgba(0, 212, 170, 0.3) !important;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Responsive */
    @media (max-width: 768px) {
        .arkham-header {
            flex-direction: column;
            gap: 1rem;
            align-items: flex-start;
        }
    }
    </style>
    """


# =============================================================================
# STEP 6: UI COMPONENT RENDERERS
# =============================================================================

def render_header():
    """Render Arkham-style header."""
    return '''<div class="arkham-header">
<div class="arkham-logo">
<div class="arkham-logo-icon">📊</div>
<div class="arkham-logo-text">
<div class="arkham-logo-title">
<span class="gradient">LAZARUS</span><span class="suffix">-BTC</span>
</div>
<div class="arkham-logo-subtitle">Signal Intelligence Platform</div>
</div>
</div>
<div class="arkham-header-badges">
<span class="badge badge-cyan">Layer 2-4 Engine</span>
<span class="badge badge-gray">v2.0</span>
</div>
</div>'''


def render_market_snapshot(price, ema20, ema50, atr, ema20_prev, ema50_prev, mcap_change, funding_rate, oi_change, order_book_imbalance):
    """Render Market Snapshot section."""
    price_change = ((price - ema20) / ema20) * 100
    price_change_class = "badge-green" if price_change >= 0 else "badge-red"
    price_change_sign = "+" if price_change >= 0 else ""
    
    funding_class = "badge-green" if abs(funding_rate) < 0.00005 else "badge-yellow" if abs(funding_rate) < 0.0001 else "badge-red"
    oi_class = "badge-green" if oi_change > 0 else "badge-yellow" if oi_change < 0 else "badge-gray"
    mcap_class = "badge-green" if mcap_change >= 0 else "badge-red"
    
    obi_class = "badge-green" if order_book_imbalance > 0.1 else "badge-red" if order_book_imbalance < -0.1 else "badge-yellow"
    obi_str = f"{order_book_imbalance:+.4f}"
    
    return f'''<div style="margin-bottom: 1.5rem;">
<div class="section-header">
<span>🌍</span>
<span>Market Snapshot</span>
<span class="badge badge-gray">LIVE DATA</span>
</div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.75rem; margin-bottom: 0.75rem;">
<div class="card-arkham">
<div class="card-header">
<span class="card-label">Price</span>
<span>📈</span>
</div>
<div class="card-value-large">{format_currency(price)}</div>
<span class="badge {price_change_class}" style="margin-top: 0.5rem;">{price_change_sign}{price_change:.2f}%</span>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">EMA20</span>
<span>📊</span>
</div>
<div class="card-value">{format_currency(ema20)}</div>
<div style="font-size: 0.7rem; color: #64748b; margin-top: 0.25rem;">Prev: {format_currency(ema20_prev)}</div>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">EMA50</span>
<span style="color: #00b4d8;">📊</span>
</div>
<div class="card-value">{format_currency(ema50)}</div>
<div style="font-size: 0.7rem; color: #64748b; margin-top: 0.25rem;">Prev: {format_currency(ema50_prev)}</div>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">ATR14</span>
<span style="color: #f59e0b;">⚡</span>
</div>
<div class="card-value">{format_currency(atr)}</div>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.75rem;">
<div class="card-arkham">
<div class="card-header">
<span class="card-label">Global MCAP 24h</span>
<span class="badge {mcap_class}">{format_percentage(mcap_change)}</span>
</div>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">Funding Rate</span>
<span class="badge {funding_class}">{funding_rate:+.8f}</span>
</div>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">Open Interest</span>
<span class="badge {oi_class}">{oi_change:+,}</span>
</div>
</div>
<div class="card-arkham">
<div class="card-header">
<span class="card-label">OBI (L2)</span>
<span class="badge {obi_class}">{obi_str}</span>
</div>
</div>
</div>
</div>'''


def render_trend_analysis(trend_bias, ema_structure, momentum_desc, oi_change, funding_pressure, funding_rate, gemini_rationale=""):
    """Render Trend Analysis section with Gemini AI rationale."""
    trend_class = "badge-green" if trend_bias == "BULLISH" else "badge-red" if trend_bias == "BEARISH" else "badge-yellow"
    
    ema_dot = "dot-green" if "atas" in ema_structure else "dot-red"
    momentum_dot = "dot-green" if "Kuat" in momentum_desc else "dot-yellow" if "Lemah" in momentum_desc else "dot-gray"
    oi_dot = "dot-yellow"
    funding_dot = "dot-green" if funding_pressure == "kecil" else "dot-yellow"
    
    oi_direction = "Turun" if oi_change < 0 else "Naik" if oi_change > 0 else "Stabil"
    
    # Format Gemini rationale for display (convert newlines to HTML breaks)
    rationale_html = gemini_rationale.replace(chr(10), "<br>") if gemini_rationale else "• Analysis pending..."
    
    return f'''<div style="margin-bottom: 1.5rem;">
<div class="section-header">
<span>📈</span>
<span>Trend Analysis</span>
<span class="badge {trend_class}">{trend_bias}</span>
</div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.75rem;">
<div class="card-arkham">
<div style="font-size: 0.75rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.5rem;">Key Indicators</div>
<div class="list-item">
<span class="status-dot {ema_dot}"></span>
<span class="list-label">EMA Structure</span>
<span class="list-value">{ema_structure}</span>
</div>
<div class="list-item">
<span class="status-dot {momentum_dot}"></span>
<span class="list-label">Momentum</span>
<span class="list-value">{momentum_desc}</span>
</div>
<div class="list-item">
<span class="status-dot {oi_dot}"></span>
<span class="list-label">Open Interest</span>
<span class="list-value">{oi_direction} {abs(oi_change):,.0f}</span>
</div>
<div class="list-item">
<span class="status-dot {funding_dot}"></span>
<span class="list-label">Funding Pressure</span>
<span class="list-value">{funding_pressure.title()}</span>
</div>
</div>
<div class="card-arkham">
<div style="font-size: 0.75rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.5rem;">Analysis Summary</div>
<div style="font-size: 0.8rem; color: #94a3b8; line-height: 1.5; margin-bottom: 0.75rem;">
Struktur EMA dan momentum saat ini cenderung mendukung arah <strong style="color: #f8fafc;">{trend_bias}</strong>. 
Konfirmasi tetap dibutuhkan di candle 4H berikutnya.
</div>
<div class="info-box">
<div class="info-box-title">🧠 Gemini AI Apex Analysis</div>
<div style="font-size: 0.75rem; color: #94a3b8; line-height: 1.6;">
{rationale_html}
</div>
</div>
</div>
</div>
</div>'''


def render_trade_plan(direction, entry_start, entry_end, sl_price, tp1_price, tp2_price, leverage):
    """Render Trade Plan & Execution section."""
    bias_class = "badge-green" if direction == "LONG" else "badge-red" if direction == "SHORT" else "badge-yellow"
    entry_zone = f"{format_currency(min(entry_start, entry_end))} - {format_currency(max(entry_start, entry_end))}"
    
    return f'''<div style="margin-bottom: 1.5rem;">
<div class="section-header">
<span>🎯</span>
<span>Trade Plan & Execution</span>
</div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.75rem;">
<div class="card-arkham">
<div class="list-item">
<span class="list-label">Pair/Aset</span>
<span class="list-value">BTC/USDT</span>
</div>
<div class="list-item">
<span class="list-label">Arah (Bias)</span>
<span class="badge {bias_class}">{direction}</span>
</div>
<div class="list-item">
<span class="list-label">Leverage</span>
<span class="list-value">{leverage}x</span>
</div>
<div class="list-item">
<span class="list-label">Position Size</span>
<span class="list-value">Max 5%</span>
</div>
</div>
<div class="card-arkham">
<div class="list-item">
<span class="list-label">Entry Zone</span>
<span style="color: #00d4aa; font-weight: 600; font-size: 0.8rem;">{entry_zone}</span>
</div>
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.75rem;">Limit Order</div>
<div class="list-item">
<span class="list-label">Stop Loss</span>
<span style="color: #ef4444; font-weight: 600; font-size: 0.8rem;">{format_currency(sl_price)}</span>
</div>
<div style="font-size: 0.7rem; color: #64748b;">Tutup jika candle 4H close melewati ini</div>
</div>
<div class="card-arkham">
<div class="list-item" style="border: none;">
<span class="list-label">Target Profit</span>
</div>
<div style="display: flex; flex-direction: column; gap: 0.5rem;">
<div style="background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.2); border-radius: 4px; padding: 0.5rem;">
<div style="font-size: 0.7rem; color: #22c55e; font-weight: 600;">TP1</div>
<div style="font-size: 1rem; font-weight: 700; color: #22c55e;">{format_currency(tp1_price)}</div>
</div>
<div style="background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.2); border-radius: 4px; padding: 0.5rem;">
<div style="font-size: 0.7rem; color: #22c55e; font-weight: 600;">TP2</div>
<div style="font-size: 1rem; font-weight: 700; color: #22c55e;">{format_currency(tp2_price)}</div>
</div>
</div>
</div>
</div>
</div>'''


def render_confluence_summary(signals, conclusion, last_updated, gemini_verdict="NEUTRAL", gemini_score=50):
    """Render Confluence Summary section with Gemini AI Apex verdict."""
    signal_html = ""
    for status, layer, desc in signals:
        dot_class = "dot-green" if status == "active" else "dot-yellow" if status == "neutral" else "dot-red"
        signal_html += f'<div class="layer-card"><span class="layer-icon {dot_class}"></span><div class="layer-content"><div class="layer-name">{layer}</div><div class="layer-desc">{desc}</div></div></div>'
    
    prob_class = get_probability_badge_class(conclusion)
    prob_text = conclusion.split()[0] if conclusion else "Low"
    
    # Gemini verdict styling
    verdict_colors = {
        "STRONG BUY": ("badge-green", "#22c55e"),
        "WEAK BUY": ("badge-cyan", "#00d4aa"),
        "NEUTRAL": ("badge-yellow", "#f59e0b"),
        "WEAK SELL": ("badge-yellow", "#f59e0b"),
        "STRONG SELL": ("badge-red", "#ef4444")
    }
    gemini_badge_class, gemini_color = verdict_colors.get(gemini_verdict, ("badge-gray", "#94a3b8"))
    
    # Score bar width (percentage)
    score_width = min(100, max(0, int(gemini_score)))
    
    return f'''<div style="margin-bottom: 1rem;">
<div class="section-header">
<span>🛡️</span>
<span>Recommendation & Confluence Summary</span>
</div>
<div class="card-arkham">
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.5rem; margin-bottom: 1rem;">
{signal_html}
</div>
<div class="separator"></div>
<!-- Gemini AI Apex Verdict Section -->
<div style="background: rgba(0, 212, 170, 0.05); border: 1px solid rgba(0, 212, 170, 0.2); border-radius: 6px; padding: 0.75rem; margin-bottom: 1rem;">
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem;">
<div style="font-size: 0.75rem; font-weight: 600; color: #00d4aa;">🧠 Gemini AI Apex Verdict</div>
<span class="badge {gemini_badge_class}">{gemini_verdict}</span>
</div>
<div style="margin-bottom: 0.5rem;">
<div style="display: flex; justify-content: space-between; font-size: 0.7rem; color: #94a3b8; margin-bottom: 0.25rem;">
<span>Confluence Score</span>
<span>{gemini_score}/100</span>
</div>
<div style="background: #1e2128; border-radius: 4px; height: 8px; overflow: hidden;">
<div style="background: linear-gradient(90deg, {gemini_color}, {gemini_color}88); width: {score_width}%; height: 100%; border-radius: 4px; transition: width 0.5s ease;"></div>
</div>
</div>
</div>
<div class="separator"></div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.75rem;">
<div>
<div style="font-size: 0.75rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.5rem;">Kesimpulan Teknis</div>
<div style="font-size: 0.85rem; color: #f8fafc; margin-bottom: 0.5rem;">{conclusion}</div>
<span class="badge {prob_class}">{prob_text} Probability</span>
</div>
<div class="info-box info-box-cyan">
<div class="info-box-title">⏱️ Masa Berlaku</div>
<div style="font-size: 0.8rem; color: #94a3b8;">
Berlaku hingga candle 4H berikutnya close.<br>
Update otomatis tiap 4 jam.<br>
<span style="color: #00d4aa;">Last Updated: {last_updated}</span>
</div>
</div>
</div>
</div>
</div>'''


def render_footer(last_updated):
    """Render footer."""
    return f'''<div class="arkham-footer">
<span>© 2026 Lazarus-BTC</span>
<span>Last Updated: {last_updated} | Data Refresh: Every 60s | Live Pipeline</span>
<span>Lazarus-BTC Intelligence Engine</span>
</div>'''


# =============================================================================
# STEP 7: MAIN APPLICATION (LIVE DATA INTEGRATION)
# =============================================================================

def main():
    """Main application entry point with live data integration."""
    
    # Apply Arkham CSS
    st.markdown(get_arkham_css(), unsafe_allow_html=True)
    
    # Render Header
    st.markdown(render_header(), unsafe_allow_html=True)
    
    # Show Gemini AI status warning if not configured
    if not GEMINI_AVAILABLE:
        st.warning("🧠 **Gemini AI Apex Layer not activated.** Set `GEMINI_API_KEY` environment variable to enable advanced reasoning.")
    
    # =============================================================================
    # FETCH LIVE DATA FROM DATA ENGINE
    # =============================================================================
    df_ohlcv, dict_metrics = get_latest_market_data()
    
    # Safety check: ensure data is available
    if df_ohlcv is None or df_ohlcv.empty:
        st.warning("⚠️ Menunggu sinkronisasi data... Pastikan `data_engine.py` sedang berjalan di background.")
        st.info("""
        **Cara menjalankan Data Pipeline:**
        1. Buka terminal baru
        2. Aktifkan virtual environment: `source venv/bin/activate`
        3. Jalankan: `python data_engine.py`
        4. Tunggu hingga data tersinkronisasi (sekitar 30-60 detik)
        5. Refresh halaman ini
        """)
        st.stop()
    
    # =============================================================================
    # VARIABLE MAPPING & CALCULATION
    # =============================================================================
    
    # Pass real OHLCV data to calculate technical signals
    technicals = calculate_signals_and_risk(df_ohlcv)
    
    # Extract technical values
    current_price = technicals['current_price']
    current_ema20 = technicals['current_ema20']
    current_ema50 = technicals['current_ema50']
    current_atr = technicals['current_atr']
    prev_ema20 = technicals['prev_ema20']
    prev_ema50 = technicals['prev_ema50']
    trend_bias = technicals['trend_bias']
    direction = technicals['direction']
    ema_structure = technicals['ema_structure']
    momentum_desc = technicals['momentum_desc']
    entry_start = technicals['entry_zone_start']
    entry_end = technicals['entry_zone_end']
    sl_price = technicals['sl_price']
    tp1_price = technicals['tp1_price']
    tp2_price = technicals['tp2_price']
    leverage = technicals['leverage']
    
    # Extract real market metrics from data_engine
    funding_rate = dict_metrics.get('funding_rate', 0.0)
    open_interest = dict_metrics.get('open_interest', 0.0)
    global_mcap_change = dict_metrics.get('global_mcap_change', 0.0)
    order_book_imbalance = dict_metrics.get('order_book_imbalance', 0.0)
    
    # Calculate OI change (comparing to previous if available, else use 0)
    oi_change = 0  # Will be derived from data_engine stored values
    
    # Get funding pressure
    funding_pressure = get_funding_pressure(funding_rate)
    
    # Layer 1 (HMM) - Still placeholder until HMM model is built
    layer_1_state = "Menunggu Model..."
    
    # Layer 3 (AI) - Get real AI prediction
    try:
        ai_bias, ai_confidence = get_ai_confidence(df_ohlcv)
        layer_3_score = ai_confidence  # e.g., 75.5
        layer_3_bias = ai_bias         # "BULL" or "BEAR"
    except Exception as e:
        layer_3_score = "Menunggu Model..."
        layer_3_bias = "NEUTRAL"
    
    # Determine confluence signals
    signals = determine_confluence_signals(
        trend_bias, 
        dict_metrics, 
        technicals,
        layer_1_state,
        layer_3_score,
        layer_3_bias
    )
    conclusion = generate_conclusion(trend_bias, signals)
    
    # =============================================================================
    # APEX REASONING LAYER: GEMINI AI SYNTHESIS
    # =============================================================================
    # Pack all market data into state dictionary
    current_market_state_dict = format_market_state(
        layer1_hmm_state=layer_1_state,
        layer2_trend_bias=trend_bias,
        layer2_ema_structure=ema_structure,
        layer2_momentum=momentum_desc,
        layer3_ai_bias=layer_3_bias if isinstance(layer_3_bias, str) else "NEUTRAL",
        layer3_ai_confidence=layer_3_score if isinstance(layer_3_score, (int, float)) else 50.0,
        layer4_atr=current_atr,
        layer4_volatility=technicals['volatility_level'],
        layer4_funding_rate=funding_rate,
        layer4_open_interest=open_interest,
        layer4_obi=order_book_imbalance,
        current_price=current_price,
        entry_zone=f"{format_currency(min(entry_start, entry_end))} - {format_currency(max(entry_start, entry_end))}",
        stop_loss=sl_price,
        take_profit_1=tp1_price,
        take_profit_2=tp2_price
    )
    
    # Get Gemini AI Apex Analysis
    if GEMINI_AVAILABLE:
        try:
            gemini_analysis = get_gemini_synthesis(current_market_state_dict)
        except Exception as e:
            # Fallback if Gemini fails
            gemini_analysis = {
                "verdict": "NEUTRAL",
                "confluence_score": 50,
                "rationale": "• Gemini AI analysis error\n• Trading based on technical layers only\n• Exercise caution"
            }
    else:
        # Gemini not configured - use placeholder
        gemini_analysis = {
            "verdict": "NEUTRAL",
            "confluence_score": 50,
            "rationale": "• Gemini AI not configured\n• Set GEMINI_API_KEY to activate\n• Trading on technical layers only"
        }
    
    # Current timestamp
    last_updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # =============================================================================
    # RENDER UI SECTIONS
    # =============================================================================
    
    # Render Market Snapshot with real data (including OBI)
    st.markdown(render_market_snapshot(
        current_price, current_ema20, current_ema50, current_atr,
        prev_ema20, prev_ema50, global_mcap_change, funding_rate, oi_change,
        order_book_imbalance
    ), unsafe_allow_html=True)
    
    # Render Trend Analysis (with Gemini rationale)
    st.markdown(render_trend_analysis(
        trend_bias, ema_structure, momentum_desc, oi_change, funding_pressure, funding_rate,
        gemini_analysis.get('rationale', '')
    ), unsafe_allow_html=True)
    
    # Render Trade Plan
    st.markdown(render_trade_plan(
        direction, entry_start, entry_end, sl_price, tp1_price, tp2_price, leverage
    ), unsafe_allow_html=True)
    
    # Render Confluence Summary (with Gemini verdict)
    st.markdown(render_confluence_summary(
        signals, conclusion, last_updated,
        gemini_analysis.get('verdict', 'NEUTRAL'),
        gemini_analysis.get('confluence_score', 50)
    ), unsafe_allow_html=True)
    
    # Render Footer
    st.markdown(render_footer(last_updated), unsafe_allow_html=True)
    
    # =============================================================================
    # AUTO-REFRESH MECHANISM
    # =============================================================================
    # Sleep for 60 seconds then trigger rerun
    time.sleep(60)
    st.rerun()


if __name__ == "__main__":
    main()
