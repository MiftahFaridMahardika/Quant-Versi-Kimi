#!/usr/bin/env python
"""Clean test for Gemini AI - warnings suppressed."""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Python version.*")
warnings.filterwarnings("ignore", message=".*end of life.*")

from gemini_agent import get_gemini_synthesis, format_market_state
import json

print("=" * 60)
print("Gemini AI Test (Clean Output)")
print("=" * 60)

# Check API key
import os
if not os.getenv("GEMINI_API_KEY"):
    print("\n❌ GEMINI_API_KEY not set in .env file!")
    exit(1)

print("✅ API Key found")

# Test data
test_state = format_market_state(
    layer1_hmm_state="Low Volatility Bullish",
    layer2_trend_bias="BULLISH",
    layer2_ema_structure="EMA20 di atas EMA50",
    layer2_momentum="Kuat (Bullish)",
    layer3_ai_bias="BULL",
    layer3_ai_confidence=78.5,
    layer4_atr=1250.50,
    layer4_volatility="Rendah",
    layer4_funding_rate=0.00004465,
    layer4_open_interest=18500000000,
    layer4_obi=0.1096,
    current_price=68989.44,
    entry_zone="$68,980 - $69,200",
    stop_loss=67450.00,
    take_profit_1=71500.00,
    take_profit_2=73200.00
)

print("\n📊 Market State:")
print(f"  Price: ${test_state['current_price']:,.2f}")
print(f"  Trend: {test_state['layer2_trend_bias']}")
print(f"  AI Confidence: {test_state['layer3_ai_confidence']}%")

print("\n🧠 Requesting Gemini Analysis...")
result = get_gemini_synthesis(test_state)

print(f"\n✅ Result:")
print(f"  Verdict: {result['verdict']}")
print(f"  Score: {result['confluence_score']}/100")
print(f"\n  Rationale:")
for line in result['rationale'].split('\n'):
    print(f"    {line}")
