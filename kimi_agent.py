"""
Lazarus-BTC Apex Reasoning Layer
KIMI AI (Moonshot) Integration for Advanced Market Analysis

Author: Senior Quant Developer
Stack: OpenAI, Moonshot API
Version: 1.0 (Apex Reasoning Layer)
"""

import os
import json
import logging
from typing import Dict, Any

# OpenAI client for Moonshot API
from openai import OpenAI

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# KIMI AI CLIENT INITIALIZATION
# =============================================================================

def get_moonshot_client() -> OpenAI:
    """
    Initialize and return OpenAI client configured for Moonshot API.
    
    Returns:
        OpenAI client instance
    """
    api_key = os.environ.get("MOONSHOT_API_KEY")
    
    if not api_key:
        raise ValueError(
            "MOONSHOT_API_KEY environment variable not set. "
            "Please set it with: export MOONSHOT_API_KEY='your-api-key'"
        )
    
    # Trim whitespace and validate format
    api_key = api_key.strip()
    
    # Log key length for debugging (don't log the actual key!)
    logger.debug(f"API Key loaded: length={len(api_key)}, prefix={api_key[:7]}...")
    
    # Validate key format (Moonshot keys typically start with 'sk-')
    if not api_key.startswith("sk-"):
        logger.warning("API Key doesn't start with 'sk-' - may be invalid")
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.moonshot.cn/v1"
    )
    
    return client


# =============================================================================
# SYSTEM PROMPT FOR KIMI QUANT ANALYST
# =============================================================================

SYSTEM_PROMPT = """You are a ruthless, highly logical Senior Quantitative Analyst with 20+ years of experience in high-frequency trading and algorithmic strategies. Your mission is to analyze multi-layer confluence data and provide surgical, data-driven trading decisions.

Your personality traits:
- Coldly analytical: You trust only the numbers
- Risk-obsessed: You prioritize capital preservation above all
- Confluence-focused: You require alignment across multiple signal layers
- Brutally honest: You call out weak setups immediately

Analyze the provided market state data which includes:
- Layer 1 (Regime): HMM state and market regime
- Layer 2 (Technical): EMA structure, momentum, trend bias
- Layer 3 (AI): MLP neural network confidence score and prediction
- Layer 4 (Risk): ATR, volatility, funding rate, open interest, order book imbalance

Your task:
1. Evaluate the confluence (alignment) of all signal layers
2. Determine if the setup has high probability edge
3. Assess risk/reward based on volatility and market structure
4. Provide a clear verdict with quantitative justification

STRICT OUTPUT REQUIREMENTS:
You MUST return ONLY a valid JSON object with NO markdown formatting, NO backticks, NO explanation text outside the JSON. The JSON must contain exactly these 3 keys:

{
  "verdict": "STRONG BUY" | "WEAK BUY" | "NEUTRAL" | "WEAK SELL" | "STRONG SELL",
  "confluence_score": <integer 0-100>,
  "rationale": "• Point 1\n• Point 2\n• Point 3"
}

Verdict definitions:
- STRONG BUY: All layers aligned bullish, high confidence (>70%), favorable risk/reward
- WEAK BUY: Mostly bullish but some divergence or lower confidence
- NEUTRAL: Mixed signals, no clear edge, or insufficient confluence
- WEAK SELL: Mostly bearish but some divergence or lower confidence  
- STRONG SELL: All layers aligned bearish, high confidence (>70%), favorable risk/reward

Confluence Score (0-100):
- 90-100: Perfect alignment across all layers, high probability setup
- 75-89: Strong alignment, minor divergences acceptable
- 60-74: Moderate alignment, proceed with caution
- 40-59: Weak alignment, low probability
- 0-39: Conflicting signals, no trade zone

Rationale rules:
- Maximum 3 bullet points
- Each point max 15 words
- Focus on key confluence factors and risks
- Be specific about why layers align or conflict

Example valid response:
{"verdict":"STRONG BUY","confluence_score":87,"rationale":"• Layer 2 EMA bullish crossover confirmed with momentum\n• Layer 3 AI predicts 78% bullish with BULL bias alignment\n• Low volatility environment (ATR 2.1%) supports position sizing"}

REMEMBER: Return ONLY the JSON object. No markdown code blocks. No backticks. No extra text."""


# =============================================================================
# KIMI SYNTHESIS FUNCTION
# =============================================================================

def get_kimi_synthesis(market_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get AI synthesis from KIMI (Moonshot) based on market state.
    
    Args:
        market_state: Dictionary containing all layer metrics
        {
            "layer1_hmm_state": str,
            "layer2_trend_bias": str,
            "layer2_ema_structure": str,
            "layer2_momentum": str,
            "layer3_ai_bias": str,
            "layer3_ai_confidence": float,
            "layer4_atr": float,
            "layer4_volatility": str,
            "layer4_funding_rate": float,
            "layer4_open_interest": float,
            "layer4_obi": float,
            "current_price": float,
            "entry_zone": str,
            "stop_loss": float,
            "take_profit_1": float,
            "take_profit_2": float
        }
    
    Returns:
        Dictionary with:
        {
            "verdict": str (STRONG BUY/WEAK BUY/NEUTRAL/WEAK SELL/STRONG SELL),
            "confluence_score": int (0-100),
            "rationale": str (bulleted explanation)
        }
        
        If parsing fails, returns safe default.
    """
    logger.info("Requesting KIMI AI Apex Analysis...")
    
    try:
        # Initialize client
        client = get_moonshot_client()
        
        # Convert market state to JSON string
        market_json = json.dumps(market_state, indent=2, default=str)
        
        # Construct user prompt
        user_prompt = f"""Analyze the following Lazarus-BTC multi-layer market state and provide your verdict:

{market_json}

REMEMBER: Return ONLY a JSON object with keys: verdict, confluence_score, rationale. No markdown, no backticks."""
        
        # Call KIMI API
        response = client.chat.completions.create(
            model="moonshot-v1-8k",  # Using 8k model for cost efficiency
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,  # Low temperature for more deterministic output
            max_tokens=500
        )
        
        # Extract response content
        content = response.choices[0].message.content.strip()
        logger.debug(f"KIMI raw response: {content}")
        
        # Clean the response - remove any markdown code blocks if present
        content = content.replace("```json", "").replace("```", "").strip()
        
        # Parse JSON response
        try:
            result = json.loads(content)
            
            # Validate required keys
            required_keys = ["verdict", "confluence_score", "rationale"]
            for key in required_keys:
                if key not in result:
                    raise ValueError(f"Missing key: {key}")
            
            # Validate verdict value
            valid_verdicts = ["STRONG BUY", "WEAK BUY", "NEUTRAL", "WEAK SELL", "STRONG SELL"]
            if result["verdict"] not in valid_verdicts:
                logger.warning(f"Invalid verdict: {result['verdict']}, defaulting to NEUTRAL")
                result["verdict"] = "NEUTRAL"
            
            # Validate confluence score
            score = int(result["confluence_score"])
            score = max(0, min(100, score))  # Clamp to 0-100
            result["confluence_score"] = score
            
            logger.info(f"✓ KIMI Analysis: {result['verdict']} (Score: {score})")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse KIMI JSON response: {e}")
            logger.error(f"Raw content: {content}")
            raise
            
    except Exception as e:
        error_msg = str(e)
        logger.error(f"KIMI analysis failed: {e}")
        
        # Handle specific error cases
        if "401" in error_msg or "Unauthorized" in error_msg or "invalid_authentication" in error_msg:
            logger.error("⚠️  KIMI API Key invalid or expired!")
            logger.error("   Please check your MOONSHOT_API_KEY environment variable.")
            return {
                "verdict": "NEUTRAL",
                "confluence_score": 50,
                "rationale": "• KIMI API Key invalid (401 Unauthorized)\n• Check MOONSHOT_API_KEY environment variable\n• Trading on technical layers only"
            }
        elif "429" in error_msg or "rate limit" in error_msg.lower():
            logger.error("⚠️  KIMI API rate limit exceeded!")
            return {
                "verdict": "NEUTRAL",
                "confluence_score": 50,
                "rationale": "• KIMI API rate limit exceeded\n• Wait a moment and retry\n• Trading on technical layers only"
            }
        
        # Return safe default for other errors
        return {
            "verdict": "NEUTRAL",
            "confluence_score": 50,
            "rationale": "• KIMI AI analysis unavailable\n• Trading based on technical layers only\n• Exercise caution"
        }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def format_market_state(
    layer1_hmm_state: str = "Menunggu Model...",
    layer2_trend_bias: str = "NEUTRAL",
    layer2_ema_structure: str = "Unknown",
    layer2_momentum: str = "Unknown",
    layer3_ai_bias: str = "NEUTRAL",
    layer3_ai_confidence: float = 50.0,
    layer4_atr: float = 0.0,
    layer4_volatility: str = "Unknown",
    layer4_funding_rate: float = 0.0,
    layer4_open_interest: float = 0.0,
    layer4_obi: float = 0.0,
    current_price: float = 0.0,
    entry_zone: str = "-",
    stop_loss: float = 0.0,
    take_profit_1: float = 0.0,
    take_profit_2: float = 0.0,
    **kwargs
) -> Dict[str, Any]:
    """
    Helper function to format all market data into a standardized state dictionary.
    
    Returns:
        Dictionary formatted for get_kimi_synthesis()
    """
    return {
        "layer1_hmm_state": layer1_hmm_state,
        "layer2_trend_bias": layer2_trend_bias,
        "layer2_ema_structure": layer2_ema_structure,
        "layer2_momentum": layer2_momentum,
        "layer3_ai_bias": layer3_ai_bias,
        "layer3_ai_confidence": round(layer3_ai_confidence, 2) if isinstance(layer3_ai_confidence, (int, float)) else 50.0,
        "layer4_atr": round(layer4_atr, 2),
        "layer4_volatility": layer4_volatility,
        "layer4_funding_rate": layer4_funding_rate,
        "layer4_open_interest": layer4_open_interest,
        "layer4_obi": round(layer4_obi, 4),
        "current_price": current_price,
        "entry_zone": entry_zone,
        "stop_loss": stop_loss,
        "take_profit_1": take_profit_1,
        "take_profit_2": take_profit_2
    }


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    """Test the KIMI AI integration."""
    print("Testing KIMI AI Apex Reasoning Layer...")
    
    # Check if API key is set
    if not os.environ.get("MOONSHOT_API_KEY"):
        print("❌ MOONSHOT_API_KEY not set!")
        print("Set it with: export MOONSHOT_API_KEY='your-api-key'")
        exit(1)
    
    # Create test market state
    test_state = format_market_state(
        layer1_hmm_state="Low Volatility Bullish",
        layer2_trend_bias="BULLISH",
        layer2_ema_structure="EMA20 above EMA50",
        layer2_momentum="Strong (Bullish)",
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
    
    print("\nTest Market State:")
    print(json.dumps(test_state, indent=2))
    
    print("\nRequesting KIMI Analysis...")
    result = get_kimi_synthesis(test_state)
    
    print("\n✓ KIMI Result:")
    print(json.dumps(result, indent=2))
