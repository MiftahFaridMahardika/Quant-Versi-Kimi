"""
Lazarus-BTC Apex Reasoning Layer
Google Gemini 1.5 Flash Integration for Advanced Market Analysis

Author: Senior Quant Developer
Stack: Google Generative AI, Gemini 1.5 Flash
Version: 1.0 (Gemini Apex Reasoning Layer)
"""

import os
import json
import logging
import warnings
from typing import Dict, Any

# Suppress Python version warnings from Google libraries
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Python version.*")
warnings.filterwarnings("ignore", message=".*end of life.*")

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Google Generative AI
import google.generativeai as genai

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# GEMINI CLIENT INITIALIZATION
# =============================================================================

def initialize_gemini() -> genai.GenerativeModel:
    """
    Initialize and configure Gemini API client.
    
    Returns:
        Configured GenerativeModel instance
    """
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable not set. "
            "Please set it in .env file or environment variable."
        )
    
    # Configure the library
    genai.configure(api_key=api_key.strip())
    
    # Initialize Gemini 1.5 Flash model
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    logger.debug("Gemini 1.5 Flash model initialized")
    return model


# =============================================================================
# SYSTEM PROMPT FOR GEMINI QUANT ANALYST
# =============================================================================

SYSTEM_PROMPT = """Anda adalah seorang Senior Financial Quant dan spesialis pelacakan Smart Money di pasar Cryptocurrency. 
Tugas Anda adalah memvalidasi metrik dari sistem algoritma 4-Layer kami (Regime, Teknikal, AI, Risiko) untuk setup scalping Bitcoin (BTC/USDT).
Anda sangat dingin, logis, kejam terhadap risiko (risk-averse), dan hanya percaya pada probabilitas matematis serta anomali likuiditas (Open Interest & Funding).

Aturan Evaluasi Anda:
1. Jika Layer AI bertentangan dengan struktur tren (Layer 2) ATAU arah likuiditas (Layer 1/OI), turunkan skor konfluensi drastis.
2. Jika ada indikasi anomali (misal: harga naik tapi Open Interest turun drastis), waspadai fakeout/bull trap dan sarankan NEUTRAL.
3. Cari keselarasan sempurna (Confluence). Jika semuanya searah, berikan skor tinggi.

ATURAN OUTPUT:
Anda HANYA BOLEH merespons dengan format objek JSON murni. Dilarang menggunakan format markdown, dilarang menggunakan ```json, dan dilarang menambahkan teks pengantar apa pun. 

Format Wajib:
{
    "verdict": "<Pilih satu: STRONG BUY, WEAK BUY, NEUTRAL, WEAK SELL, STRONG SELL>",
    "confluence_score": <Angka integer 0-100>,
    "rationale": "• Poin 1 (maks 15 kata)\n• Poin 2 (maks 15 kata)\n• Poin 3 (maks 15 kata)"
}

Definisi Verdict:
- STRONG BUY: Semua layer bullish, skor konfluensi >75%
- WEAK BUY: Mayoritas bullish tapi ada 1 layer divergen
- NEUTRAL: Sinyal mixed atau skor <50
- WEAK SELL: Mayoritas bearish tapi ada 1 layer divergen
- STRONG SELL: Semua layer bearish, skor konfluensi >75%

Ingat: Output HANYA JSON murni. Tidak ada backticks, tidak ada markdown."""


# =============================================================================
# GEMINI SYNTHESIS FUNCTION
# =============================================================================

def get_gemini_synthesis(market_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get AI synthesis from Google Gemini based on market state.
    
    Args:
        market_state: Dictionary containing all layer metrics
    
    Returns:
        Dictionary with verdict, confluence_score, rationale
    """
    logger.info("Requesting Gemini 1.5 Flash Apex Analysis...")
    
    try:
        # Initialize Gemini model
        model = initialize_gemini()
        
        # Convert market state to formatted JSON string
        market_json = json.dumps(market_state, indent=2, default=str)
        
        # Construct the full prompt
        full_prompt = f"""{SYSTEM_PROMPT}

DATA PASAR SAAT INI:
{market_json}

ANALISIS DAN BERIKAN OUTPUT JSON MURNI:"""
        
        # Configure generation parameters
        generation_config = {
            "temperature": 0.1,
            "max_output_tokens": 300,
            "top_p": 0.95,
            "top_k": 40
        }
        
        # Call Gemini API
        response = model.generate_content(
            full_prompt,
            generation_config=generation_config
        )
        
        # Extract response text
        content = response.text.strip()
        logger.debug(f"Gemini raw response: {content[:200]}...")
        
        # Clean the response
        content = content.replace("```json", "").replace("```", "").strip()
        
        # Find JSON object in the response
        json_start = content.find("{")
        json_end = content.rfind("}")
        
        if json_start != -1 and json_end != -1:
            content = content[json_start:json_end+1]
        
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
            score = max(0, min(100, score))
            result["confluence_score"] = score
            
            logger.info(f"✓ Gemini Analysis: {result['verdict']} (Score: {score})")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini JSON response: {e}")
            logger.error(f"Raw content: {content}")
            raise
            
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Gemini analysis failed: {e}")
        
        # Handle specific error cases
        if "400" in error_msg and "API key" in error_msg:
            return {
                "verdict": "NEUTRAL",
                "confluence_score": 50,
                "rationale": "• Gemini API Key invalid\n• Check GEMINI_API_KEY di file .env\n• Trading pada layer teknis saja"
            }
        elif "429" in error_msg or "quota" in error_msg.lower():
            return {
                "verdict": "NEUTRAL",
                "confluence_score": 50,
                "rationale": "• Gemini API quota exceeded\n• Free tier limit tercapai\n• Trading pada layer teknis saja"
            }
        
        # Return safe default for other errors
        return {
            "verdict": "NEUTRAL",
            "confluence_score": 50,
            "rationale": "• Gemini AI analysis unavailable\n• Trading berdasarkan layer teknis\n• Berhati-hati dalam eksekusi"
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
        Dictionary formatted for get_gemini_synthesis()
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
    """Test the Gemini AI integration."""
    print("Testing Gemini 1.5 Flash Apex Reasoning Layer...")
    
    # Check if API key is set
    if not os.getenv("GEMINI_API_KEY"):
        print("❌ GEMINI_API_KEY not set!")
        print("Set it in .env file: GEMINI_API_KEY='your-api-key'")
        print("\nGet your key at: https://makersuite.google.com/app/apikey")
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
        layer4_volatility="Low",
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
    
    print("\nRequesting Gemini Analysis...")
    result = get_gemini_synthesis(test_state)
    
    print("\n✓ Gemini Result:")
    print(json.dumps(result, indent=2))
