"""Test script for KIMI AI API connectivity."""

import os
import sys

def test_api_key():
    """Test if the Moonshot API key is valid."""
    api_key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    
    print("=" * 60)
    print("KIMI AI API Key Test")
    print("=" * 60)
    
    # Check if key exists
    if not api_key:
        print("\n❌ FAILED: MOONSHOT_API_KEY not set!")
        print("\nTo fix:")
        print("  export MOONSHOT_API_KEY='your-api-key'")
        return False
    
    print(f"\n✓ API Key found")
    print(f"  Length: {len(api_key)} characters")
    print(f"  Prefix: {api_key[:7]}...")
    print(f"  Ends with: ...{api_key[-4:]}")
    
    # Check format
    if not api_key.startswith("sk-"):
        print("\n⚠️  WARNING: API Key doesn't start with 'sk-'")
        print("   Moonshot keys typically start with 'sk-'")
    else:
        print("\n✓ API Key format looks correct (starts with 'sk-')")
    
    # Try to import and test
    print("\n" + "-" * 60)
    print("Testing API connectivity...")
    print("-" * 60)
    
    try:
        from openai import OpenAI
        
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.moonshot.cn/v1"
        )
        
        # Make a simple test request
        response = client.chat.completions.create(
            model="moonshot-v1-8k",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say 'API test successful' and nothing else."}
            ],
            max_tokens=20
        )
        
        result = response.choices[0].message.content
        print(f"\n✅ API Test PASSED!")
        print(f"   Response: {result}")
        return True
        
    except Exception as e:
        print(f"\n❌ API Test FAILED!")
        print(f"   Error: {e}")
        
        if "401" in str(e):
            print("\n🔧 Troubleshooting:")
            print("   1. The API key might be expired")
            print("   2. The API key might be incorrect")
            print("   3. Check your Moonshot dashboard for a new key")
            print("\n   Get a new key at: https://platform.moonshot.cn/")
        
        return False


if __name__ == "__main__":
    success = test_api_key()
    sys.exit(0 if success else 1)
