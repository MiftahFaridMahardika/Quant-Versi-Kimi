"""Test script for KIMI AI API connectivity - Multiple methods."""

import os
import sys
import requests

def test_with_openai_sdk():
    """Test using OpenAI SDK."""
    api_key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    
    print("=" * 60)
    print("Method 1: OpenAI SDK")
    print("=" * 60)
    
    try:
        from openai import OpenAI
        
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.moonshot.cn/v1"
        )
        
        response = client.chat.completions.create(
            model="moonshot-v1-8k",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say 'OpenAI SDK test successful'"}
            ],
            max_tokens=20
        )
        
        print(f"✅ SUCCESS: {response.choices[0].message.content}")
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def test_with_requests():
    """Test using direct HTTP requests."""
    api_key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    
    print("\n" + "=" * 60)
    print("Method 2: Direct HTTP Request")
    print("=" * 60)
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "moonshot-v1-8k",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'HTTP Request test successful'"}
        ],
        "max_tokens": 20
    }
    
    try:
        response = requests.post(
            "https://api.moonshot.cn/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ SUCCESS: {result['choices'][0]['message']['content']}")
            return True
        else:
            print(f"❌ FAILED: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def test_models_endpoint():
    """Test listing available models."""
    api_key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    
    print("\n" + "=" * 60)
    print("Method 3: List Models (Auth Test)")
    print("=" * 60)
    
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    try:
        response = requests.get(
            "https://api.moonshot.cn/v1/models",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            models = response.json()
            print(f"✅ SUCCESS: Authentication valid")
            print(f"   Available models: {len(models.get('data', []))}")
            for model in models.get('data', [])[:3]:
                print(f"   - {model.get('id')}")
            return True
        else:
            print(f"❌ FAILED: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def main():
    api_key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    
    if not api_key:
        print("❌ MOONSHOT_API_KEY not set!")
        print("\nSet with: export MOONSHOT_API_KEY='your-key'")
        sys.exit(1)
    
    print(f"Testing API Key: {api_key[:7]}...{api_key[-4:]}")
    print(f"Length: {len(api_key)}\n")
    
    results = []
    
    # Test all methods
    results.append(("OpenAI SDK", test_with_openai_sdk()))
    results.append(("HTTP Request", test_with_requests()))
    results.append(("List Models", test_models_endpoint()))
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {name}")
    
    if any(r[1] for r in results):
        print("\n✅ At least one method works! KIMI AI should function in the app.")
        return 0
    else:
        print("\n❌ All methods failed. Please check your API key at https://platform.moonshot.cn/")
        return 1


if __name__ == "__main__":
    sys.exit(main())
