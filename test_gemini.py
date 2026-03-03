import google.generativeai as genai

# HARDCODE API KEY UNTUK TESTING SAJA
API_KEY = "AIzaSyDDYB-wWKM1KkvSfTsdLJeNd5KvIfAY91Y"

print("1. Konfigurasi API Key...")
genai.configure(api_key=API_KEY)

print("2. Mencoba memanggil Gemini...")
try:
    # Kita coba gunakan penamaan model yang paling universal
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Balas dengan kata 'SISTEM ONLINE' jika kamu menerima pesan ini.")
    
    print("\n✅ KONEKSI SUKSES!")
    print("🤖 Respon Gemini:", response.text.strip())
except Exception as e:
    print("\n❌ ERROR KONEKSI:", e)