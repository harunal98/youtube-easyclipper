import google.generativeai as genai

# Masukkan API Key Anda di sini
genai.configure(api_key="AIzaSyAiobgxFM15NUa3fvU9gTPa0NAF6ZVN0fY")

print("Daftar Model yang tersedia untuk akun Anda:")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)