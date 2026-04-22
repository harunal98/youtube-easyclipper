import google.generativeai as genai
import os

# Masukkan API Key Anda di sini
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    print("Please set the GEMINI_API_KEY environment variable.")
else:
    genai.configure(api_key=api_key)

    print("Daftar Model yang tersedia untuk akun Anda:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)