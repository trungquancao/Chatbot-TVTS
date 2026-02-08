import os
from dotenv import load_dotenv
import google.generativeai as genai

# 1. Load API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ Lỗi: Không tìm thấy GOOGLE_API_KEY trong file .env")
    exit(1)

# 2. Cấu hình
genai.configure(api_key=api_key)

print("📡 Đang kết nối tới Google để lấy danh sách model...\n")
print(f"{'TÊN MODEL':<40} | {'TÍNH NĂNG HỖ TRỢ'}")
print("-" * 80)

try:
    # 3. Lấy danh sách model
    for m in genai.list_models():
        # Chỉ lấy tên và tính năng (generateContent, embedContent...)
        print(f"{m.name:<40} | {m.supported_generation_methods}")
        
    print("-" * 80)
    print("\n💡 HƯỚNG DẪN ĐỌC:")
    print("- Nếu muốn Chatbot thông minh: Chọn model có 'generateContent' (VD: models/gemini-2.0-flash)")
    print("- Nếu muốn làm RAG (Embeddings): Chọn model có 'embedContent' (VD: models/embedding-001)")

except Exception as e:
    print(f"❌ Lỗi kết nối: {e}")