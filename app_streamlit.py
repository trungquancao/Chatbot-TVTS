import streamlit as st
import time
from rag_core import HybridRAGBot, DATA_FOLDER

st.set_page_config(
    page_title="Chatbot Tư vấn Tuyển sinh",
    page_icon="🎓",
    layout="centered"
)

@st.cache_resource
def get_rag_bot():
    print("🚀 Đang khởi tạo Bot lần đầu tiên...")
    bot = HybridRAGBot(DATA_FOLDER)
    bot.build_system()
    return bot

try:
    bot = get_rag_bot()
except Exception as e:
    st.error(f"Lỗi khởi tạo hệ thống: {e}")
    st.stop()


# st.session_state là riêng biệt cho mỗi tab trình duyệt (User)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hàm chuyển đổi lịch sử list -> string cho Prompt
def get_chat_history_str():
    history_str = ""
    # Lấy 4 tin nhắn gần nhất để tiết kiệm token
    for msg in st.session_state.messages[-4:]:
        role = "Học sinh" if msg["role"] == "user" else "Chuyên gia"
        history_str += f"{role}: {msg['content']}\n"
    return history_str

st.title("🎓 Chatbot Tư vấn Tuyển sinh")
st.caption("Hỏi đáp về quy chế, ngành học và điểm chuẩn dựa trên tài liệu chính thức.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Nhập câu hỏi của bạn (Ví dụ: Học phí ngành CNTT?)..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Đang tra cứu tài liệu..."):
            history_str = get_chat_history_str()
            try:
                response = bot.ask(prompt, chat_history_str=history_str)
            except Exception as e:
                response = f"Xin lỗi, có lỗi xảy ra: {e}"

        for chunk in response.split():
            full_response += chunk + " "
            time.sleep(0.05)
            message_placeholder.markdown(full_response + "▌")
        message_placeholder.markdown(full_response)
    
    st.session_state.messages.append({"role": "assistant", "content": full_response})