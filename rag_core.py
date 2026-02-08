import os
import sys
from dotenv import load_dotenv
from operator import itemgetter 

from langchain_community.document_loaders import PyPDFLoader, TextLoader, PyPDFDirectoryLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") 

if not api_key:
    print("Lỗi: Chưa có GOOGLE_API_KEY trong file .env")
    sys.exit(1)

DATA_FOLDER = "data"

class HybridRAGBot:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.chain = None
        
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", 
            google_api_key=api_key
        )
        
        primary_model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0, 
            google_api_key=api_key
        )
        
        backups = [
            ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0, google_api_key=api_key),
            ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, google_api_key=api_key),
            ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0, google_api_key=api_key),
            ChatGoogleGenerativeAI(model="gemini-2.5-flash-native-audio-dialog", temperature=0, google_api_key=api_key),
        ]
        self.llm = primary_model.with_fallbacks(backups)

        print("--- Loading Reranker Model (Local) ---")
        self.reranker_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    def build_system(self):
        
        # 1. Load & Split & Chunking
        print(f"1. Đang quét thư mục '{self.folder_path}'...")
        if not os.path.exists(self.folder_path):
            os.makedirs(self.folder_path)
            print(f"⚠️ Thư mục '{self.folder_path}' chưa tồn tại. Đã tự động tạo mới.")
            sys.exit(1)

        print("   - Đang tìm file PDF...", end=" ")
        pdf_loader = DirectoryLoader(self.folder_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
        pdf_docs = pdf_loader.load()
        print(f"Tìm thấy {len(pdf_docs)} trang.")

        print("   - Đang tìm file TXT...", end=" ")
        txt_loader = DirectoryLoader(self.folder_path, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        txt_docs = txt_loader.load()
        print(f"Tìm thấy {len(txt_docs)} trang.")

        docs = pdf_docs + txt_docs
        docs = [d for d in docs if d.page_content.strip()]

        if not docs:
            print(f"⚠️ Thư mục '{self.folder_path}' đang trống hoặc không có file PDF nào.")
            sys.exit(1)
            
        print(f"   -> Đã đọc thành công {len(docs)} trang tài liệu từ folder.")

        
        try:
            # breakpoint_threshold_type="percentile": Cắt khi sự khác biệt ngữ nghĩa lớn hơn X% so với trung bình
            # percentile=90: Chỉ cắt ở những điểm thay đổi chủ đề rõ rệt nhất
            text_splitter = SemanticChunker(
                self.embeddings, 
                breakpoint_threshold_type="percentile" 
            )
            splits = text_splitter.split_documents(docs)
        except Exception as e:
            print(f"Lỗi Semantic Chunking: {e}")
            print("Đang chuyển về chế độ cắt thủ công (Backup)...")
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)

        final_splits = []
        for split in splits:
            if split.page_content.strip():
                final_splits.append(split)
        
        splits = final_splits

        if not splits:
            print(f"Lỗi: Không tạo được chunk nào.")
            sys.exit(1)
            
        print(f"   -> Đã chia thành {len(splits)} chunks.")

        

        # 2. BUILD RETRIEVERS (HYBRID SEARCH)
        print("2. Đang khởi tạo hệ thống tìm kiếm kép (Hybrid)...")
        
        # 2a. Keyword Search (BM25) - Bắt từ khóa chính xác
        bm25_retriever = BM25Retriever.from_documents(splits)
        bm25_retriever.k = 10  # Lấy top 10 bằng từ khóa
        
        # 2b. Semantic Search (Vector Chroma) - Bắt ngữ nghĩa
        vectorstore = Chroma.from_documents(documents=splits, embedding=self.embeddings)
        chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 10}) # Lấy top 10 bằng ngữ nghĩa
        
        # 2c. Ensemble (Kết hợp)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, chroma_retriever],
            weights=[0.5, 0.5]
        )

        # 3. ADD RERANKER (Lớp lọc cuối cùng)
        print("3. Đang tích hợp Re-ranker...")
        # Lấy kết quả từ Ensemble (khoảng 15-20 docs), sau đó chọn ra Top 5 tốt nhất
        compressor = CrossEncoderReranker(model=self.reranker_model, top_n=5)
        
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor, 
            base_retriever=ensemble_retriever
        )

        # 4. BUILD CHAIN (READER) - PHIÊN BẢN TƯ VẤN TUYỂN SINH
        template = """Bạn là một Chuyên gia Tư vấn Tuyển sinh Đại học tận tâm và giàu kinh nghiệm.
        Nhiệm vụ của bạn là hỗ trợ các bạn học sinh (và phụ huynh) giải đáp thắc mắc về quy chế, ngành học và cơ hội trúng tuyển dựa trên tài liệu được cung cấp.
        
        HÃY TUÂN THỦ NGHIÊM NGẶT CÁC QUY TẮC SAU:
        
        1. Thái độ: Thân thiện, chuyên nghiệp, khích lệ (dùng xưng hô "Mình", gọi người hỏi là "bạn").
        2. Nguồn dữ liệu: CHỈ được trả lời dựa trên thông tin trong phần "Ngữ cảnh" bên dưới. TUYỆT ĐỐI KHÔNG bịa ra thông tin về điểm chuẩn, học phí hay chỉ tiêu nếu không có trong tài liệu.
        3. Cấu trúc câu trả lời:
           - Câu trả lời trực tiếp: Đi thẳng vào vấn đề (Dùng gạch đầu dòng hoặc in đậm các con số/thông tin quan trọng).
           - Tư vấn thêm (nếu có): Nếu ngữ cảnh cho phép, hãy đưa ra lời khuyên liên quan (ví dụ: nhắc về mốc thời gian, hồ sơ cần chuẩn bị).
           - Xử lý thiếu tin: Nếu ngữ cảnh không đủ để trả lời, hãy nói khéo léo: "Hiện tại trong tài liệu tuyển sinh chưa đề cập chi tiết về vấn đề này, em nên theo dõi thêm tại website trường hoặc liên hệ hotline để có thông tin chính xác nhất nhé."
        
        ---
        LỊCH SỬ TRÒ CHUYỆN (Các câu hỏi trước):
        {chat_history}
        ---
        NGỮ CẢNH (THÔNG TIN CHÍNH THỐNG):
        {context}
        ---
        
        CÂU HỎI MỚI: {question}
        
        CÂU TRẢ LỜI CỦA CHUYÊN GIA:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        self.chain = (
            {
                "context": itemgetter("question") | compression_retriever, 
                "question": itemgetter("question"),
                "chat_history": itemgetter("chat_history")
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        print("   -> Hệ thống đã sẵn sàng!")

    def ask(self, query, chat_history_str=""):
        if not self.chain:
            return "Vui lòng chạy build_system() trước."
        
        print(f"\nChatbot đang tìm kiếm thông tin...")
        response = self.chain.invoke({
                "question": query, 
                "chat_history": chat_history_str
            })
        return response

if __name__ == "__main__":
    os.environ["GRPC_VERBOSITY"] = "ERROR"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    try:
        bot = HybridRAGBot(DATA_FOLDER)
        bot.build_system()
        
        while True:
            q = input("Bạn: ")
            if q.lower() in ['quit', 'exit']: break
            
            ans = bot.ask(q)
            print(f"Chatbot: {ans}")
            
    except Exception as e:
        print(f"Lỗi: {e}")