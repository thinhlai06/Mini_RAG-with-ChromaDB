"""
query_with_gemini.py - Full RAG với Gemini AI
Chức năng: Retrieval + Generation để trả lời câu hỏi ngắn gọn, chính xác
"""

import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from google import genai


class FullRAGEngine:
    """Lớp xử lý Full RAG: Retrieval + Generation với Gemini"""
    
    def __init__(self,
                 gemini_api_key: str,
                 collection_name: str = "my_docs",
                 persist_directory: str = "./chroma_db",
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 gemini_model: str = "models/gemini-2.5-flash-lite"):
        """
        Args:
            gemini_api_key: API key của Gemini (lấy từ https://makersuite.google.com/app/apikey)
            collection_name: Tên collection trong ChromaDB
            persist_directory: Thư mục lưu ChromaDB
            model_name: Tên model embedding
            gemini_model: Model Gemini (gemini-1.5-flash hoặc gemini-1.5-pro)
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Khởi tạo ChromaDB client
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Connected to collection: {collection_name}")
            print(f"Total documents: {self.collection.count()}")
        except Exception as e:
            raise ValueError(f"Không thể kết nối tới collection {collection_name}: {e}\n"
                           f"Vui lòng chạy ingest.py trước!")
        
        # Khởi tạo embedding model
        print(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        
        # Khởi tạo Gemini (dùng package mới google.genai)
        print(f"Connecting to Gemini: {gemini_model}")
        self.client_gemini = genai.Client(api_key=gemini_api_key)
        self.gemini_model_name = gemini_model
        print("Ready.\n")
    
    def retrieve(self, query_text: str, top_k: int = 3) -> List[Dict]:
        """
        Bước 1: RETRIEVAL - Tìm kiếm chunks liên quan
        Args:
            query_text: Câu hỏi
            top_k: Số lượng chunks lấy về
        Returns:
            List chunks có độ tương đồng cao nhất
        """
        # Tạo embedding cho câu hỏi
        query_embedding = self.embedding_model.encode([query_text])[0]
        
        # Tìm kiếm trong ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        # Format kết quả
        formatted_results = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i] if 'distances' in results else None
            similarity = 1 - distance if distance is not None else None
            
            result = {
                'id': results['ids'][0][i],
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'similarity': similarity
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def generate_answer(self, query: str, retrieved_chunks: List[Dict]) -> str:
        """
        Bước 2: GENERATION - Dùng Gemini để sinh câu trả lời
        Args:
            query: Câu hỏi gốc
            retrieved_chunks: Chunks đã retrieve được
        Returns:
            Câu trả lời ngắn gọn từ Gemini
        """
        # Ghép các chunks thành context
        context = "\n\n---\n\n".join([
            f"[Nguồn: {chunk['metadata'].get('source', 'N/A')}]\n{chunk['document']}"
            for chunk in retrieved_chunks
        ])
        
        # Tạo prompt cho Gemini (cải tiến để có câu trả lời chi tiết hơn)
        prompt = f"""Bạn là trợ lý AI chuyên nghiệp, giúp người dùng hiểu sâu về tài liệu.

THÔNG TIN TÀI LIỆU:
{context}

CÂU HỎI: {query}

HƯỚNG DẪN TRẢ LỜI:
1. Trả lời ĐẦY ĐỦ, CHI TIẾT dựa trên thông tin từ tài liệu
2. Nếu câu hỏi yêu cầu liệt kê, hãy liệt kê TẤT CẢ các mục và giải thích từng mục
3. Sử dụng cấu trúc rõ ràng: bullet points, numbering khi phù hợp
4. CHỈ dùng thông tin có trong tài liệu - KHÔNG bịa đặt
5. Nếu thiếu thông tin, nói rõ: "Tài liệu không đề cập đến..."
6. Trả lời bằng tiếng Việt chuyên nghiệp
7. Nếu có số liệu, thống kê trong tài liệu, hãy trích dẫn chính xác

CÂU TRẢ LỜI CHI TIẾT:"""
        
        # Gọi Gemini API (dùng syntax mới)
        try:
            response = self.client_gemini.models.generate_content(
                model=self.gemini_model_name,
                contents=prompt
            )
            return response.text
        except Exception as e:
            return f" Lỗi khi gọi Gemini API: {e}"
    
    def query(self, query_text: str, top_k: int = 3, show_sources: bool = True) -> Dict:
        """
        Full RAG Pipeline: Retrieve + Generate
        Args:
            query_text: Câu hỏi
            top_k: Số chunks để retrieve
            show_sources: Có hiển thị nguồn hay không
        Returns:
            Dict chứa answer và sources
        """
        print(f"\nQuery: {query_text}")
        
        # Bước 1: Retrieval
        chunks = self.retrieve(query_text, top_k)
        print(f"Retrieved {len(chunks)} relevant chunks")
        
        # Bước 2: Generation
        print("Generating answer...\n")
        answer = self.generate_answer(query_text, chunks)
        
        result = {
            'query': query_text,
            'answer': answer,
            'sources': chunks if show_sources else None
        }
        
        return result
    
    def display_answer(self, result: Dict):
        """
        Hiển thị câu trả lời và nguồn
        Args:
            result: Kết quả từ query()
        """
        print("=" * 80)
        print("ANSWER")
        print("=" * 80)
        print(f"\n{result['answer']}\n")
        
        if result['sources']:
            print("=" * 80)
            print("SOURCES")
            print("=" * 80)
            
            for idx, chunk in enumerate(result['sources'], 1):
                print(f"\nSource #{idx}:")
                print(f"  File: {chunk['metadata'].get('source', 'N/A')}")
                print(f"  Similarity: {chunk['similarity']*100:.2f}%")
                print(f"  Content: {chunk['document'][:200]}...")
            
            print(f"\n{'=' * 80}\n")


def main():
    """Hàm main chạy Full RAG với Gemini"""
    
    print("=" * 80)
    print("FULL RAG WITH GEMINI AI")
    print("=" * 80 + "\n")
    
    # Lấy API key từ biến môi trường
    api_key = os.environ.get("GEMINI_API_KEY")
    
    if not api_key:
        print("ERROR: GEMINI_API_KEY not set!")
        print("\nInstructions:")
        print("  1. Get API key at: https://makersuite.google.com/app/apikey")
        print("  2. Set environment variable:")
        print("     - Windows: set GEMINI_API_KEY=your_api_key_here")
        print("     - Linux/Mac: export GEMINI_API_KEY=your_api_key_here")
        print("  3. Or enter directly when running script\n")
        
        # Cho phép nhập API key trực tiếp
        api_key = input("Enter GEMINI_API_KEY: ").strip()
        if not api_key:
            print("ERROR: No API key provided. Exiting.")
            return
    
    # Khởi tạo Full RAG Engine
    try:
        rag_engine = FullRAGEngine(
            gemini_api_key=api_key,
            collection_name="my_docs",
            persist_directory="./chroma_db",
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            gemini_model="models/gemini-2.5-flash-lite"  # Ổn định, quota cao, phù hợp RAG
        )
    except ValueError as e:
        print(f"ERROR: {e}")
        return
    
    # Vòng lặp tương tác
    print("Instructions:")
    print("  - Enter question to get answer from Gemini")
    print("  - Type 'exit' or 'quit' to exit")
    print("  - Type 'stats' to view database info\n")
    
    while True:
        # Nhận input
        try:
            user_input = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        # Xử lý lệnh
        if user_input.lower() in ['exit', 'quit', 'q']:
            print("\nGoodbye!")
            break
        
        if user_input.lower() == 'stats':
            print(f"\nStatistics:")
            print(f"  Collection: {rag_engine.collection_name}")
            print(f"  Total chunks: {rag_engine.collection.count()}")
            print(f"  Database: {rag_engine.persist_directory}\n")
            continue
        
        if not user_input:
            continue
        
        # Thực hiện Full RAG
        try:
            result = rag_engine.query(user_input, top_k=3, show_sources=True)
            rag_engine.display_answer(result)
        except Exception as e:
            print(f"\nERROR: {e}\n")


if __name__ == "__main__":
    main()
