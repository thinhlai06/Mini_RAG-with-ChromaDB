"""
query.py - Mini-RAG Query Interface
Chức năng: Truy vấn tài liệu từ ChromaDB và hiển thị kết quả
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict


class RAGQueryEngine:
    """Lớp xử lý truy vấn RAG"""
    
    def __init__(self,
                 collection_name: str = "my_docs",
                 persist_directory: str = "./chroma_db",
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Args:
            collection_name: Tên collection trong ChromaDB
            persist_directory: Thư mục lưu ChromaDB
            model_name: Tên model embedding (phải giống với model khi ingest)
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Khởi tạo ChromaDB client
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✅ Đã kết nối tới collection: {collection_name}")
            print(f"   Số lượng documents: {self.collection.count()}")
        except Exception as e:
            raise ValueError(f"Không thể kết nối tới collection {collection_name}: {e}\n"
                           f"Vui lòng chạy ingest.py trước!")
        
        # Khởi tạo embedding model (phải dùng model giống khi ingest)
        print(f"📥 Đang tải model embedding: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        print("✅ Model đã sẵn sàng!\n")
    
    def query(self, query_text: str, top_k: int = 3) -> List[Dict]:
        """
        Truy vấn ngữ nghĩa
        Args:
            query_text: Câu hỏi/truy vấn
            top_k: Số lượng kết quả trả về
        Returns:
            List các kết quả phù hợp nhất
        """
        # Bước 1: Tạo embedding cho câu hỏi
        print(f"🔍 Đang tìm kiếm: '{query_text}'")
        query_embedding = self.embedding_model.encode([query_text])[0]
        
        # Bước 2: Tìm kiếm trong ChromaDB
        # ChromaDB sử dụng cosine similarity để tìm vectors gần nhất
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        # Bước 3: Format kết quả
        formatted_results = []
        
        # results có cấu trúc:
        # {
        #   'ids': [[...]],
        #   'documents': [[...]],
        #   'metadatas': [[...]],
        #   'distances': [[...]]  # khoảng cách (càng nhỏ càng gần)
        # }
        
        for i in range(len(results['ids'][0])):
            # ChromaDB với cosine distance trả về giá trị trong khoảng [0, 2]
            # - 0: vectors giống hệt nhau (góc 0°)
            # - 2: vectors ngược hướng hoàn toàn (góc 180°)
            # 
            # Công thức chuyển đổi:
            # cosine_similarity = 1 - cosine_distance
            # Với cosine_distance trong [0, 2], similarity sẽ trong [-1, 1]
            # Nhưng thực tế embeddings thường cho kết quả trong [0, 1]
            distance = results['distances'][0][i] if 'distances' in results else None
            
            # Tính similarity từ distance
            # Vì ChromaDB dùng cosine distance, công thức là:
            # similarity = 1 - distance
            # Kết quả sẽ là: 1.0 (giống nhất) -> 0.0 (khác nhau)
            if distance is not None:
                similarity = 1 - distance
            else:
                similarity = None
            
            result = {
                'id': results['ids'][0][i],
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': distance,
                'similarity': similarity
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def display_results(self, results: List[Dict]):
        """
        Hiển thị kết quả một cách dễ đọc
        Args:
            results: List kết quả từ query()
        """
        print("\n" + "="*80)
        print(f"📊 KẾT QUẢ TÌM KIẾM (Top {len(results)})")
        print("="*80 + "\n")
        
        for idx, result in enumerate(results, 1):
            print(f"{'─'*80}")
            print(f"🔹 Kết quả #{idx}")
            print(f"{'─'*80}")
            
            # Hiển thị nội dung
            print(f"\n📄 Nội dung:")
            print(f"   {result['document'][:500]}...")  # Giới hạn 500 ký tự
            
            # Hiển thị metadata
            print(f"\n📎 Metadata:")
            print(f"   - Nguồn: {result['metadata'].get('source', 'N/A')}")
            print(f"   - Chunk index: {result['metadata'].get('chunk_index', 'N/A')}")
            
            # Hiển thị điểm tương đồng
            if result['similarity'] is not None:
                similarity_percent = result['similarity'] * 100
                print(f"\n📈 Độ tương đồng: {similarity_percent:.2f}%")
            
            print()
        
        print("="*80 + "\n")


def main():
    """Hàm main chạy query interface"""
    
    print("="*80)
    print("🔍 MINI-RAG QUERY INTERFACE")
    print("="*80 + "\n")
    
    # Khởi tạo Query Engine
    try:
        query_engine = RAGQueryEngine(
            collection_name="my_docs",
            persist_directory="./chroma_db",
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
    except ValueError as e:
        print(f"❌ {e}")
        return
    
    # Vòng lặp tương tác
    print("💡 Hướng dẫn:")
    print("   - Nhập câu hỏi để tìm kiếm")
    print("   - Gõ 'exit' hoặc 'quit' để thoát")
    print("   - Gõ 'stats' để xem thông tin database\n")
    
    while True:
        # Nhận input từ người dùng
        try:
            user_input = input("🤔 Câu hỏi của bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Tạm biệt!")
            break
        
        # Xử lý các lệnh đặc biệt
        if user_input.lower() in ['exit', 'quit', 'q']:
            print("\n👋 Tạm biệt!")
            break
        
        if user_input.lower() == 'stats':
            print(f"\n📊 Thống kê:")
            print(f"   - Collection: {query_engine.collection_name}")
            print(f"   - Tổng số chunks: {query_engine.collection.count()}")
            print(f"   - Database: {query_engine.persist_directory}\n")
            continue
        
        # Bỏ qua input trống
        if not user_input:
            continue
        
        # Thực hiện truy vấn
        try:
            results = query_engine.query(user_input, top_k=3)
            query_engine.display_results(results)
        except Exception as e:
            print(f"\n❌ Lỗi: {e}\n")


if __name__ == "__main__":
    main()
