"""
ingest.py - Mini-RAG Document Ingestion Pipeline
Chức năng: Đọc tài liệu, chia nhỏ, embedding, và lưu vào ChromaDB
"""

import os
from pathlib import Path
from typing import List, Dict
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import pypdf
from docx import Document


class DocumentLoader:
    """Lớp xử lý đọc tài liệu từ nhiều định dạng khác nhau"""
    
    @staticmethod
    def load_pdf(file_path: str) -> str:
        """
        Đọc nội dung từ file PDF
        Args:
            file_path: Đường dẫn đến file PDF
        Returns:
            Nội dung text của PDF
        """
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += page_text
        return text
    
    @staticmethod
    def load_docx(file_path: str) -> str:
        """
        Đọc nội dung từ file DOCX
        Args:
            file_path: Đường dẫn đến file DOCX
        Returns:
            Nội dung text của DOCX
        """
        doc = Document(file_path)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        return text
    
    @staticmethod
    def load_txt(file_path: str) -> str:
        """
        Đọc nội dung từ file TXT
        Args:
            file_path: Đường dẫn đến file TXT
        Returns:
            Nội dung text của file
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    @staticmethod
    def load_document(file_path: str) -> str:
        """
        Tự động nhận diện và đọc tài liệu dựa trên extension
        Args:
            file_path: Đường dẫn đến file
        Returns:
            Nội dung text của tài liệu
        """
        extension = Path(file_path).suffix.lower()
        
        if extension == '.pdf':
            return DocumentLoader.load_pdf(file_path)
        elif extension == '.docx':
            return DocumentLoader.load_docx(file_path)
        elif extension == '.txt':
            return DocumentLoader.load_txt(file_path)
        else:
            raise ValueError(f"Định dạng file không được hỗ trợ: {extension}")


class TextChunker:
    """Lớp chia nhỏ văn bản thành các chunk có kích thước phù hợp"""
    
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 75):
        """
        Args:
            chunk_size: Kích thước mỗi chunk (số ký tự)
            chunk_overlap: Số ký tự chồng lấp giữa các chunk
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def normalize_text(self, text: str) -> str:
        """
        Chuẩn hóa text: loại bỏ khoảng trắng dư thừa
        Args:
            text: Text cần chuẩn hóa
        Returns:
            Text đã được chuẩn hóa
        """
        # Loại bỏ khoảng trắng dư thừa
        text = ' '.join(text.split())
        return text
    
    def chunk_text(self, text: str, source_file: str) -> List[Dict]:
        """
        Chia text thành các chunk
        Args:
            text: Text cần chia
            source_file: Tên file nguồn (để lưu metadata)
        Returns:
            List các chunk (dict với id, content, metadata)
        """
        # Chuẩn hóa text trước khi chia
        text = self.normalize_text(text)
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            # Tính toán điểm kết thúc của chunk
            end = start + self.chunk_size
            
            # Lấy chunk hiện tại
            chunk_content = text[start:end]
            
            # Tạo chunk object
            chunk = {
                'id': f"{source_file}_chunk_{chunk_id}",
                'content': chunk_content,
                'metadata': {
                    'source': source_file,
                    'chunk_index': chunk_id,
                    'start_char': start,
                    'end_char': min(end, len(text))
                }
            }
            chunks.append(chunk)
            
            # Di chuyển con trỏ start, trừ đi overlap
            start = end - self.chunk_overlap
            chunk_id += 1
        
        return chunks


class RAGIngester:
    """Lớp chính xử lý toàn bộ pipeline ingest"""
    
    def __init__(self, 
                 collection_name: str = "my_docs",
                 persist_directory: str = "./chroma_db",
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Args:
            collection_name: Tên collection trong ChromaDB
            persist_directory: Thư mục lưu ChromaDB
            model_name: Tên model embedding
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Khởi tạo ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Tạo hoặc lấy collection
        # ChromaDB tự động xử lý embedding nếu ta không cung cấp
        # Nhưng ở đây ta sẽ tự tạo embedding để hiểu rõ quy trình
        # 
        # QUAN TRỌNG: Chỉ định distance metric là "cosine" cho semantic search
        # - cosine: Đo góc giữa 2 vectors (tốt cho embeddings)
        # - l2: Khoảng cách Euclidean (không phù hợp cho embeddings)
        # - ip: Inner product (dùng khi vectors đã normalize)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "Mini-RAG document collection",
                "hnsw:space": "cosine"  # Sử dụng cosine similarity
            }
        )
        
        # Khởi tạo embedding model
        print(f"📥 Đang tải model embedding: {model_name}")
        print("   Model này được chọn vì:")
        print("   - Hỗ trợ đa ngôn ngữ (multilingual)")
        print("   - Kích thước nhỏ gọn (MiniLM)")
        print("   - Tốt cho việc tìm kiếm ngữ nghĩa")
        self.embedding_model = SentenceTransformer(model_name)
        print("✅ Model đã sẵn sàng!")
        
        # Khởi tạo các component
        self.loader = DocumentLoader()
        self.chunker = TextChunker()
    
    def ingest_document(self, file_path: str):
        """
        Xử lý một tài liệu: load -> chunk -> embed -> store
        Args:
            file_path: Đường dẫn đến tài liệu
        """
        print(f"\n📄 Đang xử lý: {file_path}")
        
        # Bước 1: Load document
        print("   1️⃣ Đọc nội dung...")
        text = self.loader.load_document(file_path)
        print(f"      ✓ Đã đọc {len(text)} ký tự")
        
        # Bước 2: Chunk text
        print("   2️⃣ Chia nhỏ văn bản...")
        chunks = self.chunker.chunk_text(text, Path(file_path).name)
        print(f"      ✓ Tạo {len(chunks)} chunks")
        
        # Bước 3: Tạo embeddings
        print("   3️⃣ Tạo embeddings...")
        chunk_contents = [chunk['content'] for chunk in chunks]
        embeddings = self.embedding_model.encode(
            chunk_contents,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        print(f"      ✓ Embedding shape: {embeddings.shape}")
        
        # Bước 4: Lưu vào ChromaDB
        print("   4️⃣ Lưu vào ChromaDB...")
        ids = [chunk['id'] for chunk in chunks]
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings.tolist()
        )
        print("      ✅ Hoàn tất!")
    
    def ingest_directory(self, directory_path: str):
        """
        Xử lý tất cả tài liệu trong một thư mục
        Args:
            directory_path: Đường dẫn đến thư mục
        """
        directory = Path(directory_path)
        
        # Tìm tất cả file hỗ trợ
        supported_extensions = ['.pdf', '.docx', '.txt']
        files = []
        for ext in supported_extensions:
            files.extend(directory.glob(f'*{ext}'))
        
        if not files:
            print(f"⚠️ Không tìm thấy tài liệu nào trong {directory_path}")
            return
        
        print(f"\n🔄 Tìm thấy {len(files)} tài liệu")
        
        # Xử lý từng file
        for file_path in files:
            try:
                self.ingest_document(str(file_path))
            except Exception as e:
                print(f"❌ Lỗi khi xử lý {file_path}: {e}")
        
        # Thông tin tổng kết
        print(f"\n{'='*60}")
        print(f"✅ HOÀN TẤT INGEST")
        print(f"   Tổng số documents trong collection: {self.collection.count()}")
        print(f"   Collection: {self.collection_name}")
        print(f"   Database: {self.persist_directory}")
        print(f"{'='*60}\n")


def main():
    """Hàm main để chạy ingest pipeline"""
    
    print("="*60)
    print("🚀 MINI-RAG INGESTION PIPELINE")
    print("="*60)
    
    # Khởi tạo RAG Ingester
    ingester = RAGIngester(
        collection_name="my_docs",
        persist_directory="./chroma_db",
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    # Đường dẫn đến thư mục chứa tài liệu
    data_directory = "./data"
    
    # Kiểm tra thư mục data có tồn tại không
    if not os.path.exists(data_directory):
        print(f"\n⚠️ Thư mục {data_directory} không tồn tại!")
        print("   Đang tạo thư mục...")
        os.makedirs(data_directory)
        print(f"   ✅ Đã tạo thư mục {data_directory}")
        print(f"   📝 Vui lòng thêm file PDF, DOCX hoặc TXT vào thư mục này")
        print(f"   💡 Sau đó chạy lại script này")
        return
    
    # Ingest tất cả tài liệu
    ingester.ingest_directory(data_directory)


if __name__ == "__main__":
    main()
