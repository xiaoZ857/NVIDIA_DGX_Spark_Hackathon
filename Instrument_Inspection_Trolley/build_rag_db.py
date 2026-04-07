import os
import sys
import shutil
import warnings

# 屏蔽无关警告
warnings.filterwarnings("ignore")

# 强制 UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from sentence_transformers import SentenceTransformer
import chromadb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "my_vector_db")

def build():
    # 1. 彻底删除旧数据库文件夹，防止数据混乱
    if os.path.exists(DB_PATH):
        print(">>> System: Cleaning old database...")
        shutil.rmtree(DB_PATH)

    # 2. 加载模型
    print(">>> System: Loading Embedding Model...")
    model = SentenceTransformer('BAAI/bge-large-zh-v1.5')

    # 3. 准备数据
    file_list = [
        {"id": "ID_PRESSURE", "file": "chunk1_spring_pressure.md", "name": "Spring Pressure Gauge"},
        {"id": "ID_FLOWMETER", "file": "chunk2_flowmeter.md", "name": "Flow Measurement"},
        {"id": "ID_DIGITAL", "file": "chunk3_digital_power.md", "name": "Digital Power Meter"}
    ]

    documents = []
    metadatas = []
    ids = []

    for item in file_list:
        file_path = os.path.join(BASE_DIR, item["file"])
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append(content)
                metadatas.append({"name": item["name"]})
                ids.append(item["id"])
                print(f"    [OK] Read: {item['file']}")
        else:
            print(f"    [Error] Missing: {item['file']}")

    if not documents:
        print(">>> Error: No documents found!")
        return

    # 4. 向量化
    print(">>> System: Vectorizing documents...")
    doc_embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=False).tolist()

    # 5. 存入数据库
    print(">>> System: Saving to ChromaDB...")
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma_client.create_collection(name="instrument_standards")

    collection.add(
        ids=ids,
        embeddings=doc_embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print("-" * 50)
    print(f">>> SUCCESS: Database built with {len(documents)} instruments.")
    print(">>> THE SCRIPT WILL NOW AUTO-EXIT.")
    print("-" * 50)

if __name__ == "__main__":
    build()
    # 运行完自动退出进程
    os._exit(0)