import os
import sys
import warnings

# 屏蔽无关的警告信息
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import chromadb
from sentence_transformers import SentenceTransformer

# 强制 UTF-8 编码
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "my_vector_db")


def init_rag():
    """初始化RAG引擎（模型和数据库）"""
    print(">>> System: Loading Model and Database... Please wait.")
    model = SentenceTransformer('BAAI/bge-large-zh-v1.5')
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_collection(name="instrument_standards")
    print(">>> System: RAG Engine Ready.")
    return model, collection


def query_rag(target, model, collection):
    """
    执行RAG查询
    
    Args:
        target: 查询的仪表名称或关键词
        model: SentenceTransformer 模型实例
        collection: Chroma 集合实例
    
    Returns:
        dict: {'found': bool, 'name': str, 'content': str, 'error': str}
              如果找到结果 found=True，包含 name 和 content
              如果未找到 found=False，error 信息可选
    """
    try:
        # 检索过程
        instruction = "为这个句子生成表示以用于检索相关文章："
        query_embedding = model.encode(instruction + target, normalize_embeddings=True, show_progress_bar=False).tolist()
        results = collection.query(query_embeddings=[query_embedding], n_results=1)

        if results['documents'] and len(results['documents'][0]) > 0:
            name = results['metadatas'][0][0]['name']
            content = results['documents'][0][0]
            return {'found': True, 'name': name, 'content': content}
        else:
            return {'found': False, 'error': 'No matching standard found.'}
            
    except Exception as e:
        return {'found': False, 'error': str(e)}


def print_result(result):
    """打印查询结果"""
    if result['found']:
        print("\n" + "="*60)
        print(f"MATCHED: {result['name']}")
        print("-" * 60)
        print(result['content'])
        print("="*60 + "\n")
    else:
        print(f">>> {result['error']}")


def main():
    print("-" * 50)
    model, collection = init_rag()

    while True:
        try:
            # 使用简单的英文提示，确保输入不卡顿
            target = input("\n[QUERY] Enter Instrument Name (or 'q' to quit): ")
            
            if target.lower() == 'q':
                print(">>> Exiting system.")
                break
            
            if not target.strip():
                continue

            result = query_rag(target, model, collection)
            print_result(result)
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f">>> Error: {e}")

if __name__ == "__main__":
    # main()
    # os._exit(0)
    result = query_rag("压力表", *init_rag())
    print(result)