import os
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 設定変数 ---

# 1. AIフレームワーク: LangChain (コード全体で使用)
# 2. LLMモデル (Ollamaで利用可能なモデル名)
LLM_MODEL_NAME = "gpt-oss:20b"
# 3. Embeddingモデル (Ollamaで利用可能なモデル名)
# ⚠️ 注意: OllamaでEmbeddingとして使用する場合、モデルはEmbeddingの用途に適している必要があります。
EMBEDDING_MODEL_NAME = "kun432/cl-nagoya-ruri-large:337m" 
# 4. VectorStore: FAISS (コード内で使用)
# 5. RAGファイル: test.txt (同じフォルダに保存)
DOCUMENT_PATH = "test.txt"
# 6. プロンプト (変数として宣言)
RAG_PROMPT_QUERY = (
    "ドキュメントの中で自然科学に関するセンテンスを抜き出して、リストにしてください。"
)
# OllamaサーバーのURL (デフォルトは http://localhost:11434)
OLLAMA_BASE_URL = "http://localhost:11434"

# --- メイン処理 ---

def process_document_with_rag_ollama():
    """
    Ollamaを使用してRAGプロセスを実行し、プロンプトに基づいてドキュメントから情報を抽出します。
    """
    try:
        print(f"📄 ドキュメントをロード中: {DOCUMENT_PATH}")
        # 1. ドキュメントのロード
        loader = TextLoader(DOCUMENT_PATH, encoding="utf-8")
        documents = loader.load()

        # 2. テキストの分割
        print("✂️ テキストをチャンクに分割中...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_documents(documents)

        # 3. Embeddingモデルの準備 (Ollama)
        print(f"🧠 Embeddingモデルをロード中 (Ollama): {EMBEDDING_MODEL_NAME}")
        # OllamaEmbeddings を使用
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL_NAME,
            base_url=OLLAMA_BASE_URL
        )

        # 4. FAISS VectorStoreの作成
        print("💾 FAISS VectorStoreを作成中...")
        vectorstore = FAISS.from_documents(splits, embeddings)
        retriever = vectorstore.as_retriever()
        print("✅ VectorStoreの準備が完了しました。")

        # 5. LLMのロード (Ollama)
        print(f"🤖 LLMモデルをロード中 (Ollama): {LLM_MODEL_NAME}")
        # Ollama LLM を使用
        llm = Ollama(
            model=LLM_MODEL_NAME,
            base_url=OLLAMA_BASE_URL
        )

        # 6. RAGチェーンの構築
        
        # プロンプトの定義
        prompt = ChatPromptTemplate.from_template(
            """
            あなたは与えられたコンテキストから質問に関連する情報を抽出する専門家です。
            以下のコンテキストのみを使用して、質問に正確に答えてください。
            
            <context>
            {context}
            </context>
            
            質問: {input}
            """
        )

        # ドキュメントを結合するチェーン
        document_chain = create_stuff_documents_chain(llm, prompt)
        
        # 検索（Retriever）とドキュメント結合（Stuff）を組み合わせたRAGチェーン
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        # 7. RAGの実行
        print("\n--- RAG実行開始 ---")
        print(f"💡 プロンプト: {RAG_PROMPT_QUERY}")
        
        response = retrieval_chain.invoke({"input": RAG_PROMPT_QUERY})
        
        # 8. 結果の表示
        print("\n--- 結果 ---")
        print(response["answer"])
        print("\n--------------------")
        
    except FileNotFoundError:
        print(f"❌ エラー: ファイルが見つかりません。'{DOCUMENT_PATH}' が同じディレクトリに存在するか確認してください。")
    except Exception as e:
        print(f"致命的なエラーが発生しました: {e}")
        print(f"Ollamaサーバー（{OLLAMA_BASE_URL}）が起動しているか、指定したモデル名が正しいか確認してください。")

# スクリプト実行
if __name__ == "__main__":
    process_document_with_rag_ollama()