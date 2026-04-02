from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings


from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_ollama import ChatOllama


llm = ChatOllama(model="llama3")

file_path = "/home/user/Downloads/BNS2023.pdf"
loader = PyPDFLoader(file_path)


docs = loader.load()

print(len(docs))


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(docs)

print(len(texts))

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en"
)

text_strings = [doc.page_content for doc in texts]



client = QdrantClient("http://localhost:6333") # Connect to existing Qdrant instance


vector_size = len(embeddings.embed_query("sample text"))
print(f"Vector size: {vector_size}")

if not client.collection_exists("test"):
    client.create_collection(
        collection_name="test",
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
    )
vector_store = QdrantVectorStore(
    client=client,
    collection_name="test",
    embedding=embeddings,
)

vector_store.add_documents(texts)

query = input("Enter your query: ")
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

results = retriever.invoke(query)

def build_prompt(query, docs):
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a legal assistant. Answer the question based ONLY on the context below.

Context:
{context}

Question:
{query}

Answer clearly and concisely:
"""
    return prompt


prompt = build_prompt(query, results)

response = llm.invoke(prompt)

print("\n🧠 Answer:\n")
print(response.content)

