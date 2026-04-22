from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings


from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_ollama import ChatOllama
from collections import defaultdict


llm = ChatOllama(model="llama3")

file_path = "/home/user/Downloads/BNS2023.pdf"
loader = PyPDFLoader(file_path)

def reciprocal_rank_fusion(results, k=60):
    scores = defaultdict(float)

    for docs in results:
        for rank, doc in enumerate(docs):
            scores[doc.page_content] += 1 / (rank + k)

    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # return top docs
    return [doc for doc, _ in sorted_docs[:5]]

def rewrite_query(query):
    prompt = f"""
    Rewrite the query to be more specific and retrieval-friendly.
    Query: {query}
    Rewritten Query:
    """
    return llm.invoke(prompt).content.strip()


def expand_query(query):
    prompt = f"""
    Generate 3 different search queries related to:
    {query}
    """
    response = llm.invoke(prompt).content
    return [q.strip() for q in response.split("\n") if q.strip()]

def hyde_query(query):
    prompt = f"""
    Write a detailed answer for the question:
    {query}
    """
    hypothetical_doc = llm.invoke(prompt).content
    return hypothetical_doc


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

queries = []

queries.append(query)
queries.append(rewrite_query(query))
queries.extend(expand_query(query))
queries.append(hyde_query(query))


retriever = vector_store.as_retriever(search_kwargs={"k": 3})

all_results = []

for q in queries:
    docs = retriever.invoke(q)
    all_results.append(docs)

print(f"\nRetrieved {len(all_results)} sets of documents from {len(queries)} queries.")
print(f"Retrieved documents: {all_results}")

fused_docs = reciprocal_rank_fusion(all_results)

final_context = "\n\n".join(fused_docs)

def build_prompt(query, context):
    return f"""
        You are a legal expert.

        Answer ONLY using the context below.

        Context:
        {context}

        Question:
        {query}

        Answer clearly with legal reasoning:
        """


prompt = build_prompt(query, final_context)

response = llm.invoke(prompt)

print("\n🧠 Answer:\n")
print(response.content)

