from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline
from langchain_core.documents import Document
import numpy as np

class SimpleVectorStore:
    def __init__(self, documents, vectors, embeddings):
        self.documents = documents
        self.vectors = vectors
        self.embeddings = embeddings

    @classmethod
    def from_documents(cls, documents, embeddings):
        texts = [doc.page_content for doc in documents]
        vectors = embeddings.embed_documents(texts)
        return cls(documents, np.array(vectors, dtype=float), embeddings)

    def similarity_search(self, query, k=5):
        query_vector = np.array(self.embeddings.embed_query(query), dtype=float)
        if query_vector.ndim != 1:
            query_vector = query_vector.flatten()

        document_norms = np.linalg.norm(self.vectors, axis=1)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0 or np.any(document_norms == 0):
            scores = np.zeros(len(self.vectors))
        else:
            scores = self.vectors.dot(query_vector) / (document_norms * query_norm + 1e-10)

        best_indices = np.argsort(-scores)[:k]
        return [self.documents[i] for i in best_indices]


def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_text(documents, chunk_size=500, chunk_overlap=50):
    chunks = []
    for document in documents:
        text = document.page_content
        metadata = getattr(document, "metadata", {}) or {}
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            chunk_meta = dict(metadata)
            chunk_meta["source"] = metadata.get("source", "")
            chunks.append(Document(page_content=chunk_text, metadata=chunk_meta))
            start += chunk_size - chunk_overlap
    return chunks


def create_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def create_vector_store(embeddings, documents):
    return SimpleVectorStore.from_documents(documents, embeddings)


def load_llm():
    return pipeline("text-generation", model="google/flan-t5-base", max_length=512)


def main(pdf_path, query):
    documents = load_pdf(pdf_path)
    chunks = split_text(documents)
    embeddings = create_embeddings()
    db = create_vector_store(embeddings, chunks)
    llm = load_llm()

    docs = db.similarity_search(query, k=5)
    context = "\n".join([doc.page_content for doc in docs])
    prompt = f"Answer the question based on the following context:\n{context}\nQuestion: {query}\nAnswer:"
    response = llm(prompt)
    return response[0]["generated_text"], docs