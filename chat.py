from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import numpy as np
import torch


# ---------------- VECTOR STORE ---------------- #

class SimpleVectorStore:

    def __init__(self, documents, vectors, embeddings):
        self.documents = documents
        self.vectors = vectors
        self.embeddings = embeddings

    @classmethod
    def from_documents(cls, documents, embeddings):

        texts = [doc.page_content for doc in documents]

        vectors = embeddings.embed_documents(texts)

        return cls(
            documents,
            np.array(vectors, dtype=float),
            embeddings
        )

    def similarity_search(self, query, k=5):

        query_vector = np.array(
            self.embeddings.embed_query(query),
            dtype=float
        )

        if query_vector.ndim != 1:
            query_vector = query_vector.flatten()

        document_norms = np.linalg.norm(self.vectors, axis=1)

        query_norm = np.linalg.norm(query_vector)

        if query_norm == 0 or np.any(document_norms == 0):
            scores = np.zeros(len(self.vectors))
        else:
            scores = self.vectors.dot(query_vector) / (
                document_norms * query_norm + 1e-10
            )

        best_indices = np.argsort(-scores)[:k]

        return [self.documents[i] for i in best_indices]


# ---------------- PDF LOADING ---------------- #

def load_pdf(file_path):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    return documents


# ---------------- TEXT SPLITTING ---------------- #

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

            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=chunk_meta
                )
            )

            start += chunk_size - chunk_overlap

    return chunks


# ---------------- EMBEDDINGS ---------------- #

def create_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


# ---------------- VECTOR STORE ---------------- #

def create_vector_store(embeddings, documents):

    return SimpleVectorStore.from_documents(
        documents,
        embeddings
    )


# ---------------- LOAD LLM ---------------- #

def load_llm():

    model_name = "google/flan-t5-base"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32
    )

    model.to(device)

    model.eval()

    return tokenizer, model, device


# ---------------- GENERATE RESPONSE ---------------- #

def generate_response(
    tokenizer,
    model,
    device,
    prompt,
    max_length=256
):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    input_ids = inputs["input_ids"].to(device)

    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():

        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2
        )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return response


# ---------------- MAIN FUNCTION ---------------- #

def main(pdf_path, query):

    # Load PDF
    documents = load_pdf(pdf_path)

    # Split into chunks
    chunks = split_text(documents)

    # Create embeddings
    embeddings = create_embeddings()

    # Create vector database
    db = create_vector_store(
        embeddings,
        chunks
    )

    # Load LLM
    tokenizer, model, device = load_llm()

    # Similarity search
    docs = db.similarity_search(query, k=5)

    # Context creation
    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    # Prompt
    prompt = f"""
    You are an intelligent PDF assistant.

    Read the context carefully and answer clearly in simple English.

    If the user asks for a summary of the PDF,
    give a short overview of the document.

    Context:
    {context}

    Question:
    {query}

    Helpful Answer:
    """

    # Generate answer
    response = generate_response(
        tokenizer,
        model,
        device,
        prompt
    )

    return response, docs