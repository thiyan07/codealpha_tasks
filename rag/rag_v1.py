import fitz
import faiss
import ollama
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def read_pdf(file_path):
    doc = fitz.open(file_path)

    text = ""

    for page in doc:
        text += page.get_text() + "\n"

    return text


def split_text(text):
    chunks = []

    for i in range(0, len(text), 100):
        chunk = text[i:i+100]
        chunks.append(chunk)

    return chunks


text = read_pdf("/home/thiyan/projects/rag/magic.pdf")

chunks = split_text(text)

embeddings = model.encode(chunks)

index = faiss.IndexFlatL2(384)

index.add(embeddings)
while True:
    query = input("Ask a question: ")
    if query.lower() == "exit":
        break
    query_embedding = model.encode([query])

    D, I = index.search(query_embedding, 3)

    context = ""

    for i in I[0]:
        context += chunks[i] + "\n"

    prompt = f"""
Use only the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model="qwen3:8b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print(response["message"]["content"])
    