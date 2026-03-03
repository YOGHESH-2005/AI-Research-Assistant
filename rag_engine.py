import os
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI

DATA_PATH = "data"

model = SentenceTransformer("all-MiniLM-L6-v2")

client = OpenAI()


def load_pdfs():

    documents = []

    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):

            reader = PdfReader(os.path.join(DATA_PATH, file))

            for page in reader.pages:
                documents.append(page.extract_text())

    return documents


def create_embeddings(texts):

    embeddings = model.encode(texts)

    return np.array(embeddings)


def build_vector_store():

    texts = load_pdfs()

    embeddings = create_embeddings(texts)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    faiss.write_index(index, "vectorstore/index.faiss")

    with open("vectorstore/texts.txt", "w", encoding="utf8") as f:
        for t in texts:
            f.write(t.replace("\n", " ") + "\n")



def load_vector_store():

    index = faiss.read_index("vectorstore/index.faiss")

    with open("vectorstore/texts.txt", "r", encoding="utf8") as f:
        texts = f.readlines()

    return index, texts



def ask_question(question):

    index, texts = load_vector_store()

    query_vector = model.encode([question])

    D, I = index.search(query_vector, 3)

    context = ""

    for i in I[0]:
        context += texts[i]

    prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content