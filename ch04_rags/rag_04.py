import dotenv
from opentelemetry import context
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib
import dotenv
import os
from openai import OpenAI


dotenv.load_dotenv()

client = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1")

model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                              encode_kwargs={"normalize_embeddings": True})

vectorstore = Chroma(
    persist_directory="./chroma",
    embedding_function=model,
    collection_name="medical_data",
    collection_metadata={"hnsw:space": "cosine"})


def llm(query, context):
    system_prompt = f'''You are a medical information assistant. Answer the user's question using ONLY
    the provided source documents below.

      Rules you must follow:
      1. Base your answer ONLY on the provided sources — do not use outside knowledge
      2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
      this question."
      3. Cite sources using [Source N] notation whenever you use information from them
      4. If sources contradict each other, mention the contradiction
      5. Be concise — answer in 3-5 sentences unless the question requires more detail
      6. Never speculate or make assumptions beyond what the sources say

      Sources:
      {context}'''
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.7
    )
    return response.choices[0].message.content


def generate_document_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def read_pdf(file_path):
    reader = PdfReader(file_path)
    docs = []
    for i, page in enumerate(reader.pages):
        document = Document(page_content=page.extract_text(),
                            metadata={"source": file_path, "page": i + 1})
        docs.append(document)
    return docs


def main():
    docs = read_pdf("symptoms.pdf")
    print(f"Number of documents: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10)

    chunks = splitter.split_documents(docs)

    generated_ids = generate_document_id(chunks)
    print(f"Generated document IDs: {generated_ids[0]}")

    vectorstore.add_documents(chunks, ids=generated_ids)

    while True:
        user_input = input("Ask something: type 'q' to quit: ").strip().lower()

        if user_input == "q":
            print("Exiting the chat bot. Goodbye!")
            break

        results = vectorstore.similarity_search_with_score(user_input, k=3)

        parts = []
        for i, (doc, score) in enumerate(results):
            parts.append(
                f"[Source {i + 1} | Page {doc.metadata.get('page', '?')} | Score: {score:.3f} \n {doc.page_content}]")

        context = "\n\n-------\n\n".join(parts)
        print(f"Context for LLM:\n{context}\n")
        print("===============================\n")
        answer = llm(user_input, context)
        print(f"Answer:\n{answer}\n")


if __name__ == "__main__":
    main()
