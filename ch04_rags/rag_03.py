from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib


model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                              encode_kwargs={"normalize_embeddings": True})

vectorstore = Chroma(
    persist_directory="./chroma",
    embedding_function=model,
    collection_name="medical_data",
    collection_metadata={"hnsw:space": "cosine"})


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
        for i, chunk in enumerate(results):
            print(f"----- Chunk {i + 1} -----")
            print(f"Score: {chunk[1]:.3f}")
            print(
                f"Metadata: source {chunk[0].metadata['source']}, page {chunk[0].metadata['page']}")
            print(f"Content: {chunk[0].page_content[:200]}\n")


if __name__ == "__main__":
    main()
