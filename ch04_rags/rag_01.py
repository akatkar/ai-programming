from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                              encode_kwargs={"normalize_embeddings": True})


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
    # Print first 100 characters of the first document
    print(f"First document content: {docs[0]}")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10)

    chunks = splitter.split_documents(docs)
    print(f"Number of chunks: {len(chunks)}")
    # Print first 100 characters of the first chunk
    print(f"First chunk content: {chunks[0]}")

    vectors = model.embed_documents([chunk.page_content for chunk in chunks])
    print(f"Number of embeddings: {len(vectors)}")


if __name__ == "__main__":
    main()
