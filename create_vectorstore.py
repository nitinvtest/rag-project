import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def create_vectorstore():
    # 1. Load all PDFs
    pdf_folder = "document"
    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    
    all_docs = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(os.path.join(pdf_folder, pdf_file))
        documents = loader.load()
        all_docs.extend(documents)
    
    # 2. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(all_docs)
    
    # 3. Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Create and save FAISS index
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("java_interview_faiss")
    return len(chunks)

if __name__ == "__main__":
    print("Creating new vectorstore...")
    num_chunks = create_vectorstore()
    print(f"✅ Vectorstore created with {num_chunks} chunks")
