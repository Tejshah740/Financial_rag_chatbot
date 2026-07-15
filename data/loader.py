import pdfplumber
from langchain_core.documents import Document

def load_text():
    full_text = []
    with pdfplumber.open('data/NVIDIA_Financial_Statements_RAG_Practice.pdf') as f:
        for page in f.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)
    return "\n\n".join(full_text)

def load_documents():
    docs = []
    with pdfplumber.open('data/NVIDIA_Financial_Statements_RAG_Practice.pdf') as f:
        for i, page in enumerate(f.pages):
            text = page.extract_text()
            if text:
                docs.append(Document(page_content=text, metadata={"page": i + 1}))
    return docs

