import pdfplumber
def load_text():
    with pdfplumber.open('data/NVIDIA_Financial_Statements_RAG_Practice.pdf') as f:
        for i,page in enumerate(f.pages):
            text=page.extract_text()
    return text



