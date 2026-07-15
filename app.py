import os
import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from rag import rag_system

# Configure logging
logger = logging.getLogger("App")

app = FastAPI(
    title="NVIDIA Financial RAG Chatbot",
    description="A professional RAG assistant designed to query mock NVIDIA financial statement PDFs.",
    version="1.0.0"
)

# API schemas
class qrequest(BaseModel):
    question: str

class SourceDetail(BaseModel):
    id: int
    page: int
    content: str

class qresponse(BaseModel):
    answer: str
    sources: Optional[List[SourceDetail]] = None

@app.on_event("startup")
def startup_event():
    """Triggers background initialization of models when server starts."""
    logger.info("Server started. Initiating background RAG setup...")
    rag_system.start_initialization()

@app.get("/", response_class=HTMLResponse)
def get_index():
    """Serves the professional HTML frontend dashboard."""
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse(
        status_code=404,
        content="""
        <html>
            <body style="font-family: sans-serif; text-align: center; padding-top: 100px; background: #0b0f19; color: #fff;">
                <h1>NVIDIA Financial statements RAG Bot API</h1>
                <p style="color: #64748b;">Frontend dashboard file not found in 'static/index.html'.</p>
                <p style="color: #64748b;">API is running. POST requests to <code>/query</code> or check status at <a href="/status" style="color: #76b900;">/status</a>.</p>
            </body>
        </html>
        """
    )

@app.get("/status")
def get_status():
    """Returns the initialization status of the RAG pipeline."""
    return {
        "status": rag_system.status,
        "initialized": rag_system.initialized,
        "error": rag_system.error_message
    }

@app.post('/query', response_model=qresponse)
def query(req: qrequest):
    """Answers financial questions using retrieved PDF context."""
    if not rag_system.is_ready():
        raise HTTPException(
            status_code=503,
            detail=f"RAG system is not ready. Current status: {rag_system.status}. Error: {rag_system.error_message or 'Still loading'}"
        )
    try:
        result = rag_system.query(req.question)
        return qresponse(
            answer=result["answer"],
            sources=result["sources"]
        )
    except Exception as e:
        logger.exception("Error executing RAG query")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while answering your question: {str(e)}"
        )
