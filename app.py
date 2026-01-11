from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from rag import chain

app=FastAPI()

class qrequest(BaseModel):
    question:str

class qresponse(BaseModel):
    answer:str

rag_chain=chain

@app.post('/query',response_model=qresponse)
def query(req:qrequest):
    try:
        answer=rag_chain.invoke(req.question)
        return{'answer':answer}
    except:
        raise HTTPException(status_code=500,detail='there has been some error , please retry')

