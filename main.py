from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import SystemMessage, HumanMessage
from llm import get_llm

app = FastAPI()

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    model_used: str
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    llm = get_llm()                             
    messages = [
        SystemMessage(content="You are SchemeSarthi, a helpful assistant that finds Indian government schemes matching the user's needs"), 
        HumanMessage(content=request.question),   
    ]
    response = llm.invoke(messages)          
    return AskResponse(answer=response.content, model_used="llama-3.3-70b-versatile")