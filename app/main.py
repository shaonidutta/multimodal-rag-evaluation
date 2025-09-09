from fastapi import FastAPI, File, HTTPException, Request, Depends, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials   
from pydantic import BaseModel
import uvicorn
from app.rag_pipeline import graph
import os
import json
import requests
from typing import List, Dict


app = FastAPI()

bearer_scheme = HTTPBearer()

@app.get("/")
async def root():
    return {"message": "Hello World"}

class rag_request(BaseModel):
    query: str

# rag api
@app.post("/query")
async def rag(rag_request: rag_request):
    # get request body
    request_body = rag_request.dict()
    # get query
    query = request_body["query"]
    # run rag pipeline
    state = {"question": query}
    result = graph.invoke(state)
    answer = result["context"]
    # return result
    return answer

@app.get("/documents")
async def get_documents():
    return {"documents": ["attention-is-all-you-need-1hodz0wcqb.pdf"]}

# api for uploading documents, provide parameters which is name and file
@app.post("/documents/upload")
async def upload_documents(name: str, file: UploadFile = File(...)):
    # save file
    with open(f"app/{file.filename}", "wb") as buffer:
        buffer.write(await file.read())
    return {"filename": file.filename}

# system status
@app.post("/health")
async def health():
    return {"status": "OK"}



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)



