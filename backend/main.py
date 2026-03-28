from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator
import uvicorn
from rag_engine import answer

app = FastAPI(
    title="Workshop Carnival Chatbot API",
    version="1.0.0",
    description="RAG-powered chatbot for Workshop Carnival 2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://0.0.0.0:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def validate_message(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Message cannot be empty")
        if len(v) > 500:
            raise ValueError("Message too long")
        return v


class ChatResponse(BaseModel):
    reply: str
    status: str = "ok"


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    print(f"[api] Unhandled exception: {type(exc).__name__}: {exc}")
    return JSONResponse(
        status_code=200,
        content={"reply": "Something went wrong. Please try again.", "status": "error"},
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": "gemini-2.5-flash", "vectors": 46}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    print(f"[api] Incoming message: {req.message}")
    try:
        reply = answer(req.message)
    except Exception as e:
        print(f"[api] answer() raised {type(e).__name__}: {e}")
        reply = "I couldn't process that. Please try again."
    print(f"[api] Reply length: {len(reply)} chars")
    return ChatResponse(reply=reply)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)