from __future__ import annotations
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .schema import ChatRequest, ChatResponse, HealthResponse
from .agent import ShlAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl_agent.main")

app = FastAPI(title="SHL Conversational Assessment Recommender", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent = ShlAgent()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    try:
        result = _agent.handle(messages)
    except Exception:
        logger.exception("Agent failed, returning safe fallback")
        result = {
            "reply": "Sorry, I hit an internal error processing that. Could you rephrase your request "
                     "about the role or assessments you're looking for?",
            "recommendations": [],
            "end_of_conversation": False,
        }
    return ChatResponse(**result)


@app.get("/")
def root():
    return {"service": "shl-assessment-recommender", "endpoints": ["/health", "/chat (POST)"]}
