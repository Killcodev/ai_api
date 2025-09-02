import os
import json
import threading
from typing import List, Optional, Dict, Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer,
)

# ---------------------------
# Config
# ---------------------------

MODEL_ID = os.getenv("MODEL_ID", "CYFRAGOVPL/PLLuM-12B-nc-instruct")
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE", "1") == "1"
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "0") == "1"    # requires bitsandbytes installed
DEVICE_MAP = os.getenv("DEVICE_MAP", "cuda")            # e.g. "auto" or "cuda"
MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "8192"))  # prevent prompt blowups

app = FastAPI(title="HF Transformers Chat API", version="1.0.0")

tokenizer = None
model = None


def pick_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


# ---------------------------
# Schemas
# ---------------------------

class Message(BaseModel):
    role: str = Field(..., description="one of: system|user|assistant")
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    stream: bool = False
    stop: Optional[List[str]] = None
    # OpenAI-compat shims (optional):
    model: Optional[str] = None

class ChatResponse(BaseModel):
    model: str
    response: str
    prompt_tokens: int
    completion_tokens: int


# ---------------------------
# Model init
# ---------------------------

@app.on_event("startup")
def load_model():
    global tokenizer, model
    dtype = pick_dtype()

    tok_kwargs = dict(use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)

    model_kwargs: Dict[str, Any] = dict(
        torch_dtype=dtype,
        device_map=DEVICE_MAP,
        trust_remote_code=TRUST_REMOTE_CODE,
    )

    if LOAD_IN_4BIT:
        # bitsandbytes quantization (pip install bitsandbytes >= 0.43)
        model_kwargs.update(
            dict(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)

    # Some tokenizers don’t have a pad token; align with eos for generation.
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Lower CPU threads to avoid oversubscription when CPU-only
    if not torch.cuda.is_available():
        try:
            torch.set_num_threads(max(1, os.cpu_count() // 2))
        except Exception:
            pass


# ---------------------------
# Utilities
# ---------------------------

def build_prompt(messages: List[Message]) -> str:
    """
    Prefer the model's chat template if available.
    Fallback: simple 'role: content' transcript ending with 'assistant:'.
    """
    roles = {"system", "user", "assistant"}
    for m in messages:
        if m.role not in roles:
            raise HTTPException(status_code=400, detail=f"Invalid role: {m.role}")

    if hasattr(tokenizer, "apply_chat_template"):
        # Convert to the expected format for chat templates
        chat_like = [{"role": m.role, "content": m.content} for m in messages]
        return tokenizer.apply_chat_template(
            chat_like, tokenize=False, add_generation_prompt=True
        )

    # Fallback prompt format
    lines = []
    for m in messages:
        header = "System" if m.role == "system" else ("User" if m.role == "user" else "Assistant")
        lines.append(f"{header}: {m.content}")
    lines.append("Assistant:")
    return "\n".join(lines)


def tokenize_input(text: str):
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[-1] > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt too long ({inputs['input_ids'].shape[-1]} tokens). Limit: {MAX_INPUT_TOKENS}.",
        )
    # Move to model device
    for k, v in inputs.items():
        inputs[k] = v.to(model.device)
    return inputs


def gen_kwargs_from_request(req: ChatRequest) -> Dict[str, Any]:
    do_sample = req.temperature is not None and req.temperature > 0
    kwargs = dict(
        max_new_tokens=req.max_new_tokens,
        do_sample=do_sample,
        temperature=max(0.0, min(req.temperature, 2.0)),
        top_p=max(0.0, min(req.top_p, 1.0)),
        repetition_penalty=max(1.0, req.repetition_penalty),
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # custom stops handled post-hoc during decoding in streaming; for non-stream just rely on eos
    return kwargs


def strip_stop(text: str, stops: Optional[List[str]]) -> str:
    if not stops:
        return text
    for s in stops:
        idx = text.find(s)
        if idx != -1:
            text = text[:idx]
            break
    return text


# ---------------------------
# Endpoints
# ---------------------------

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "device": str(model.device)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    prompt = build_prompt(req.messages)
    inputs = tokenize_input(prompt)
    input_len = inputs["input_ids"].shape[-1]

    gen_kwargs = gen_kwargs_from_request(req)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)[0]

    completion_ids = output_ids[input_len:]
    text = tokenizer.decode(completion_ids, skip_special_tokens=True)
    text = strip_stop(text, req.stop)

    return ChatResponse(
        model=MODEL_ID,
        response=text,
        prompt_tokens=input_len,
        completion_tokens=int(completion_ids.shape[-1]),
    )


@app.post("/chat_stream")
def chat_stream(req: ChatRequest):
    """
    Server-Sent Events (SSE) streaming endpoint.
    Yields JSON lines: {"delta": "..."} and a final {"event": "end", "usage": {...}}.
    """
    prompt = build_prompt(req.messages)
    inputs = tokenize_input(prompt)
    input_len = inputs["input_ids"].shape[-1]
    gen_kwargs = gen_kwargs_from_request(req)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        decode_kwargs={"skip_special_tokens": True},
    )

    # Run generation in a background thread so we can iterate the streamer.
    def _generate():
        with torch.inference_mode():
            model.generate(**inputs, streamer=streamer, **gen_kwargs)

    thread = threading.Thread(target=_generate)
    thread.start()

    def sse_events():
        try:
            for token_text in streamer:
                token_text = strip_stop(token_text, req.stop)
                if token_text == "":
                    continue
                yield f"data: {json.dumps({'delta': token_text}, ensure_ascii=False)}\n\n"
                # If a stop was hit, end early
                if req.stop and any(token_text.endswith(s) for s in req.stop):
                    break
        finally:
            thread.join()
        # Final usage summary (best-effort; we don't have exact token counts from streaming)
        yield f"data: {json.dumps({'event': 'end', 'model': MODEL_ID})}\n\n"

    return StreamingResponse(sse_events(), media_type="text/event-stream")
