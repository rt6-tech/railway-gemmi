import asyncio
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel, Field

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Set it in your .env file or environment.")

client = genai.Client(api_key=API_KEY)


# ---------------------------------------------------------------------------
# Capability Detection (Preserved from CLI)
# ---------------------------------------------------------------------------
def detect_capabilities(model: Any) -> list[str]:
    blob = " ".join([
        str(getattr(model, "name", "") or ""),
        str(getattr(model, "display_name", "") or ""),
        str(getattr(model, "description", "") or ""),
        " ".join(getattr(model, "supported_actions", None) or []),
    ]).lower()

    caps: list[str] = []

    if any(k in blob for k in ("gemini", "gemma", "text", "generatecontent")):
        caps.append("text")
    if any(k in blob for k in ("audio", "speech", "tts", "live", "native-audio")):
        caps.append("audio")
    if any(k in blob for k in ("imagen", "image", "generate_images")):
        caps.append("image")
    if any(k in blob for k in ("veo", "video", "predict_long_running")):
        caps.append("video")
    if any(k in blob for k in ("embedding", "embedcontent")):
        caps.append("embedding")

    if not caps:
        caps.append("other")

    return caps


def normalize_id(model_name: str) -> str:
    return model_name.split("/")[-1] if model_name else "unknown"


def serialize_model(model: Any, is_allowed: bool) -> dict[str, Any]:
    full_name = getattr(model, "name", "") or ""
    caps = detect_capabilities(model)
    return {
        "id": normalize_id(full_name),
        "name": full_name,
        "display_name": getattr(model, "display_name", "") or "",
        "description": getattr(model, "description", "") or "",
        "supported_actions": list(getattr(model, "supported_actions", None) or []),
        "capabilities": caps,
        "is_multi": len(caps) > 1,
        "allowed": is_allowed,
    }


# ---------------------------------------------------------------------------
# In-Memory State: Model Registry, Allowed Pool, Active Queries & Sockets
# ---------------------------------------------------------------------------
class BackendState:
    def __init__(self) -> None:
        self.models_by_id: dict[str, Any] = {}
        self.allowed_ids: set[str] = set()
        self.disallowed_reasons: dict[str, str] = {}
        self.active_chats: dict[str, dict[str, Any]] = {}
        self.lock = asyncio.Lock()

        # Multi-socket subscriber pools
        self.global_monitors: set[WebSocket] = set()
        self.chat_monitors: dict[str, set[WebSocket]] = {}

    async def refresh_models(self) -> int:
        raw_models = await client.aio.models.list()
        models_map: dict[str, Any] = {}
        allowed: set[str] = set()

        async for m in raw_models:
            mid = normalize_id(getattr(m, "name", ""))
            models_map[mid] = m
            caps = detect_capabilities(m)
            actions = getattr(m, "supported_actions", None) or []
            # Initially allow models that support text/generation and haven't been banned
            if "text" in caps and (not actions or "generateContent" in actions):
                if mid not in self.disallowed_reasons:
                    allowed.add(mid)

        async with self.lock:
            self.models_by_id = models_map
            self.allowed_ids = allowed

        return len(models_map)

    def resolve_model(self, identifier: str) -> tuple[str, Any] | None:
        clean = normalize_id(identifier).lower()
        for mid, model in self.models_by_id.items():
            full_name = (getattr(model, "name", "") or "").lower()
            display = (getattr(model, "display_name", "") or "").lower()
            if clean in (mid.lower(), full_name, display):
                return mid, model
        return None

    async def mark_disallowed(self, model_id: str, reason: str) -> None:
        async with self.lock:
            self.allowed_ids.discard(model_id)
            self.disallowed_reasons[model_id] = reason

    async def broadcast_chat_state(self, chat_id: str) -> None:
        snapshot = self.active_chats.get(chat_id)
        if not snapshot:
            return

        payload = {"event": "chat_update", "data": snapshot}

        # Notify /ws/current subscribers
        dead_global = []
        for ws in list(self.global_monitors):
            try:
                await ws.send_json(payload)
            except Exception:
                dead_global.append(ws)
        for ws in dead_global:
            self.global_monitors.discard(ws)

        # Notify /ws/current/{chat_id} subscribers
        dead_local = []
        for ws in list(self.chat_monitors.get(chat_id, set())):
            try:
                await ws.send_json(payload)
            except Exception:
                dead_local.append(ws)
        for ws in dead_local:
            self.chat_monitors.get(chat_id, set()).discard(ws)


state = BackendState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await state.refresh_models()
    yield


app = FastAPI(title="Gemini Multi-Socket Gateway", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    model_id: str | None = None
    system_instruction: str | None = None


# ---------------------------------------------------------------------------
# Health Routes
# ---------------------------------------------------------------------------
@app.get("/health/app")
async def health_app():
    return {
        "status": "ok",
        "service": "fastapi-gemini-gateway",
        "models_cached": len(state.models_by_id),
        "allowed_models": len(state.allowed_ids),
        "active_queries": sum(
            1 for c in state.active_chats.values() if c["status"] == "streaming"
        ),
    }


@app.get("/health/gemini")
async def health_gemini():
    start = time.perf_counter()
    try:
        pager = await client.aio.models.list(config={"page_size": 1})
        first_model = None
        async for m in pager:
            first_model = getattr(m, "name", None)
            break
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "status": "ok",
            "reachable": True,
            "latency_ms": latency_ms,
            "sample_model": first_model,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "status": "degraded",
            "reachable": False,
            "latency_ms": latency_ms,
            "error": str(exc),
        }


@app.get("/health")
async def health_combined():
    app_status, gemini_status = await asyncio.gather(health_app(), health_gemini())
    overall = "ok" if gemini_status["reachable"] else "degraded"
    return {
        "status": overall,
        "app": app_status,
        "gemini": gemini_status,
    }


# ---------------------------------------------------------------------------
# Model Routes
# ---------------------------------------------------------------------------
@app.get("/models/all")
async def get_all_models(refresh: bool = False):
    if refresh or not state.models_by_id:
        await state.refresh_models()
    return {
        "count": len(state.models_by_id),
        "models": [
            serialize_model(m, mid in state.allowed_ids)
            for mid, m in state.models_by_id.items()
        ],
    }


@app.get("/models/text")
async def get_text_models():
    items = [
        serialize_model(m, mid in state.allowed_ids)
        for mid, m in state.models_by_id.items()
        if "text" in detect_capabilities(m)
    ]
    return {"count": len(items), "models": items}


@app.get("/models/image")
async def get_image_models():
    items = [
        serialize_model(m, mid in state.allowed_ids)
        for mid, m in state.models_by_id.items()
        if "image" in detect_capabilities(m)
    ]
    return {"count": len(items), "models": items}


@app.get("/models/multi")
async def get_multi_models():
    items = [
        serialize_model(m, mid in state.allowed_ids)
        for mid, m in state.models_by_id.items()
        if len(detect_capabilities(m)) > 1
    ]
    return {"count": len(items), "models": items}


@app.get("/models/allowed")
async def get_allowed_models():
    items = [
        serialize_model(state.models_by_id[mid], True)
        for mid in state.allowed_ids
        if mid in state.models_by_id
    ]
    return {
        "count": len(items),
        "disallowed_count": len(state.disallowed_reasons),
        "disallowed_reasons": state.disallowed_reasons,
        "models": items,
    }


@app.get("/models/name/{name:path}")
async def get_model_by_name(name: str):
    resolved = state.resolve_model(name)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Model name '{name}' not found.")
    mid, model = resolved
    return serialize_model(model, mid in state.allowed_ids)


@app.get("/models/{identifier:path}")
async def get_model_by_id_or_name(identifier: str):
    """Handles both /models/[id] and /models/[name] cleanly."""
    resolved = state.resolve_model(identifier)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Model '{identifier}' not found.")
    mid, model = resolved
    return serialize_model(model, mid in state.allowed_ids)


# ---------------------------------------------------------------------------
# Core Execution Helper (Self-Pruning + Live Telemetry)
# ---------------------------------------------------------------------------
def pick_allowed_model_id(requested_id: str | None = None) -> str:
    if requested_id:
        resolved = state.resolve_model(requested_id)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"Model '{requested_id}' not found.")
        mid, _ = resolved
        if mid not in state.allowed_ids:
            reason = state.disallowed_reasons.get(mid, "Not permitted by Gemini API")
            raise HTTPException(
                status_code=403,
                detail=f"Model '{mid}' is not in the allowed list: {reason}",
            )
        return mid

    if not state.allowed_ids:
        raise HTTPException(status_code=503, detail="No allowed models currently available.")

    # Prefer standard gemini flash/pro text models when picking automatically, else random allowed
    preferred = [m for m in state.allowed_ids if "gemini" in m and "embedding" not in m]
    pool = preferred if preferred else list(state.allowed_ids)
    return random.choice(pool)


async def run_gemini_stream(
    chat_id: str,
    model_id: str,
    query: str,
    system_instruction: str | None = None,
    ws: WebSocket | None = None,
) -> dict[str, Any]:
    model_obj = state.models_by_id.get(model_id)
    api_model_name = getattr(model_obj, "name", model_id)
    started_at = time.time()

    record: dict[str, Any] = {
        "chat_id": chat_id,
        "model_id": model_id,
        "model_name": api_model_name,
        "query": query,
        "status": "streaming",
        "chunks_received": 0,
        "output": "",
        "error": None,
        "started_at": started_at,
        "updated_at": started_at,
    }
    state.active_chats[chat_id] = record
    await state.broadcast_chat_state(chat_id)

    config = {"system_instruction": system_instruction} if system_instruction else None

    try:
        stream = await client.aio.models.generate_content_stream(
            model=api_model_name,
            contents=query,
            config=config,
        )

        async for chunk in stream:
            piece = getattr(chunk, "text", None) or ""
            record["chunks_received"] += 1
            record["output"] += piece
            record["updated_at"] = time.time()

            if ws is not None:
                await ws.send_json({
                    "event": "chunk",
                    "chat_id": chat_id,
                    "model_id": model_id,
                    "chunk_index": record["chunks_received"],
                    "text": piece,
                })

            await state.broadcast_chat_state(chat_id)

        record["status"] = "completed"
        record["updated_at"] = time.time()
        await state.broadcast_chat_state(chat_id)

        if ws is not None:
            await ws.send_json({
                "event": "done",
                "chat_id": chat_id,
                "model_id": model_id,
                "total_chunks": record["chunks_received"],
                "output": record["output"],
            })

        return record

    except APIError as exc:
        err_msg = f"Gemini APIError ({exc.code}): {exc.message}"
        record["status"] = "error"
        record["error"] = err_msg
        record["updated_at"] = time.time()

        # Automatically remove disallowed/unsupported models from allowed pool
        if exc.code in (400, 403, 404):
            await state.mark_disallowed(model_id, err_msg)

        await state.broadcast_chat_state(chat_id)
        if ws is not None:
            await ws.send_json({"event": "error", "chat_id": chat_id, "detail": err_msg})
        raise HTTPException(status_code=exc.code or 502, detail=err_msg) from exc

    except Exception as exc:
        err_msg = str(exc)
        record["status"] = "error"
        record["error"] = err_msg
        record["updated_at"] = time.time()
        await state.broadcast_chat_state(chat_id)
        if ws is not None:
            await ws.send_json({"event": "error", "chat_id": chat_id, "detail": err_msg})
        raise HTTPException(status_code=500, detail=err_msg) from exc


# ---------------------------------------------------------------------------
# HTTP Chat Routes
# ---------------------------------------------------------------------------
@app.post("/chat")
async def chat_default(body: ChatRequest):
    model_id = pick_allowed_model_id(body.model_id)
    chat_id = str(uuid.uuid4())
    return await run_gemini_stream(chat_id, model_id, body.query, body.system_instruction)


@app.post("/chat/allowed")
async def chat_allowed(body: ChatRequest):
    """Picks strictly from the verified allowed model pool (or validates requested model_id)."""
    model_id = pick_allowed_model_id(body.model_id)
    chat_id = str(uuid.uuid4())
    return await run_gemini_stream(chat_id, model_id, body.query, body.system_instruction)


@app.post("/chat/{model_id:path}")
async def chat_with_model(model_id: str, body: ChatRequest):
    resolved_id = pick_allowed_model_id(model_id)
    chat_id = str(uuid.uuid4())
    return await run_gemini_stream(chat_id, resolved_id, body.query, body.system_instruction)


# ---------------------------------------------------------------------------
# Multi-Socket WebSocket Chat Routes
# ---------------------------------------------------------------------------
async def _handle_chat_websocket(ws: WebSocket, fixed_model_id: str | None = None):
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_json()
            query = (payload.get("query") or "").strip()
            if not query:
                await ws.send_json({"event": "error", "detail": "Query cannot be empty."})
                continue

            req_model = fixed_model_id or payload.get("model_id")
            sys_inst = payload.get("system_instruction")
            chat_id = payload.get("chat_id") or str(uuid.uuid4())

            try:
                chosen_id = pick_allowed_model_id(req_model)
            except HTTPException as exc:
                await ws.send_json({"event": "error", "chat_id": chat_id, "detail": exc.detail})
                continue

            await ws.send_json({
                "event": "started",
                "chat_id": chat_id,
                "model_id": chosen_id,
            })

            # Run generation concurrently so this socket can receive cancel/new requests
            asyncio.create_task(
                run_gemini_stream(chat_id, chosen_id, query, sys_inst, ws=ws)
            )
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    await _handle_chat_websocket(ws)


@app.websocket("/ws/chat/allowed")
async def ws_chat_allowed(ws: WebSocket):
    await _handle_chat_websocket(ws)


@app.websocket("/ws/chat/{model_id:path}")
async def ws_chat_model(ws: WebSocket, model_id: str):
    await _handle_chat_websocket(ws, fixed_model_id=model_id)


# ---------------------------------------------------------------------------
# Current Query Telemetry Routes (HTTP + Live Multi-Socket)
# ---------------------------------------------------------------------------
@app.get("/current")
async def get_current_queries(active_only: bool = True):
    chats = list(state.active_chats.values())
    if active_only:
        chats = [c for c in chats if c["status"] == "streaming"]
    return {"count": len(chats), "chats": chats}


@app.get("/current/{chat_id}")
async def get_current_chat_by_id(chat_id: str):
    chat = state.active_chats.get(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"Chat ID '{chat_id}' not found.")
    return chat


@app.websocket("/ws/current")
async def ws_current_all(ws: WebSocket):
    await ws.accept()
    state.global_monitors.add(ws)
    try:
        # Send immediate snapshot on connect
        await ws.send_json({
            "event": "snapshot",
            "chats": [c for c in state.active_chats.values() if c["status"] == "streaming"],
        })
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.global_monitors.discard(ws)


@app.websocket("/ws/current/{chat_id}")
async def ws_current_chat(ws: WebSocket, chat_id: str):
    await ws.accept()
    state.chat_monitors.setdefault(chat_id, set()).add(ws)
    try:
        if chat_id in state.active_chats:
            await ws.send_json({"event": "snapshot", "data": state.active_chats[chat_id]})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.chat_monitors.get(chat_id, set()).discard(ws)
