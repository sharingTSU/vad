import argparse
import asyncio
import contextlib
import json
import logging
import uuid
from typing import Dict, Optional

import numpy as np
import torch
import torchaudio
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

router = APIRouter()

import os
import sys
from pathlib import Path


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.audio_buffer = []
        self.sample_rate = 16000
        self.is_recognizing = False
        self.last_text = ""


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, Session] = {}
        self.model = None
        self.device = "cpu"
        self._lock = asyncio.Lock()

    async def init_model(self, model_name: str = "firered", device: str = "cpu"):
        self.device = device
        logger.info(f"Loading WeNet model: {model_name} on {device}")
        try:
            import wenet
            if device == "cuda":
                self.model = wenet.load_model(model_name, gpu=0)
            else:
                self.model = wenet.load_model(model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = Session(session_id)
        return session_id

    def get_session(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def remove_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]


session_manager = SessionManager()


class VADConfig(BaseModel):
    positiveSpeechThreshold: float = 0.5
    negativeSpeechThreshold: float = 0.35
    redemptionMs: int = 1400
    preSpeechPadMs: int = 800
    minSpeechMs: int = 400


@router.get("/")
async def get_index():
    html_path = Path(__file__).parent / ".." / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@router.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": session_manager.model is not None}


@router.post("/api/session")
async def create_session():
    session_id = session_manager.create_session()
    return {"session_id": session_id}


@router.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    session_manager.remove_session(session_id)
    return {"status": "ok"}


@router.websocket("/ws/recognize/{session_id}")
async def websocket_recognize(websocket: WebSocket, session_id: str):
    await websocket.accept()
    
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found")
        return

    logger.info(f"WebSocket connected for session: {session_id}")
    
    try:
        while True:
            data = await websocket.receive()
            
            if "text" in data:
                try:
                    message = json.loads(data["text"])
                    
                    if message.get("type") == "start":
                        session.is_recognizing = True
                        session.audio_buffer = []
                        session.last_text = ""
                        logger.info(f"Session {session_id}: Start recognition")
                        await websocket.send_json({
                            "type": "status",
                            "status": "started",
                            "session_id": session_id
                        })
                    
                    elif message.get("type") == "stop":
                        session.is_recognizing = False
                        logger.info(f"Session {session_id}: Stop recognition")
                        
                        if len(session.audio_buffer) > 0:
                            await process_final_audio(session, websocket)
                        
                        await websocket.send_json({
                            "type": "status",
                            "status": "stopped"
                        })
                    
                    elif message.get("type") == "vad_event":
                        vad_type = message.get("vad_type")
                        logger.info(f"Session {session_id}: VAD event - {vad_type}")
                        
                        if vad_type == "SPEECH_END":
                            if len(session.audio_buffer) > 0:
                                await process_audio_segment(session, websocket)
                            
                            await websocket.send_json({
                                "type": "vad_status",
                                "status": "SPEECH_END"
                            })
                        
                        elif vad_type == "SPEECH_START":
                            await websocket.send_json({
                                "type": "vad_status",
                                "status": "SPEECH_START"
                            })
                        
                        elif vad_type == "SILENCE":
                            await websocket.send_json({
                                "type": "vad_status",
                                "status": "SILENCE"
                            })
                
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON message: {data['text']}")
            
            elif "bytes" in data:
                if session.is_recognizing:
                    audio_bytes = data["bytes"]
                    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    session.audio_buffer.append(audio_np)
    
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for session: {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close(code=1011, reason=str(e))


async def process_audio_segment(session: Session, websocket: WebSocket):
    if len(session.audio_buffer) == 0:
        return
    
    audio_data = np.concatenate(session.audio_buffer)
    session.audio_buffer = []
    
    if len(audio_data) < 1000:
        return
    
    logger.info(f"Processing audio segment: {len(audio_data) / 16000:.2f} seconds")
    
    try:
        audio_tensor = torch.from_numpy(audio_data).float().unsqueeze(0)
        
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        
        torchaudio.save(temp_path, audio_tensor, 16000)
        
        try:
            result = session_manager.model.transcribe(temp_path)
            
            if result and 'text' in result:
                text = result['text'].strip()
                if text:
                    logger.info(f"Recognized: {text}")
                    
                    session.last_text += text + "，"
                    
                    await websocket.send_json({
                        "type": "partial_result",
                        "text": text,
                        "full_text": session.last_text
                    })
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except Exception as e:
        logger.error(f"Recognition error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })


async def process_final_audio(session: Session, websocket: WebSocket):
    if len(session.audio_buffer) > 0:
        await process_audio_segment(session, websocket)
    
    if session.last_text:
        final_text = session.last_text
        if final_text.endswith("，"):
            final_text = final_text[:-1] + "。"
        
        await websocket.send_json({
            "type": "final_result",
            "text": final_text
        })


def create_app(model_name: str = "firered", device: str = "cpu"):
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(f"Loading WeNet model: {model_name} on {device}")
        await session_manager.init_model(model_name, device)
        yield
        logger.info("Shutting down...")

    app = FastAPI(
        title="Silero VAD + WeNet Speech Recognition",
        lifespan=lifespan
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    static_dir = Path(__file__).parent / ".." / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    return app


def main():
    parser = argparse.ArgumentParser(description="Silero VAD + WeNet Speech Recognition Server")
    parser.add_argument("--host", default="0.0.0.0", type=str, help="Host to bind")
    parser.add_argument("--port", default=8000, type=int, help="Port to bind")
    parser.add_argument("--model", default="firered", type=str, help="WeNet model name")
    parser.add_argument("--device", default="cpu", type=str, choices=["cpu", "cuda"], help="Device to use")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    
    args = parser.parse_args()
    
    import uvicorn
    
    app = create_app(args.model, args.device)
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
