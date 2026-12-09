import asyncio
import json
import os
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import SessionLocal, Transcription, init_db

load_dotenv()
init_db()

app = FastAPI(title="Real-Time Multilingual Speech-to-Text")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class TranscriptionCreate(BaseModel):
    transcript_text: str
    language_mix: Optional[str] = "Hindi + English"


class TranscriptionUpdate(BaseModel):
    transcript_text: Optional[str] = None
    language_mix: Optional[str] = None


class TranscriptionResponse(BaseModel):
    id: int
    transcript_text: str
    language_mix: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


@app.get("/")
def serve_frontend():
    frontend_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    )
    return FileResponse(frontend_path)


@app.get("/api/transcriptions", response_model=List[TranscriptionResponse])
def list_transcriptions(db: Session = Depends(get_db)):
    return db.query(Transcription).order_by(Transcription.created_at.desc()).all()


@app.post("/api/transcriptions", response_model=TranscriptionResponse)
def create_transcription(payload: TranscriptionCreate, db: Session = Depends(get_db)):
    item = Transcription(
        transcript_text=payload.transcript_text,
        language_mix=payload.language_mix or "Hindi + English",
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionResponse)
def update_transcription(
    item_id: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)
):
    item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if payload.transcript_text is not None:
        item.transcript_text = payload.transcript_text
    if payload.language_mix is not None:
        item.language_mix = payload.language_mix
    db.commit()
    db.refresh(item)
    return item


@app.delete("/api/transcriptions/{item_id}")
def delete_transcription(item_id: int, db: Session = Depends(get_db)):
    item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    db.delete(item)
    db.commit()
    return {"deleted": True, "id": item_id}


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        await websocket.send_text(json.dumps({"error": "GEMINI_API_KEY is not set"}))
        await websocket.close()
        return

    model_name = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live")
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=(
            "You are a real-time speech-to-text transcriber for spoken Hindi and English "
            "(including mixed Hinglish). Do not converse; listen to the user's speech."
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )

    try:
        async with client.aio.live.connect(model=model_name, config=config) as session:

            async def forward_audio():
                while True:
                    message = await websocket.receive()
                    if "bytes" in message and message["bytes"]:
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=message["bytes"],
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    elif "text" in message and message["text"] == "STOP":
                        break

            async def forward_transcripts():
                async for response in session.receive():
                    server_content = response.server_content
                    if not server_content:
                        continue
                    transcript_piece = None
                    if (
                        server_content.input_transcription
                        and server_content.input_transcription.text
                    ):
                        transcript_piece = server_content.input_transcription.text
                    elif (
                        getattr(server_content, "interim_input_transcription", None)
                        and server_content.interim_input_transcription.text
                    ):
                        transcript_piece = server_content.interim_input_transcription.text

                    if transcript_piece:
                        await websocket.send_text(
                            json.dumps({"type": "transcript", "text": transcript_piece})
                        )

            await asyncio.gather(forward_audio(), forward_transcripts())
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print("Live transcription error:", exc)
        try:
            await websocket.send_text(json.dumps({"error": str(exc)}))
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass

        