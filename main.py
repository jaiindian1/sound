import os, librosa, numpy as np, torch, logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
from motor.motor_async_client import AsyncIOMotorClient

# 🛡️ Initialize
app = FastAPI()
logging.basicConfig(level=logging.INFO)

# 🧠 Load AI (Cached for Speed)
PROC = Wav2Vec2Processor.from_pretrained("superb/wav2vec2-base-superb-er")
MODEL = Wav2Vec2ForSequenceClassification.from_pretrained("superb/wav2vec2-base-superb-er")

# ☁️ Database: Free MongoDB Atlas (The Shared Brain)
# Use environment variables for security!
MONGO_URL = os.getenv("MONGO_URL", "mongodb+srv://user:pass@cluster.mongodb.net")
db_client = AsyncIOMotorClient(MONGO_URL)
db = db_client.sentinel_db

def get_physics(audio):
    """Biological Stress Engine."""
    teo = np.square(audio[1:-1]) - (audio[:-2] * audio[2:])
    stress = np.mean(np.abs(teo)) * 1000
    stft = np.abs(librosa.stft(audio))
    entropy = -np.sum(stft * np.log(stft + 1e-10))
    return stress, entropy < 450 # Deepfake check

@app.websocket("/ws/sentinel")
async def sentinel_logic(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            audio = np.frombuffer(data, dtype=np.float32)

            # Parallel Check: Physics + Neural
            stress, is_ai = get_physics(audio)
            with torch.inference_mode():
                inputs = PROC(audio, sampling_rate=16000, return_tensors="pt")
                mood = torch.argmax(MODEL(**inputs).logits, dim=-1).item()

            # Score & Record in the Cloud Brain
            honesty = 100 - (stress * 5) - (50 if is_ai else 0)
            
            # Proactive: Save scam attempts to Global Blacklist
            if honesty < 30:
                await db.scams.insert_one({"stress": stress, "is_ai": is_ai})

            await websocket.send_json({
                "score": max(0, round(honesty, 2)),
                "alert": "⚠️ SCAM" if honesty < 40 else "SAFE",
                "is_robot": is_ai
            })
    except Exception: pass
