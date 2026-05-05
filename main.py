from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
import tempfile
import shutil
import subprocess

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Supported models
MODEL_REGISTRY = {
    "base": "asr-nigerian-pidgin/pidgin-wav2vec2-base-100H",
    "xlsr": "asr-nigerian-pidgin/pidgin-wav2vec2-xlsr53",
}

# ✅ Cache loaded models
loaded_models = {}


def get_model(model_key: str):
    if model_key not in MODEL_REGISTRY:
        raise ValueError("Invalid model selected")

    if model_key not in loaded_models:
        print(f"Loading model: {model_key}...")

        loaded_models[model_key] = pipeline(
            "automatic-speech-recognition",
            model=MODEL_REGISTRY[model_key],
            device=-1
        )

    return loaded_models[model_key]


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("base")  # 👈 default model
):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        wav_path = tmp_path + ".wav"

        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_path,
            "-ar", "16000",
            "-ac", "1",
            wav_path
        ], check=True)

        # ✅ get selected model
        asr = get_model(model)

        result = asr(wav_path)

        return {"text": result["text"], "model": model}

    except Exception as e:
        return {"error": str(e)}