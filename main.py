from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google.cloud import texttospeech, translate_v2
from google.oauth2 import service_account
import json
import os


app = FastAPI(title="AI Crop Doctor Voice API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cloud Run can use its attached service account (Application Default
# Credentials). For deployments that provide a JSON key explicitly, use
# GOOGLE_CREDENTIALS instead. Never load a placeholder key-file path.
google_credentials = os.getenv("GOOGLE_CREDENTIALS")
if google_credentials:
    try:
        credentials_info = json.loads(google_credentials)
        credentials = service_account.Credentials.from_service_account_info(
            credentials_info
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise RuntimeError(
            "GOOGLE_CREDENTIALS must contain valid service-account JSON."
        ) from exc
    client = texttospeech.TextToSpeechClient(credentials=credentials)
else:
    client = texttospeech.TextToSpeechClient()

# Translation uses the same Cloud Run service account / ADC configuration.
if google_credentials:
    translation_client = translate_v2.Client(credentials=credentials)
else:
    translation_client = translate_v2.Client()


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: str = "en-IN"


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: str | None = None
    targetLanguage: str | None = None


# Google Cloud language code -> voice configuration
VOICE_MAP = {
    "en-IN": "en-IN-Neural2-A",
    "hi-IN": "hi-IN-Neural2-A",
    "mr-IN": "mr-IN-Standard-A",
    "bn-IN": "bn-IN-Standard-A",
    "gu-IN": "gu-IN-Standard-A",
    "ta-IN": "ta-IN-Standard-A",
    "te-IN": "te-IN-Standard-A",
    "kn-IN": "kn-IN-Standard-A",
    "ml-IN": "ml-IN-Standard-A",
    "pa-IN": "pa-IN-Standard-A",
    "or-IN": "or-IN-Standard-A",
    "as-IN": "as-IN-Standard-A",
}


@app.get("/")
def home():
    return {"status": "AI Crop Doctor Voice API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/speak")
def speak(request: SpeakRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty.")

    try:
        language = request.language
        voice_name = VOICE_MAP.get(language)

        if not voice_name:
            raise HTTPException(
                status_code=422,
                detail="Voice output is not configured for this language yet.",
            )

        synthesis_input = texttospeech.SynthesisInput(text=request.text)
        voice = texttospeech.VoiceSelectionParams(
            language_code=language,
            name=voice_name,
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        response = client.synthesize_speech(
            input=synthesis_input,
            voice=voice,
            audio_config=audio_config,
        )

        return Response(
            content=response.audio_content,
            media_type="audio/mpeg",
        )
    except HTTPException:
        raise
    except Exception:
        # Keep provider credentials and internal error details out of responses.
        raise HTTPException(
            status_code=502,
            detail="Google Text-to-Speech could not generate audio.",
        )


@app.post("/translate")
def translate_text(request: TranslateRequest):
    text = request.text.strip()
    target_language = (request.targetLanguage or request.language or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    if not target_language:
        raise HTTPException(status_code=400, detail="A target language is required.")

    try:
        result = translation_client.translate(
            text,
            target_language=target_language,
            format_="text",
        )
        translated = result.get("translatedText")
        if not isinstance(translated, str) or not translated.strip():
            raise HTTPException(status_code=502, detail="Translation provider returned no text.")
        return {
            "translation": translated,
            "targetLanguage": target_language,
            "detectedSourceLanguage": result.get("detectedSourceLanguage"),
        }
    except HTTPException:
        raise
    except Exception:
        # Provider support and billing are checked at request time.
        raise HTTPException(
            status_code=502,
            detail="Translation is unavailable for this language right now.",
        )
