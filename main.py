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
    text: str | None = Field(default=None, max_length=5000)
    texts: list[str] = Field(default_factory=list, max_length=80)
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
    target_language = (request.targetLanguage or request.language or "").strip()
    values = request.texts if request.texts else ([request.text] if request.text else [])
    values = [value.strip() for value in values if value and value.strip()]
    if not values:
        raise HTTPException(status_code=400, detail="Text or texts must not be empty.")
    if len(values) > 80 or any(len(value) > 5000 for value in values):
        raise HTTPException(status_code=413, detail="Translation request is too large.")
    if not target_language:
        raise HTTPException(status_code=400, detail="A target language is required.")

    # App language IDs are mapped to Cloud Translation's actual language codes.
    # Bodo, Kashmiri and Santali are listed in the app but are not present in
    # the currently documented Cloud Translation NMT language list.
    provider_language_codes = {
        "en": "en", "as": "as", "bn": "bn", "doi": "doi",
        "gu": "gu", "hi": "hi", "kn": "kn", "kok": "gom",
        "mai": "mai", "ml": "ml", "mni": "mni-Mtei", "mr": "mr",
        "ne": "ne", "or": "or", "pa": "pa", "sa": "sa",
        "sd": "sd", "ta": "ta", "te": "te", "ur": "ur",
    }
    provider_language = provider_language_codes.get(target_language)
    if not provider_language:
        raise HTTPException(
            status_code=422,
            detail="Automatic translation is not available for this language yet.",
        )

    try:
        result = translation_client.translate(
            values,
            target_language=provider_language,
            format_="text",
        )
        results = result if isinstance(result, list) else [result]
        translations = [
            {
                "translation": item.get("translatedText", ""),
                "detectedSourceLanguage": item.get("detectedSourceLanguage"),
            }
            for item in results
        ]
        if len(translations) != len(values) or any(not item["translation"] for item in translations):
            raise HTTPException(status_code=502, detail="Translation provider returned incomplete text.")
        return {
            "translations": translations,
            "targetLanguage": target_language,
            "providerLanguage": provider_language,
            "translation": translations[0]["translation"] if len(translations) == 1 else None,
        }
    except HTTPException:
        raise
    except Exception:
        # Provider support and billing are checked at request time.
        raise HTTPException(
            status_code=502,
            detail="Translation is unavailable for this language right now.",
        )
