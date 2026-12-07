import asyncio
import base64
import io
import os
import re
import requests
import edge_tts
from gtts import gTTS
from flask import Flask, render_template, request, jsonify
from google import genai

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

# ========== KEYS - YAHAN KUCH MAT LIKHNA, RENDER ME DALNA ==========
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
COHERE_API_KEY = os.environ.get("COHERE_API_KEY", "")
CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

MODELS = {
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.5-flash-lite"],
    "openrouter": ["openai/gpt-4o-mini", "meta-llama/llama-3.1-8b-instruct", "google/gemini-flash-1.5"],
    "deepseek": ["deepseek-chat", "deepseek-reasoner"],
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
    "mistral": ["mistral-large-latest", "mistral-small-latest", "codestral-latest"],
    "cohere": ["command-r-plus", "command-r", "command-light"],
    "cloudflare": ["@cf/meta/llama-3.1-8b-instruct", "@cf/mistral/mistral-7b-instruct-v0.1"],
    "nvidia": ["meta/llama-3.1-70b-instruct", "mistralai/mixtral-8x7b-instruct-v0.1"]
}
DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = (
    "تم نور ہو، ایک تیز، ذہین اور مددگار اردو AI اسسٹنٹ۔ "
    "ہمیشہ صاف، فطری اور عام بول چال کی اردو میں جواب دو۔ "
    "اگر تصویر، PDF یا ویڈیو دی جائے تو اسے غور سے دیکھ کر مختصر، واضح اور مفید جواب دو۔ "
    "جواب کی لمبائی سوال کے مطابق رکھو۔"
)

def clean_text_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " تفصیلی کوڈ سکرین پر موجود ہے۔ ", text, flags=re.S)
    text = re.sub(r"[*_`#~>|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:15000]

def call_openai_compatible(api_url, api_key, model, message):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}], "temperature": 0.7}
    r = requests.post(api_url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def call_gemini(model, message):
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(model=model, contents=f"{SYSTEM_PROMPT}\n\nUser: {message}\nAssistant:")
    return (resp.text or "").strip()

def call_cohere(model, message):
    headers = {"Authorization": f"Bearer {COHERE_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": model, "message": f"{SYSTEM_PROMPT}\n\nUser: {message}", "temperature": 0.7}
    r = requests.post("https://api.cohere.com/v1/chat", headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("text", "")

def call_cloudflare(model, message):
    url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"}
    payload = {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]}
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["result"]["response"]

def get_answer(provider, model, message):
    if provider == "gemini":
        return call_gemini(model, message)
    elif provider == "openrouter":
        return call_openai_compatible("https://openrouter.ai/api/v1/chat/completions", OPENROUTER_API_KEY, model, message)
    elif provider == "deepseek":
        return call_openai_compatible("https://api.deepseek.com/v1/chat/completions", DEEPSEEK_API_KEY, model, message)
    elif provider == "groq":
        return call_openai_compatible("https://api.groq.com/openai/v1/chat/completions", GROQ_API_KEY, model, message)
    elif provider == "mistral":
        return call_openai_compatible("https://api.mistral.ai/v1/chat/completions", MISTRAL_API_KEY, model, message)
    elif provider == "nvidia":
        return call_openai_compatible("https://integrate.api.nvidia.com/v1/chat/completions", NVIDIA_API_KEY, model, message)
    elif provider == "cohere":
        return call_cohere(model, message)
    elif provider == "cloudflare":
        return call_cloudflare(model, message)
    else:
        return call_gemini(DEFAULT_MODEL, message)

@app.route("/")
def index():
    return render_template("index.html", models_by_provider=MODELS, default_provider=DEFAULT_PROVIDER, default_model=DEFAULT_MODEL)

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            message = (request.form.get("message") or "").strip()
            provider = (request.form.get("provider") or DEFAULT_PROVIDER).strip()
            model_name = (request.form.get("model") or DEFAULT_MODEL).strip()
            file_storage = request.files.get("file")
        else:
            data = request.get_json(silent=True) or {}
            message = (data.get("message") or "").strip()
            provider = (data.get("provider") or DEFAULT_PROVIDER).strip()
            model_name = (data.get("model") or DEFAULT_MODEL).strip()
            file_storage = None
        if not message and not file_storage:
            return jsonify({"ok": False, "error": "براہ کرم کوئی پیغام یا فائل بھیجیں۔"}), 400
        if file_storage and file_storage.filename:
            prompt = message if message else "اس فائل کو غور سے دیکھ کر اس کی تفصیل اردو میں بتائیں۔"
            reply = call_gemini("gemini-2.5-flash", f"[فائل: {file_storage.filename}] {prompt}")
            return jsonify({"ok": True, "reply": reply, "model": model_name, "provider": provider})
        reply = get_answer(provider, model_name, message)
        return jsonify({"ok": True, "reply": reply, "model": model_name, "provider": provider})
    except Exception as e:
        return jsonify({"ok": False, "error": f"ایرر: {e}"}), 500

# ========== ARENA MODE - 2 MODELS LADENGE ==========
@app.route("/api/arena", methods=["POST"])
def arena():
    try:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        p1 = data.get("provider1") or "gemini"
        m1 = data.get("model1") or "gemini-2.5-flash"
        p2 = data.get("provider2") or "deepseek"
        m2 = data.get("model2") or "deepseek-chat"
        if not message:
            return jsonify({"ok": False, "error": "سوال لکھیں۔"}), 400

        # Dono ko ek sath jawab dene ko kaho
        try:
            ans1 = get_answer(p1, m1, message)
        except Exception as e:
            ans1 = f"اس ماڈل سے جواب نہیں آیا: {e}"
        try:
            ans2 = get_answer(p2, m2, message)
        except Exception as e:
            ans2 = f"اس ماڈل سے جواب نہیں آیا: {e}"

        # Ab Judge - Gemini faisla karega kon jeeta
        judge_prompt = f"""
        Tum ek imandar judge ho. Neeche ek sawal aur 2 jawab hain.
        Sawal: {message}
        Jawab A ({p1} - {m1}): {ans1[:3000]}
        Jawab B ({p2} - {m2}): {ans2[:3000]}
        Batao Urdu me: Kon jeeta - A ya B? Aur kyun jeeta? 3-4 lines me wazeh faisla do.
        Agar dono barabar hain to barabar batao.
        """
        try:
            verdict = call_gemini("gemini-2.5-flash", judge_prompt)
        except Exception:
            verdict = "جج کا فیصلہ نہیں آ سکا، دونوں جواب خود پڑھ کر فیصلہ کریں۔"

        return jsonify({"ok": True, "answer1": ans1, "answer2": ans2, "verdict": verdict, "p1": f"{p1} - {m1}", "p2": f"{p2} - {m2}"})
    except Exception as e:
        return jsonify({"ok": False, "error": f"Arena ایرر: {e}"}), 500

async def synth_edge_audio(text: str, voice: str = "ur-PK-UzmaNeural") -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()

def run_async_edge_tts(text, voice):
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(synth_edge_audio(text, voice=voice))
    finally:
        loop.close()

@app.route("/api/tts", methods=["POST"])
def api_tts():
    data = request.get_json(silent=True) or {}
    cleaned = clean_text_for_speech((data.get("text") or "").strip())
    voice = (data.get("voice") or "ur-PK-UzmaNeural").strip()
    if not cleaned:
        return jsonify({"ok": False, "error": "کوئی متن نہیں۔"}), 400
    try:
        mp3 = run_async_edge_tts(cleaned, voice=voice)
        if mp3:
            return jsonify({"ok": True, "audio_base64": base64.b64encode(mp3).decode("utf-8"), "mime": "audio/mpeg", "engine": "edge-tts"})
    except Exception as e:
        print(f"[edge-tts Error]: {e}")
    try:
        tts = gTTS(text=cleaned, lang="ur")
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return jsonify({"ok": True, "audio_base64": base64.b64encode(buf.getvalue()).decode("utf-8"), "mime": "audio/mpeg", "engine": "gTTS"})
    except Exception as e2:
        return jsonify({"ok": False, "error": f"آڈیو نہیں بنی: {e2}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)