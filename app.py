# app.py
import os
import io
import json
import base64
import uuid
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Config ----------
MODEL_NAME = os.environ.get("DIALO_MODEL", "microsoft/DialoGPT-small")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Load model ----------
print("Loading model:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()
print("Model loaded on", DEVICE)

app = Flask(__name__, static_folder="static", template_folder="static")
CORS(app)

# ---------- Simple FAQ (you can extend this JSON) ----------
FAQ_PATH = "faq.json"
if not os.path.exists(FAQ_PATH):
    default_faq = [
        {"question": "What are your business hours?", "answer": "We operate Monday to Friday, 9 AM to 6 PM IST."},
        {"question": "How can I reset my password?", "answer": "Click 'Forgot password' on the sign-in page and follow the instructions we send to your email."},
        {"question": "Where can I find pricing information?", "answer": "Pricing details are available on our Pricing page or contact sales@company.com for custom quotes."},
        {"question": "How do I integrate the API?", "answer": "We provide a REST API. Check our docs or contact devsupport@example.com for a quick integration guide."}
    ]
    with open(FAQ_PATH, "w") as f:
        json.dump(default_faq, f, indent=2)

with open(FAQ_PATH, "r") as f:
    faq = json.load(f)

faq_questions = [q["question"] for q in faq]
vectorizer = TfidfVectorizer().fit(faq_questions)
faq_tfidf = vectorizer.transform(faq_questions)

# ---------- Helpers ----------
def faq_lookup(user_text, threshold=0.45):
    user_vec = vectorizer.transform([user_text])
    sims = cosine_similarity(user_vec, faq_tfidf).flatten()
    best_idx = sims.argmax()
    best_score = sims[best_idx]
    if best_score >= threshold:
        return faq[best_idx]["answer"], float(best_score)
    return None, float(best_score)

def generate_reply_with_dialo(history, user_text, max_length=150):
    # history: list of past utterances alternating user/bot (optional), but we'll just use last turns concatenated
    # For simplicity, we pass only the new user_text
    input_text = user_text
    new_user_input_ids = tokenizer.encode(input_text + tokenizer.eos_token, return_tensors='pt').to(DEVICE)
    # generate
    with torch.no_grad():
        chat_history_ids = model.generate(
            new_user_input_ids,
            max_length=max_length,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.7,
            num_return_sequences=1
        )
    response = tokenizer.decode(chat_history_ids[:, new_user_input_ids.shape[-1]:][0], skip_special_tokens=True)
    return response.strip()

def transcribe_audio_file(filepath):
    r = sr.Recognizer()
    # pydub to ensure WAV format with correct channels/rate
    audio = AudioSegment.from_file(filepath)
    wav_path = filepath.rsplit(".", 1)[0] + "_converted.wav"
    audio.export(wav_path, format="wav")
    with sr.AudioFile(wav_path) as source:
        audio_data = r.record(source)
    try:
        text = r.recognize_google(audio_data)
    except sr.UnknownValueError:
        text = ""
    except sr.RequestError as e:
        raise RuntimeError(f"STT request failed: {e}")
    return text

def text_to_speech_bytes(text, lang='en'):
    tts = gTTS(text=text, lang=lang)
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp

# ---------- Routes ----------
@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400
    user_text = data["message"].strip()
    if user_text == "":
        return jsonify({"error": "Empty message"}), 400

    # 1) Try FAQ lookup
    faq_ans, score = faq_lookup(user_text)
    if faq_ans:
        return jsonify({
            "source": "faq",
            "answer": faq_ans,
            "score": score
        })

    # 2) else use DialoGPT
    try:
        reply = generate_reply_with_dialo([], user_text)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "source": "dialo",
        "answer": reply
    })

@app.route("/api/voice", methods=["POST"])
def voice():
    # accepts 'file' in form-data
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # save
    uid = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_FOLDER, uid + "_" + f.filename)
    f.save(save_path)

    # transcribe
    try:
        transcript = transcribe_audio_file(save_path)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500

    if transcript.strip() == "":
        return jsonify({"error": "Could not transcribe audio or audio is silent."}), 400

    # process same as text
    faq_ans, score = faq_lookup(transcript)
    if faq_ans:
        answer_text = faq_ans
        source = "faq"
    else:
        answer_text = generate_reply_with_dialo([], transcript)
        source = "dialo"

    # generate tts
    try:
        mp3_fp = text_to_speech_bytes(answer_text)
    except Exception as e:
        return jsonify({"error": f"TTS failed: {e}"}), 500

    # return JSON with transcript, answer, and base64-encoded audio
    audio_b64 = base64.b64encode(mp3_fp.read()).decode("utf-8")
    return jsonify({
        "transcript": transcript,
        "answer": answer_text,
        "source": source,
        "audio_base64": audio_b64
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
