# backend/main.py
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from dotenv import load_dotenv
import openai
import os, io, tempfile, requests, datetime, json, textwrap
from typing import Optional, List, Dict, Any
from cachetools import TTLCache, cached
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

app = FastAPI(title="CareConnect Backend (search-backed)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Health ----------
@app.get("/")
def root(): return {"status": "ok", "message": "CareConnect backend running"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "google_maps_configured": bool(GOOGLE_MAPS_API_KEY),
    }

# ---------- Voice STT + reply (original) ----------
@app.post("/process-audio")
async def process_audio(file: UploadFile = File(...)):
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        if OPENAI_API_KEY:
            try:
                with open(tmp_path, "rb") as audio_file:
                    try:
                        tr = openai.Audio.transcriptions.create(model="whisper-1", file=audio_file)
                    except Exception:
                        audio_file.seek(0)
                        tr = openai.Transcription.create(model="whisper-1", file=audio_file)
                text = tr.get("text") if isinstance(tr, dict) else getattr(tr, "text", "") or ""
            finally:
                try: os.remove(tmp_path)
                except: pass

            prompt = f"You are a cautious, helpful health assistant. The user said: \"{text}\". Provide general, non-diagnostic advice and suggest consulting a doctor if serious."
            try:
                resp = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a cautious medical assistant. Do not diagnose or prescribe."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=300,
                )
                reply = resp.choices[0].message["content"].strip()
            except Exception as e:
                reply = f"(OpenAI chat failed: {str(e)})"

            return {"text": text, "reply": reply}

        # demo fallback
        try: os.remove(tmp_path)
        except: pass
        return {"text": "Demo transcript (OpenAI not configured).",
                "reply": "(Demo) For medical concerns, consult a clinician."}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/chat")
async def chat_handler(text: str = Form(...)):
    if not OPENAI_API_KEY:
        return {"reply": "(Demo) OpenAI not configured."}
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": text}],
            max_tokens=300,
        )
        return {"reply": resp.choices[0].message["content"].strip()}
    except Exception as e:
        return {"reply": f"Error: {str(e)}"}

# ---------- Appointments (original) ----------
@app.post("/appointments")
async def create_appointment(
    name: str = Form(...),
    age: str = Form(""),
    address: str = Form(""),
    datetime: str = Form(""),
    doctor: str = Form(""),
    blood_group: str = Form(""),
    files: List[UploadFile] | None = None,
):
    os.makedirs("uploads", exist_ok=True)
    saved_files = []
    if files:
        for f in files:
            try:
                path = os.path.join("uploads", f.filename)
                with open(path, "wb") as out:
                    out.write(await f.read())
                saved_files.append(path)
            except Exception:
                pass
    return {
        "status": "ok",
        "message": "Appointment recorded (demo).",
        "data": {"name": name, "age": age, "address": address, "datetime": datetime, "doctor": doctor, "blood_group": blood_group, "saved_files": saved_files},
    }

# ---------- Basic nearby (original) ----------
@app.get("/nearby")
def nearby(lat: float, lng: float, radius: int = 5000):
    query = f"https://www.google.com/maps/search/hospital/@{lat},{lng},13z"
    return {"maps_search_url": query, "google_key_present": bool(GOOGLE_MAPS_API_KEY)}

# =======================
# NEW: Triage + Drug Info + Doctor Search (server)
# =======================

# ---- TRIAGE ----
RED_FLAGS = [
    "chest pain","difficulty breathing","shortness of breath","severe bleeding",
    "loss of consciousness","sudden severe headache","sudden weakness","slurred speech"
]

SELFCARE_SUGGESTIONS = [
    "Hydration and rest",
    "Over-the-counter pain/fever relief (ask a pharmacist if suitable)",
    "Monitor temperature and symptoms",
    "Seek medical care if symptoms persist/worsen"
]

def assess_triage(symptoms_text: str, duration_days: Optional[int], severity: Optional[int]) -> Dict[str, Any]:
    text = (symptoms_text or "").lower()
    reasons = [f"Red flag: {rf}" for rf in RED_FLAGS if rf in text]
    if reasons:
        return {"triage_level": "emergency", "reasons": reasons,
                "actions": ["Go to the nearest emergency department immediately.",
                            "Call local emergency number."],
                "disclaimer": "Informational only; not medical advice."}

    if (severity or 0) >= 8:
        return {"triage_level": "see_gp", "reasons": ["High self-reported severity (>=8/10)"],
                "actions": ["Consult a clinician within 24–48 hours.",
                            "Avoid self-medicating without advice."],
                "disclaimer": "Informational only; not medical advice."}

    if (duration_days or 0) >= 7:
        return {"triage_level": "see_gp", "reasons": [f"Symptoms persisting for {duration_days} days"],
                "actions": ["Book a GP/telemedicine consult."],
                "disclaimer": "Informational only; not medical advice."}

    return {"triage_level": "selfcare", "reasons": [],
            "actions": SELFCARE_SUGGESTIONS,
            "disclaimer": "Informational only; not medical advice."}

@app.post("/triage")
async def triage_endpoint(
    symptoms: str = Form(...),
    duration_days: Optional[int] = Form(None),
    severity: Optional[int] = Form(None),
    consent: Optional[bool] = Form(False)
):
    if not consent:
        raise HTTPException(status_code=400, detail="Consent required to perform triage.")
    result = assess_triage(symptoms, int(duration_days) if duration_days else None, int(severity) if severity else None)
    # curated references
    result["references"] = [
        {"title": "Self-care basics", "url": "https://www.nhs.uk/live-well/"},
        {"title": "When to get medical help", "url": "https://www.nhs.uk/nhs-services/urgent-and-emergency-care/"},
    ]
    return result

# ---- DRUG INFO (RxNorm + openFDA) ----
RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
drug_cache = TTLCache(maxsize=300, ttl=900)  # 15 min

@cached(drug_cache)
def rxnorm_rxcui_for(name: str) -> Optional[str]:
    try:
        r = requests.get(f"{RXNAV_BASE}/rxcui.json", params={"name": name}, timeout=8)
        r.raise_for_status()
        return (r.json().get("idGroup", {}).get("rxnormId") or [None])[0]
    except Exception:
        return None

@cached(drug_cache)
def openfda_label_for(name: str) -> Optional[Dict[str, Any]]:
    # Try substance_name, fallback to brand_name
    for field in ("openfda.substance_name", "openfda.brand_name", "openfda.generic_name"):
        try:
            resp = requests.get(OPENFDA_LABEL, params={"search": f'{field}:"{name}"', "limit": 1}, timeout=10)
            if resp.status_code == 200:
                j = resp.json()
                if j.get("results"):
                    return j["results"][0]
        except Exception:
            continue
    return None

def first_text(block):
    if isinstance(block, list) and block:
        return block[0]
    if isinstance(block, str):
        return block
    return None

@app.get("/drug-info")
def drug_info(q: str = Query(..., description="Drug name (e.g., paracetamol)")):
    name = q.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Query empty.")
    rxcui = rxnorm_rxcui_for(name)
    label = openfda_label_for(name)

    result = {
        "query": name,
        "rxcui": rxcui,
        "indications": None,
        "warnings": None,
        "common_side_effects": None,
        "boxed_warning": None,
        "source": {"rxnorm": bool(rxcui), "openfda": bool(label)},
        "disclaimer": "Informational only. Not a prescription. Ask a licensed professional."
    }
    if label:
        result["indications"] = first_text(label.get("indications_and_usage"))
        result["warnings"] = first_text(label.get("warnings"))
        result["common_side_effects"] = first_text(label.get("adverse_reactions"))
        result["boxed_warning"] = first_text(label.get("boxed_warning"))
    return result

# ---- DOCTOR SEARCH (Google Places Nearby) ----
def places_nearby(lat: float, lng: float, radius: int, keyword: Optional[str]) -> Dict[str, Any]:
    if not GOOGLE_MAPS_API_KEY:
        # Fallback URL-only
        url = f"https://www.google.com/maps/search/{requests.utils.quote(keyword or 'hospital')}/@{lat},{lng},13z"
        return {"mode": "fallback", "maps_search_url": url, "results": []}
    base = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
    params = {
        "location": f"{lat},{lng}",
        "radius": radius,
        "keyword": keyword or "hospital",
        "key": GOOGLE_MAPS_API_KEY,
    }
    try:
        r = requests.get(base, params=params, timeout=10)
        r.raise_for_status()
        j = r.json()
        results = []
        for p in j.get("results", [])[:15]:
            results.append({
                "name": p.get("name"),
                "rating": p.get("rating"),
                "user_ratings_total": p.get("user_ratings_total"),
                "address": p.get("vicinity") or p.get("formatted_address"),
                "place_id": p.get("place_id"),
                "open_now": p.get("opening_hours", {}).get("open_now") if p.get("opening_hours") else None,
                "lat": p.get("geometry", {}).get("location", {}).get("lat"),
                "lng": p.get("geometry", {}).get("location", {}).get("lng"),
                "maps_url": f"https://www.google.com/maps/place/?q=place_id:{p.get('place_id')}" if p.get("place_id") else None
            })
        return {"mode": "places", "results": results}
    except Exception as e:
        url = f"https://www.google.com/maps/search/{requests.utils.quote(keyword or 'hospital')}/@{lat},{lng},13z"
        return {"mode": "error-fallback", "error": str(e), "maps_search_url": url, "results": []}

@app.get("/doctor-search")
def doctor_search(
    lat: float,
    lng: float,
    specialty: Optional[str] = Query(None, description="e.g., cardiologist, dermatologist"),
    radius: int = Query(5000, ge=500, le=50000)
):
    keyword = specialty or "hospital"
    return places_nearby(lat, lng, radius, keyword)

# ---- GENERATE SUMMARY (PDF) ----
def _draw_wrapped(c, text, x, y, width_chars=110, leading=12):
    if not text: return y
    for line in textwrap.wrap(text, width_chars):
        c.drawString(x, y, line)
        y -= leading
    return y

@app.post("/generate-summary")
async def generate_summary(
    patient_name: str = Form(""),
    age: str = Form(""),
    transcript: str = Form(""),
    triage_json: str = Form("{}"),
    drugs_json: str = Form("[]"),
    doctors_json: str = Form("[]"),
):
    try:
        tri = json.loads(triage_json) if triage_json else {}
        drugs = json.loads(drugs_json) if drugs_json else []
        doctors = json.loads(doctors_json) if doctors_json else []

        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        w, h = letter
        x, y = 40, h - 40

        c.setFont("Helvetica-Bold", 16); c.drawString(x, y, "CareConnect — Patient Summary")
        y -= 18; c.setFont("Helvetica", 10); c.drawString(x, y, f"Generated: {datetime.datetime.utcnow().isoformat()}Z")
        y -= 22

        c.setFont("Helvetica-Bold", 12); c.drawString(x, y, "Patient"); y -= 14; c.setFont("Helvetica", 10)
        y = _draw_wrapped(c, f"Name: {patient_name or '—'}  |  Age: {age or '—'}", x, y)

        y -= 8; c.setFont("Helvetica-Bold", 12); c.drawString(x, y, "Triage"); y -= 14; c.setFont("Helvetica", 10)
        y = _draw_wrapped(c, f"Level: {tri.get('triage_level','—')}", x, y)
        y = _draw_wrapped(c, f"Actions: {', '.join(tri.get('actions', [])) or '—'}", x, y)
        if tri.get("reasons"): y = _draw_wrapped(c, "Reasons: " + "; ".join(tri["reasons"]), x, y)

        y -= 8; c.setFont("Helvetica-Bold", 12); c.drawString(x, y, "Transcript / Notes"); y -= 14; c.setFont("Helvetica", 10)
        y = _draw_wrapped(c, transcript or "—", x, y)

        y -= 8; c.setFont("Helvetica-Bold", 12); c.drawString(x, y, "Drug Information (reference)"); y -= 14; c.setFont("Helvetica", 10)
        if drugs:
            for d in drugs:
                y = _draw_wrapped(c, f"- {d.get('query','')}: { (d.get('indications') or '')[:300] }", x, y)
                if y < 80: c.showPage(); y = h - 40
        else:
            y = _draw_wrapped(c, "—", x, y)

        y -= 8; c.setFont("Helvetica-Bold", 12); c.drawString(x, y, "Nearby Doctors / Clinics"); y -= 14; c.setFont("Helvetica", 10)
        if doctors:
            for d in doctors[:10]:
                line = f"- {d.get('name','?')}  | Rating: {d.get('rating','-')} ({d.get('user_ratings_total','-')})  | {d.get('address','-')}"
                y = _draw_wrapped(c, line, x, y)
                if y < 80: c.showPage(); y = h - 40
        else:
            y = _draw_wrapped(c, "—", x, y)

        y -= 12; c.setFont("Helvetica-Bold", 11); c.drawString(x, y, "Disclaimer"); y -= 12; c.setFont("Helvetica", 9)
        y = _draw_wrapped(c, "This document is informational only and not a medical diagnosis or prescription. Seek advice from a licensed clinician.", x, y)

        c.showPage(); c.save(); buf.seek(0)
        return StreamingResponse(buf, media_type="application/pdf",
                                 headers={"Content-Disposition":"attachment; filename=careconnect_summary.pdf"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# ---- ESCALATE (demo) ----
@app.post("/escalate")
async def escalate(name: str = Form(...), contact: str = Form(...), message: str = Form(...)):
    os.makedirs("escalations", exist_ok=True)
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")
    path = os.path.join("escalations", f"escalation_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "contact": contact, "message": message, "ts": stamp}, f, ensure_ascii=False, indent=2)
    return {"status":"ok", "message":"Escalation recorded (demo).", "file": path}
