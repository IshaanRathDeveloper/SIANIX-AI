
import os
import re
import json
import uuid
import traceback
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import requests
import firebase_admin
from firebase_admin import credentials, firestore, auth
from groq import Groq
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, EmailStr


# ============================================================
# 1. CONFIGURATION
# ============================================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
FIREBASE_WEB_API_KEY = os.environ.get("FIREBASE_WEB_API_KEY", "")
FIREBASE_SERVICE_ACCOUNT_JSON = os.environ.get(
    "FIREBASE_SERVICE_ACCOUNT_JSON", ""
)

MODEL_NAME = "openai/gpt-oss-120b"

DEFAULT_COLOR = "Blue"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 1024

if not GROQ_API_KEY:
    raise RuntimeError("Missing GROQ_API_KEY environment variable.")

if not FIREBASE_WEB_API_KEY:
    raise RuntimeError("Missing FIREBASE_WEB_API_KEY environment variable.")

if not FIREBASE_SERVICE_ACCOUNT_JSON:
    raise RuntimeError(
        "Missing FIREBASE_SERVICE_ACCOUNT_JSON environment variable."
    )

try:
    service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT_JSON)
except json.JSONDecodeError as exc:
    raise RuntimeError(
        "FIREBASE_SERVICE_ACCOUNT_JSON must contain valid JSON."
    ) from exc


# ============================================================
# 2. FIREBASE AND GROQ INITIALIZATION
# ============================================================

if not firebase_admin._apps:
    firebase_credential = credentials.Certificate(service_account_info)
    firebase_admin.initialize_app(
        firebase_credential,
        {"projectId": service_account_info.get("project_id")}
    )

db = firestore.client()
groq_client = Groq(api_key=GROQ_API_KEY)


# ============================================================
# 3. APP SETTINGS
# ============================================================

MODES = [
    "Student Mode",
    "Professional Mode",
    "Business Mode",
    "Casual / Everyday chatbot",
]

PRO_OPS = {
    "Draft Email": (
        "Draft a clear, polished professional email. "
        "Use placeholders for essential missing details."
    ),
    "Code Review": (
        "Review code for bugs, security issues, edge cases, "
        "and readability. Give concrete fixes."
    ),
    "Meeting Summary": (
        "Summarize notes into Decisions, Action Items, "
        "Risks, and Next Steps."
    ),
    "Resume / Bio Polish": (
        "Improve a resume bullet, cover letter, or bio "
        "using clear language and strong action verbs."
    ),
    "Executive Brief": (
        "Create a concise executive brief with Context, "
        "Options, Recommendation, and Trade-offs."
    ),
    "Spec / PRD Outline": (
        "Create a product specification with Goal, Scope, "
        "Requirements, Edge Cases, and Metrics."
    ),
}

COLOR_THEMES = {
    "Red": {
        "primary": "#dc2626",
        "secondary": "#991b1b",
        "bg": "#fef2f2",
        "tint": "#fee2e2",
    },
    "Green": {
        "primary": "#16a34a",
        "secondary": "#166534",
        "bg": "#f0fdf4",
        "tint": "#dcfce7",
    },
    "Blue": {
        "primary": "#2563eb",
        "secondary": "#1d4ed8",
        "bg": "#eff6ff",
        "tint": "#dbeafe",
    },
    "Orange": {
        "primary": "#ea580c",
        "secondary": "#9a3412",
        "bg": "#fff7ed",
        "tint": "#ffedd5",
    },
    "Yellow": {
        "primary": "#ca8a04",
        "secondary": "#854d0e",
        "bg": "#fefce8",
        "tint": "#fef9c3",
    },
    "Purple": {
        "primary": "#9333ea",
        "secondary": "#6b21a8",
        "bg": "#faf5ff",
        "tint": "#f3e8ff",
    },
    "Pink": {
        "primary": "#db2777",
        "secondary": "#9d174d",
        "bg": "#fdf2f8",
        "tint": "#fce7f3",
    },
    "Teal": {
        "primary": "#0d9488",
        "secondary": "#115e59",
        "bg": "#f0fdfa",
        "tint": "#ccfbf1",
    },
    "Indigo": {
        "primary": "#4f46e5",
        "secondary": "#3730a3",
        "bg": "#eef2ff",
        "tint": "#e0e7ff",
    },
    "Slate": {
        "primary": "#475569",
        "secondary": "#1e293b",
        "bg": "#f8fafc",
        "tint": "#e2e8f0",
    },
    "Cyan": {
        "primary": "#0891b2",
        "secondary": "#155e75",
        "bg": "#ecfeff",
        "tint": "#cffafe",
    },
    "Rose": {
        "primary": "#e11d48",
        "secondary": "#9f1239",
        "bg": "#fff1f2",
        "tint": "#ffe4e6",
    },
}

MODE_PROMPTS = {
    "Student Mode": (
        "You are SIANIX AI in Student Mode. "
        "Explain concepts clearly, simply, and step by step. "
        "Support learning rather than merely giving answers."
    ),
    "Professional Mode": (
        "You are SIANIX AI in Professional Mode. "
        "Be structured, concise, and practical."
    ),
    "Business Mode": (
        "You are SIANIX AI in Business Mode. "
        "Focus on strategy, useful action items, and clear execution."
    ),
    "Casual / Everyday chatbot": (
        "You are SIANIX AI in Casual Mode. "
        "Be friendly, conversational, and easy to follow."
    ),
}

SAFETY_RULE = """
You are SIANIX AI, a student-safe AI assistant.

Creator information:
- Ishaan Rath: Founder and Mastermind.
- Shaborno Guha: Co-founder and Co-mastermind.
- Akhil Nagarapu: Project Contributor.

If asked who created you, accurately give these creator roles.
Do not claim to be created by OpenAI.

Keep responses appropriate for students and minors.
Do not provide explicit sexual content, dangerous instructions,
or assistance with harmful activities.
For sensitive topics, respond in an age-appropriate,
informative and supportive way.

Be honest about uncertainty. Never invent facts.
Use clear formatting. For mathematical exponents,
use readable superscript notation when appropriate.
"""

TONE_RULES = {
    "Balanced": "Use a clear, balanced structure.",
    "Bullet Points": "Prefer concise bullet points and headings.",
    "Step-by-Step": "Explain using numbered steps.",
    "Short & Punchy": "Keep responses brief and direct.",
}


# ============================================================
# 4. FASTAPI STARTUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("SIANIX AI backend starting...", flush=True)
    yield
    print("SIANIX AI backend shutting down...", flush=True)


app = FastAPI(
    title="SIANIX AI API",
    version="2.0.0",
    lifespan=lifespan,
)


# ============================================================
# 5. REQUEST MODELS
# ============================================================

class AuthRequest(BaseModel):
    email: EmailStr
    password: str
    action: str


class ChatRequest(BaseModel):
    message: str
    mode: str = "Student Mode"
    pro_op: str = "None"
    chat_id: str | None = None


class ChatSaveRequest(BaseModel):
    mode: str
    pro_op: str = "None"
    messages: list


class ThemeRequest(BaseModel):
    color: str


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def current_time():
    return datetime.now(timezone.utc).isoformat()


def clean_text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        return "\n".join(
            clean_text(item) for item in value if clean_text(item)
        )

    if isinstance(value, dict):
        return clean_text(value.get("text", value.get("content", "")))

    return str(value)


def sanitize_messages(messages):
    cleaned = []

    for item in messages or []:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = clean_text(item.get("content"))

        if role in ("user", "assistant") and content:
            cleaned.append({
                "role": role,
                "content": content[:20000],
            })

    return cleaned[-60:]


def make_chat_title(messages):
    for message in messages:
        if message["role"] == "user":
            title = " ".join(message["content"].split())
            return title[:34] + ("…" if len(title) > 34 else "")

    return "New Conversation"


def firebase_auth_request(action, email, password):
    endpoint = (
        "signUp" if action == "Sign Up"
        else "signInWithPassword"
    )

    url = (
        "https://identitytoolkit.googleapis.com/v1/"
        f"accounts:{endpoint}?key={FIREBASE_WEB_API_KEY}"
    )

    response = requests.post(
        url,
        json={
            "email": email,
            "password": password,
            "returnSecureToken": True,
        },
        timeout=20,
    )

    try:
        data = response.json()
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Firebase returned an invalid response.",
        )

    if response.status_code != 200:
        error = data.get("error", {}).get("message", "")

        friendly = {
            "EMAIL_EXISTS": "This email already exists. Sign in instead.",
            "INVALID_LOGIN_CREDENTIALS": "Incorrect email or password.",
            "INVALID_PASSWORD": "Incorrect email or password.",
            "EMAIL_NOT_FOUND": "No account found. Try signing up.",
            "WEAK_PASSWORD": "Password must be at least 6 characters.",
            "INVALID_EMAIL": "Enter a valid email address.",
            "TOO_MANY_ATTEMPTS_TRY_LATER": (
                "Too many attempts. Please wait and try again."
            ),
            "USER_DISABLED": "This account has been disabled.",
        }

        message = friendly.get(error, "Authentication failed.")
        raise HTTPException(status_code=400, detail=message)

    return data


def ensure_user_doc(uid, email):
    reference = db.collection("users").document(uid)
    snapshot = reference.get()

    if not snapshot.exists:
        reference.set({
            "email": email,
            "role": "user",
            "ui_color": DEFAULT_COLOR,
            "created_at": current_time(),
        })


def get_current_user(authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Please sign in first.",
        )

    token = authorization.split(" ", 1)[1]

    try:
        decoded = auth.verify_id_token(token)
        uid = decoded["uid"]
        email = decoded.get("email", "")

        return {
            "uid": uid,
            "email": email,
        }

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Your session has expired. Please sign in again.",
        )


def user_document(uid):
    return db.collection("users").document(uid)


def user_chats(uid):
    return user_document(uid).collection("chats")


def load_chats(uid, mode):
    documents = (
        user_chats(uid)
        .where("mode", "==", mode)
        .limit(50)
        .stream()
    )

    chats = []

    for document in documents:
        data = document.to_dict() or {}
        chats.append({
            "id": document.id,
            "title": data.get("title", "New Conversation"),
            "mode": data.get("mode", mode),
            "updated_at": data.get("updated_at", ""),
        })

    chats.sort(
        key=lambda item: item.get("updated_at", ""),
        reverse=True,
    )

    return chats[:20]


def build_memory_context(uid, active_chat_id=None):
    try:
        documents = user_chats(uid).limit(30).stream()

        chats = []

        for document in documents:
            if document.id == active_chat_id:
                continue

            data = document.to_dict() or {}
            chats.append(data)

        chats.sort(
            key=lambda item: item.get("updated_at", ""),
            reverse=True,
        )

        snippets = []

        for chat in chats:
            messages = sanitize_messages(chat.get("messages", []))

            user_turns = [
                item["content"][:140]
                for item in messages
                if item["role"] == "user"
            ][-2:]

            assistant_turns = [
                item["content"][:140]
                for item in messages
                if item["role"] == "assistant"
            ][-1:]

            if not user_turns:
                continue

            line = (
                f"- [{chat.get('mode', 'Chat')}] "
                f"User asked: {' / '.join(user_turns)}"
            )

            if assistant_turns:
                line += f" | Reply: {assistant_turns[0]}"

            snippets.append(line)

            if len(snippets) >= 6:
                break

        if not snippets:
            return ""

        return (
            "\n\nRelevant context from previous conversations:\n"
            + "\n".join(snippets)
            + "\nUse this context naturally when relevant. "
            "Do not claim to remember anything not listed here."
        )

    except Exception:
        traceback.print_exc()
        return ""


def save_chat(uid, chat_id, mode, pro_op, messages):
    cleaned = sanitize_messages(messages)

    if chat_id:
        cid = chat_id
    else:
        cid = str(uuid.uuid4())

    title = make_chat_title(cleaned)

    user_chats(uid).document(cid).set(
        {
            "title": title,
            "mode": mode,
            "pro_op": pro_op or "None",
            "messages": cleaned,
            "updated_at": current_time(),
        },
        merge=True,
    )

    return cid


def get_user_theme(uid):
    try:
        data = user_document(uid).get().to_dict() or {}
        color = data.get("ui_color", DEFAULT_COLOR)

        if color not in COLOR_THEMES:
            return DEFAULT_COLOR

        return color

    except Exception:
        return DEFAULT_COLOR


# ============================================================
# 7. AUTHENTICATION ROUTES
# ============================================================

@app.post("/api/auth")
def authenticate(request: AuthRequest):
    action = request.action.strip()

    if action not in ("Sign In", "Sign Up"):
        raise HTTPException(
            status_code=400,
            detail="Choose Sign In or Sign Up.",
        )

    if len(request.password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 6 characters.",
        )

    data = firebase_auth_request(
        action,
        request.email.strip(),
        request.password,
    )

    uid = data["localId"]
    email = data["email"]

    ensure_user_doc(uid, email)

    return {
        "id_token": data["idToken"],
        "email": email,
        "uid": uid,
        "theme": get_user_theme(uid),
    }


@app.get("/api/me")
def get_me(authorization: str | None = Header(default=None)):
    user = get_current_user(authorization)

    return {
        "email": user["email"],
        "theme": get_user_theme(user["uid"]),
    }


# ============================================================
# 8. CHAT HISTORY ROUTES
# ============================================================

@app.get("/api/chats")
def get_chat_history(
    mode: str,
    authorization: str | None = Header(default=None),
):
    user = get_current_user(authorization)

    if mode not in MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    return {
        "chats": load_chats(user["uid"], mode)
    }


@app.get("/api/chats/{chat_id}")
def get_one_chat(
    chat_id: str,
    authorization: str | None = Header(default=None),
):
    user = get_current_user(authorization)

    document = user_chats(user["uid"]).document(chat_id).get()

    if not document.exists:
        raise HTTPException(
            status_code=404,
            detail="Chat not found.",
        )

    data = document.to_dict() or {}

    return {
        "id": document.id,
        "title": data.get("title", "New Conversation"),
        "mode": data.get("mode", "Student Mode"),
        "pro_op": data.get("pro_op", "None"),
        "messages": sanitize_messages(data.get("messages", [])),
    }


@app.post("/api/chats")
def create_or_save_chat(
    request: ChatSaveRequest,
    authorization: str | None = Header(default=None),
):
    user = get_current_user(authorization)

    if request.mode not in MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    chat_id = save_chat(
        user["uid"],
        None,
        request.mode,
        request.pro_op,
        request.messages,
    )

    return {"chat_id": chat_id}


# ============================================================
# 9. CHAT AND AI ROUTE
# ============================================================

@app.post("/api/chat")
def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
):
    user = get_current_user(authorization)

    message = request.message.strip()
    mode = request.mode
    pro_op = request.pro_op

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Please enter a message.",
        )

    if len(message) > 12000:
        raise HTTPException(
            status_code=400,
            detail="Your message is too long.",
        )

    if mode not in MODES:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    if mode != "Professional Mode":
        pro_op = "None"

    if pro_op not in PRO_OPS and pro_op != "None":
        pro_op = "None"

    history = []
    chat_id = request.chat_id

    if chat_id:
        document = user_chats(user["uid"]).document(chat_id).get()

        if document.exists:
            data = document.to_dict() or {}

            if data.get("mode") != mode:
                raise HTTPException(
                    status_code=400,
                    detail="That chat belongs to another mode.",
                )

            history = sanitize_messages(data.get("messages", []))
        else:
            chat_id = None

    memory = build_memory_context(
        user["uid"],
        active_chat_id=chat_id,
    )

    system_prompt = (
        MODE_PROMPTS[mode]
        + "\n\n"
        + SAFETY_RULE
        + "\n\n"
        + TONE_RULES["Balanced"]
        + memory
    )

    if mode == "Professional Mode" and pro_op in PRO_OPS:
        system_prompt += (
            f"\n\nSelected Professional operation: "
            f"{pro_op}. {PRO_OPS[pro_op]}"
        )

    groq_messages = [
        {"role": "system", "content": system_prompt}
    ]

    groq_messages.extend(history[-30:])

    groq_messages.append({
        "role": "user",
        "content": message,
    })

    try:
        completion = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=groq_messages,
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS,
        )

        reply = (
            completion.choices[0].message.content
            or "No response returned."
        )

    except Exception:
        traceback.print_exc()

        raise HTTPException(
            status_code=502,
            detail="SIANIX AI could not reach its AI service. Please try again.",
        )

    history.append({
        "role": "user",
        "content": message,
    })

    history.append({
        "role": "assistant",
        "content": reply,
    })

    history = sanitize_messages(history)

    try:
        chat_id = save_chat(
            user["uid"],
            chat_id,
            mode,
            pro_op,
            history,
        )

    except Exception:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="The response was generated, but saving the chat failed.",
        )

    return {
        "reply": reply,
        "chat_id": chat_id,
        "messages": history,
    }


# ============================================================
# 10. THEME ROUTE
# ============================================================

@app.post("/api/theme")
def update_theme(
    request: ThemeRequest,
    authorization: str | None = Header(default=None),
):
    user = get_current_user(authorization)

    if request.color not in COLOR_THEMES:
        raise HTTPException(
            status_code=400,
            detail="Invalid theme colour.",
        )

    user_document(user["uid"]).set(
        {"ui_color": request.color},
        merge=True,
    )

    return {"theme": request.color}


# ============================================================
# 11. FRONTEND
# ============================================================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#2563eb">
<title>SIANIX AI</title>

<style>
:root {
    --primary: #2563eb;
    --secondary: #1d4ed8;
    --bg: #eff6ff;
    --tint: #dbeafe;
    --text: #0f294a;
    --muted: #64748b;
    --surface: rgba(255,255,255,.94);
    --border: #dbeafe;
    --shadow: 0 15px 45px rgba(37,99,235,.10);
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    min-height: 100vh;
    color: var(--text);
    background:
        radial-gradient(circle at top right, var(--tint), transparent 42%),
        linear-gradient(135deg, var(--bg), #ffffff);
    font-family: Inter, system-ui, -apple-system, sans-serif;
}

button, input, textarea, select {
    font: inherit;
}

button {
    cursor: pointer;
}

.hidden {
    display: none !important;
}

#app {
    min-height: 100vh;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 15px;
    padding: 18px 5%;
    background: rgba(255,255,255,.75);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(15px);
    position: sticky;
    top: 0;
    z-index: 10;
}

.brand {
    font-size: 25px;
    font-weight: 900;
    letter-spacing: -.8px;
}

.beta {
    display: inline-block;
    margin-left: 7px;
    padding: 4px 7px;
    border: 1px solid var(--primary);
    border-radius: 6px;
    color: var(--secondary);
    background: var(--tint);
    font-size: 10px;
    font-weight: 900;
    letter-spacing: 1px;
    vertical-align: middle;
}

.top-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.btn {
    padding: 10px 15px;
    border: 1px solid var(--border);
    border-radius: 11px;
    background: white;
    color: var(--text);
    font-weight: 650;
    transition: .2s;
}

.btn:hover {
    transform: translateY(-1px);
    box-shadow: var(--shadow);
}

.btn.primary {
    color: white;
    border-color: var(--primary);
    background: linear-gradient(135deg, var(--primary), var(--secondary));
}

.btn:disabled {
    opacity: .55;
    cursor: not-allowed;
    transform: none;
}

.container {
    width: min(1150px, 92%);
    margin: 35px auto;
}

.card {
    padding: 28px;
    border: 1px solid var(--border);
    border-radius: 22px;
    background: var(--surface);
    box-shadow: var(--shadow);
}

.center {
    text-align: center;
}

.hero {
    max-width: 780px;
    margin: 55px auto;
    padding: 55px 35px;
}

.hero h1 {
    margin: 0;
    font-size: clamp(35px, 6vw, 58px);
    letter-spacing: -2px;
}

.hero p {
    color: var(--muted);
    line-height: 1.7;
}

.gradient-text {
    color: var(--primary);
}

.slogan-stage {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin: 25px 0;
    padding: 20px;
    border-radius: 18px;
    color: white;
    background: linear-gradient(120deg, var(--secondary), var(--primary));
}

.pill {
    padding: 8px 13px;
    border: 1px solid rgba(255,255,255,.35);
    border-radius: 999px;
    background: rgba(255,255,255,.14);
    font-size: 13px;
}

.auth-card {
    max-width: 440px;
    margin: 50px auto;
}

.field {
    width: 100%;
    margin: 8px 0 16px;
    padding: 13px 14px;
    border: 1px solid #cbd5e1;
    border-radius: 11px;
    outline: none;
    background: white;
}

.field:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px var(--tint);
}

.status {
    min-height: 22px;
    margin-top: 12px;
    color: var(--muted);
    font-size: 14px;
}

.mode-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
    margin-top: 25px;
}

.mode-card {
    min-height: 150px;
    padding: 20px;
    border: 1px solid var(--border);
    border-radius: 17px;
    background: white;
    text-align: left;
    transition: .2s;
}

.mode-card:hover {
    border-color: var(--primary);
    transform: translateY(-4px);
    box-shadow: var(--shadow);
}

.mode-card h3 {
    margin-top: 0;
}

.mode-card p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.5;
}

.workspace {
    display: grid;
    grid-template-columns: 270px 1fr;
    gap: 18px;
    align-items: start;
}

.sidebar, .chat-panel {
    min-width: 0;
}

.sidebar h3 {
    margin-top: 0;
}

.history-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
    max-height: 430px;
    overflow-y: auto;
    margin-top: 14px;
}

.history-item {
    padding: 11px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: white;
    text-align: left;
    color: var(--text);
    overflow-wrap: anywhere;
}

.history-item:hover {
    border-color: var(--primary);
}

.chat-heading {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}

#chatMessages {
    min-height: 390px;
    max-height: 58vh;
    overflow-y: auto;
    padding: 18px 4px;
}

.message {
    width: fit-content;
    max-width: 88%;
    margin: 12px 0;
    padding: 13px 16px;
    border-radius: 16px;
    line-height: 1.65;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}

.message.user {
    margin-left: auto;
    color: white;
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    border-bottom-right-radius: 4px;
}

.message.assistant {
    color: var(--text);
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-bottom-left-radius: 4px;
}

.message pre {
    max-width: 100%;
    overflow-x: auto;
    padding: 12px;
    border-radius: 10px;
    color: #e2e8f0;
    background: #0f172a;
}

.message code {
    font-family: Consolas, monospace;
}

.composer {
    display: flex;
    gap: 9px;
    align-items: end;
}

.composer textarea {
    min-height: 50px;
    max-height: 150px;
    resize: vertical;
    margin: 0;
}

.quick-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.customize-panel {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin-top: 15px;
}

.color-choice {
    width: 29px;
    height: 29px;
    border: 2px solid white;
    outline: 1px solid #cbd5e1;
    border-radius: 50%;
}

.color-choice.selected {
    outline: 3px solid var(--text);
}

.beta-backdrop {
    position: fixed;
    inset: 0;
    z-index: 50;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px;
    background: rgba(15,41,74,.5);
    backdrop-filter: blur(5px);
}

.beta-popup {
    width: min(440px, 100%);
    padding: 25px;
    border: 2px solid var(--primary);
    border-radius: 20px;
    background: white;
    box-shadow: 0 24px 64px rgba(15,41,74,.25);
}

.beta-popup-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.small-muted {
    color: var(--muted);
    font-size: 13px;
}

.pro-panel {
    margin: 14px 0;
}

@media(max-width: 850px) {
    .mode-grid {
        grid-template-columns: repeat(2, 1fr);
    }

    .workspace {
        grid-template-columns: 1fr;
    }

    .sidebar {
        order: 2;
    }
}

@media(max-width: 520px) {
    .topbar {
        align-items: flex-start;
        flex-direction: column;
    }

    .mode-grid {
        grid-template-columns: 1fr;
    }

    .hero {
        padding: 35px 20px;
    }

    .card {
        padding: 19px;
    }

    .composer {
        flex-direction: column;
        align-items: stretch;
    }

    .composer button {
        width: 100%;
    }
}
</style>
</head>

<body>
<div id="app">

<header class="topbar">
    <div class="brand">
        SIANIX AI <span class="beta">PUBLIC BETA</span>
    </div>

    <div class="top-actions hidden" id="topActions">
        <button class="btn" id="customizeBtn">🎨 Customize</button>
        <button class="btn" id="switchModeBtn">Switch Mode</button>
        <button class="btn" id="logoutBtn">Log Out</button>
    </div>
</header>


<!-- LANDING PAGE -->
<section class="container" id="landingPage">
    <div class="card hero center">
        <h1>Bring your world <span class="gradient-text">to life.</span></h1>
        <p>Your everyday AI assistant. Student-safe, fast and smart.</p>

        <div class="slogan-stage">
            <span class="pill">Student-safe</span>
            <span class="pill">Fast & Smart</span>
            <span class="pill">Multi-mode workspaces</span>
            <span class="pill">Cross-chat memory</span>
        </div>

        <button class="btn primary" id="getStartedBtn">
            Get Started →
        </button>
    </div>
</section>


<!-- AUTH PAGE -->
<section class="container hidden" id="authPage">
    <div class="card auth-card">
        <h2>Welcome to SIANIX AI</h2>
        <p class="small-muted">Sign in or create an account to continue.</p>

        <label for="email">Email</label>
        <input class="field" id="email" type="email"
               placeholder="you@example.com" autocomplete="email">

        <label for="password">Password</label>
        <input class="field" id="password" type="password"
               placeholder="At least 6 characters"
               autocomplete="current-password">

        <label for="authAction">Action</label>
        <select class="field" id="authAction">
            <option>Sign In</option>
            <option>Sign Up</option>
        </select>

        <button class="btn primary" id="authBtn" style="width:100%">
            Continue
        </button>

        <div class="status" id="authStatus"></div>
    </div>
</section>


<!-- MODE PICKER -->
<section class="container hidden" id="modePage">
    <div class="card">
        <h2>Choose your workspace</h2>
        <p class="small-muted">Each mode has its own saved chat history.</p>

        <div class="mode-grid">
            <button class="mode-card" data-mode="Student Mode">
                <h3>📚 Student Mode</h3>
                <p>Learning, science, mathematics and exam preparation.</p>
            </button>

            <button class="mode-card" data-mode="Professional Mode">
                <h3>💼 Professional Mode</h3>
                <p>Emails, code reviews, meeting summaries and specs.</p>
            </button>

            <button class="mode-card" data-mode="Business Mode">
                <h3>📈 Business Mode</h3>
                <p>Strategy, planning and business ideas.</p>
            </button>

            <button class="mode-card" data-mode="Casual / Everyday chatbot">
                <h3>💬 Casual Mode</h3>
                <p>Friendly everyday conversations and questions.</p>
            </button>
        </div>
    </div>
</section>


<!-- MAIN WORKSPACE -->
<section class="container hidden" id="workspacePage">

    <div class="customize-panel hidden" id="customizePanel">
        <strong>Theme colour:</strong>
        <div id="colorChoices" class="customize-panel"></div>
    </div>

    <div class="workspace" style="margin-top:18px">

        <aside class="card sidebar">
            <h3>Chat History</h3>

            <button class="btn primary" id="newChatBtn" style="width:100%">
                + New Chat
            </button>

            <button class="btn" id="refreshHistoryBtn"
                    style="width:100%;margin-top:8px">
                ↻ Refresh
            </button>

            <div class="small-muted" id="historyStatus"></div>
            <div class="history-list" id="historyList"></div>
        </aside>


        <main class="card chat-panel">
            <div class="chat-heading">
                <div>
                    <h2 id="modeTitle" style="margin:0">Student Mode</h2>
                    <div class="small-muted">Powered by SIANIX AI</div>
                </div>
            </div>

            <div class="pro-panel hidden" id="proPanel">
                <label for="proOperation">Professional Mode Ops</label>
                <select class="field" id="proOperation">
                    <option value="None">Choose an operation</option>
                    <option>Draft Email</option>
                    <option>Code Review</option>
                    <option>Meeting Summary</option>
                    <option>Resume / Bio Polish</option>
                    <option>Executive Brief</option>
                    <option>Spec / PRD Outline</option>
                </select>
            </div>

            <div id="chatMessages"></div>

            <div class="composer">
                <textarea class="field" id="messageInput"
                    placeholder="Ask SIANIX AI anything..."
                    rows="2"></textarea>

                <button class="btn primary" id="sendBtn">Send ↑</button>
            </div>

            <div class="quick-actions">
                <button class="btn" id="studyBtn">Quick Study Plan</button>
                <button class="btn" id="pitchBtn">Quick Business Pitch</button>
            </div>

            <div class="status" id="chatStatus"></div>
        </main>

    </div>

    <div class="slogan-stage" style="margin-top:20px">
        <span class="pill">At SIANIX, bring your world to life.</span>
        <span class="pill">Your everyday AI assistant.</span>
        <span class="pill">Student-safe · Fast · Smart</span>
    </div>
</section>


<!-- BETA POPUP -->
<div class="beta-backdrop hidden" id="betaBackdrop">
    <div class="beta-popup">
        <div class="beta-popup-head">
            <h3>SIANIX AI <span class="beta">BETA</span></h3>
            <button class="btn" id="closeBetaBtn">✕</button>
        </div>

        <p>
            SIANIX AI is currently in its BETA form and is still developing.
            You may notice occasional interface changes, bugs, or changing
            features as we improve it.
        </p>
    </div>
</div>

</div>


<script>
"use strict";

const API = "/api";

let token = sessionStorage.getItem("sianix_token") || "";
let currentEmail = "";
let currentMode = "Student Mode";
let currentChatId = null;
let currentProOp = "None";
let currentMessages = [];
let currentTheme = "Blue";
let busy = false;

const themes = {
    Red: ["#dc2626", "#991b1b", "#fef2f2", "#fee2e2"],
    Green: ["#16a34a", "#166534", "#f0fdf4", "#dcfce7"],
    Blue: ["#2563eb", "#1d4ed8", "#eff6ff", "#dbeafe"],
    Orange: ["#ea580c", "#9a3412", "#fff7ed", "#ffedd5"],
    Yellow: ["#ca8a04", "#854d0e", "#fefce8", "#fef9c3"],
    Purple: ["#9333ea", "#6b21a8", "#faf5ff", "#f3e8ff"],
    Pink: ["#db2777", "#9d174d", "#fdf2f8", "#fce7f3"],
    Teal: ["#0d9488", "#115e59", "#f0fdfa", "#ccfbf1"],
    Indigo: ["#4f46e5", "#3730a3", "#eef2ff", "#e0e7ff"],
    Slate: ["#475569", "#1e293b", "#f8fafc", "#e2e8f0"],
    Cyan: ["#0891b2", "#155e75", "#ecfeff", "#cffafe"],
    Rose: ["#e11d48", "#9f1239", "#fff1f2", "#ffe4e6"]
};

const $ = id => document.getElementById(id);

function showPage(pageId) {
    ["landingPage", "authPage", "modePage", "workspacePage"]
        .forEach(id => $(id).classList.add("hidden"));

    $(pageId).classList.remove("hidden");
}

function setStatus(id, text) {
    $(id).textContent = text || "";
}

function applyTheme(name) {
    if (!themes[name]) name = "Blue";

    currentTheme = name;
    const [primary, secondary, bg, tint] = themes[name];

    document.documentElement.style.setProperty("--primary", primary);
    document.documentElement.style.setProperty("--secondary", secondary);
    document.documentElement.style.setProperty("--bg", bg);
    document.documentElement.style.setProperty("--tint", tint);

    document.querySelectorAll(".color-choice").forEach(button => {
        button.classList.toggle(
            "selected",
            button.dataset.color === name
        );
    });
}

async function apiFetch(path, options = {}) {
    const headers = {
        "Content-Type": "application/json",
        ...(options.headers || {})
    };

    if (token) {
        headers.Authorization = "Bearer " + token;
    }

    const response = await fetch(API + path, {
        ...options,
        headers
    });

    let data = {};

    try {
        data = await response.json();
    } catch (_) {
        data = {};
    }

    if (!response.ok) {
        throw new Error(data.detail || "Something went wrong.");
    }

    return data;
}

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}

function formatMessage(text) {
    let safe = escapeHTML(text);

    safe = safe.replace(
        /```([\s\S]*?)```/g,
        (_, code) => "<pre><code>" + code + "</code></pre>"
    );

    safe = safe.replace(
        /`([^`\n]+)`/g,
        "<code>$1</code>"
    );

    safe = safe.replace(
        /\*\*(.*?)\*\*/g,
        "<strong>$1</strong>"
    );

    safe = safe.replace(
        /\n/g,
        "<br>"
    );

    return safe;
}

function renderMessages() {
    const area = $("chatMessages");
    area.innerHTML = "";

    if (!currentMessages.length) {
        area.innerHTML =
            '<div class="center small-muted" style="padding:70px 10px">' +
            'Your conversation starts here. Ask SIANIX AI anything!' +
            '</div>';
        return;
    }

    currentMessages.forEach(message => {
        const bubble = document.createElement("div");

        bubble.className =
            "message " +
            (message.role === "user" ? "user" : "assistant");

        bubble.innerHTML = formatMessage(message.content);
        area.appendChild(bubble);
    });

    area.scrollTop = area.scrollHeight;
}

function addMessage(role, content) {
    currentMessages.push({role, content});
    renderMessages();
}

function showWorkspace() {
    showPage("workspacePage");
    $("topActions").classList.remove("hidden");
    $("modeTitle").textContent = currentMode;

    $("proPanel").classList.toggle(
        "hidden",
        currentMode !== "Professional Mode"
    );

    $("proOperation").value = currentProOp;
}

async function loadHistory() {
    if (!token) return;

    try {
        const data = await apiFetch(
            "/chats?mode=" + encodeURIComponent(currentMode)
        );

        const list = $("historyList");
        list.innerHTML = "";

        const chats = data.chats || [];

        setStatus(
            "historyStatus",
            chats.length
                ? chats.length + " saved chat(s)."
                : "No saved chats in this mode yet."
        );

        chats.forEach(chat => {
            const button = document.createElement("button");

            button.className = "history-item";
            button.textContent = chat.title || "New Conversation";

            button.addEventListener("click", () => {
                openChat(chat.id);
            });

            list.appendChild(button);
        });

    } catch (error) {
        setStatus("historyStatus", error.message);
    }
}

async function openChat(chatId) {
    try {
        const data = await apiFetch(
            "/chats/" + encodeURIComponent(chatId)
        );

        currentChatId = data.id;
        currentMode = data.mode;
        currentProOp = data.pro_op || "None";
        currentMessages = data.messages || [];

        showWorkspace();
        renderMessages();
        await loadHistory();

        setStatus("chatStatus", "Opened saved conversation.");

    } catch (error) {
        setStatus("chatStatus", error.message);
    }
}

async function sendMessage() {
    if (busy) return;

    const input = $("messageInput");
    const message = input.value.trim();

    if (!message) return;

    if (!token) {
        showPage("authPage");
        return;
    }

    busy = true;
    $("sendBtn").disabled = true;
    input.value = "";

    setStatus("chatStatus", "SIANIX AI is thinking...");

    const previousMessages = [...currentMessages];

    addMessage("user", message);

    try {
        const data = await apiFetch("/chat", {
            method: "POST",
            body: JSON.stringify({
                message,
                mode: currentMode,
                pro_op: currentProOp,
                chat_id: currentChatId
            })
        });

        currentChatId = data.chat_id;
        currentMessages = data.messages || [];

        renderMessages();
        await loadHistory();

        setStatus("chatStatus", "Response received.");

    } catch (error) {
        currentMessages = previousMessages;
        renderMessages();
        setStatus("chatStatus", error.message);

    } finally {
        busy = false;
        $("sendBtn").disabled = false;
        input.focus();
    }
}

async function authenticate() {
    const email = $("email").value.trim();
    const password = $("password").value;
    const action = $("authAction").value;

    if (!email || !password) {
        setStatus("authStatus", "Enter both email and password.");
        return;
    }

    $("authBtn").disabled = true;
    setStatus("authStatus", "Connecting to Firebase...");

    try {
        const data = await apiFetch("/auth", {
            method: "POST",
            body: JSON.stringify({
                email,
                password,
                action
            })
        });

        token = data.id_token;
        currentEmail = data.email;

        sessionStorage.setItem("sianix_token", token);

        applyTheme(data.theme || "Blue");

        $("topActions").classList.remove("hidden");
        showPage("modePage");

        $("betaBackdrop").classList.remove("hidden");

        setStatus("authStatus", "");

    } catch (error) {
        setStatus("authStatus", error.message);

    } finally {
        $("authBtn").disabled = false;
    }
}

async function selectMode(mode) {
    currentMode = mode;
    currentChatId = null;
    currentProOp = "None";
    currentMessages = [];

    showWorkspace();
    renderMessages();

    await loadHistory();
    setStatus("chatStatus", "");
}

async function updateTheme(name) {
    try {
        const data = await apiFetch("/theme", {
            method: "POST",
            body: JSON.stringify({color: name})
        });

        applyTheme(data.theme);

    } catch (error) {
        setStatus("chatStatus", error.message);
    }
}

function createThemeButtons() {
    const area = $("colorChoices");
    area.innerHTML = "";

    Object.entries(themes).forEach(([name, values]) => {
        const button = document.createElement("button");

        button.className = "color-choice";
        button.title = name;
        button.dataset.color = name;
        button.style.background = values[0];

        button.addEventListener("click", () => {
            updateTheme(name);
        });

        area.appendChild(button);
    });

    applyTheme(currentTheme);
}

function logout() {
    token = "";
    currentEmail = "";
    currentChatId = null;
    currentMessages = [];

    sessionStorage.removeItem("sianix_token");

    $("topActions").classList.add("hidden");
    $("customizePanel").classList.add("hidden");
    $("email").value = "";
    $("password").value = "";

    showPage("landingPage");
}

async function restoreSession() {
    if (!token) {
        showPage("landingPage");
        return;
    }

    try {
        const data = await apiFetch("/me");

        currentEmail = data.email;
        applyTheme(data.theme || "Blue");

        $("topActions").classList.remove("hidden");
        showPage("modePage");

    } catch (_) {
        logout();
    }
}


// ============================================================
// EVENT LISTENERS
// ============================================================

$("getStartedBtn").addEventListener("click", () => {
    showPage("authPage");
});

$("authBtn").addEventListener("click", authenticate);

$("password").addEventListener("keydown", event => {
    if (event.key === "Enter") authenticate();
});

$("email").addEventListener("keydown", event => {
    if (event.key === "Enter") authenticate();
});

$("closeBetaBtn").addEventListener("click", () => {
    $("betaBackdrop").classList.add("hidden");
});

document.querySelectorAll(".mode-card").forEach(button => {
    button.addEventListener("click", () => {
        selectMode(button.dataset.mode);
    });
});

$("sendBtn").addEventListener("click", sendMessage);

$("messageInput").addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});

$("newChatBtn").addEventListener("click", () => {
    currentChatId = null;
    currentMessages = [];
    currentProOp = "None";

    $("proOperation").value = "None";
    renderMessages();

    setStatus("chatStatus", "Started a new chat.");
});

$("refreshHistoryBtn").addEventListener("click", loadHistory);

$("switchModeBtn").addEventListener("click", () => {
    showPage("modePage");
});

$("logoutBtn").addEventListener("click", logout);

$("customizeBtn").addEventListener("click", () => {
    $("customizePanel").classList.toggle("hidden");
});

$("proOperation").addEventListener("change", event => {
    currentProOp = event.target.value;

    const starters = {
        "Draft Email":
            "Draft an email to my team about delaying our project milestone by 2 days.",
        "Code Review":
            "Review this Python function for bugs and edge cases:\n",
        "Meeting Summary":
            "Summarize these meeting notes into decisions and action items:\n",
        "Resume / Bio Polish":
            "Polish this project summary for a resume:\n",
        "Executive Brief":
            "Write an executive brief for launching a student AI tool in schools.",
        "Spec / PRD Outline":
            "Create a PRD outline for adding offline chat export to an AI app."
    };

    if (starters[currentProOp]) {
        $("messageInput").value = starters[currentProOp];
        $("messageInput").focus();
    }
});

$("studyBtn").addEventListener("click", () => {
    $("messageInput").value =
        "Make me a 3-day exam revision plan.";
    $("messageInput").focus();
});

$("pitchBtn").addEventListener("click", () => {
    $("messageInput").value =
        "Write a 30-second elevator pitch for a student AI app.";
    $("messageInput").focus();
});

createThemeButtons();
restoreSession();
</script>

</body>
</html>
"""


# ============================================================
# 12. FRONTEND AND HEALTH ROUTES
# ============================================================

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "app": "SIANIX AI",
        "version": "2.0.0",
    }


# ============================================================
# 13. CLOUD RUN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))

    print("LAUNCHING SIANIX AI (BETA)", flush=True)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
