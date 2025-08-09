# main.py
import os
import re
import json
import sqlite3
import backoff
from pathlib import Path
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# ======================
# 0) 환경변수 로드
# ======================
load_dotenv()

# ======================
# 1) DB (로컬 영구 저장)
# ======================
DB_PATH = Path("data.db")

def _db_conn():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = _db_conn()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS contacts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT,
        name TEXT,
        phone TEXT,
        note TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS transcripts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT,
        utterance TEXT,
        reply TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    conn.close()

def save_contact_db(user_id, name, phone, note):
    conn = _db_conn()
    cur = conn.cursor()
    cur.execute("INSERT INTO contacts(user_id,name,phone,note) VALUES(?,?,?,?)",
                (user_id, name, phone, note))
    conn.commit()
    conn.close()

def save_transcript_db(user_id, utterance, reply):
    conn = _db_conn()
    cur = conn.cursor()
    cur.execute("INSERT INTO transcripts(user_id,utterance,reply) VALUES(?,?,?)",
                (user_id, utterance, reply))
    conn.commit()
    conn.close()

def list_contacts(limit=200):
    conn = _db_conn()
    cur = conn.cursor()
    cur.execute("SELECT id,user_id,name,phone,note,created_at FROM contacts ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

init_db()

# ======================
# 2) Google Sheets (옵션)
# ======================
SHEET_ID = os.getenv("SHEET_ID")
CONTACT_SHEET_NAME = os.getenv("CONTACT_SHEET_NAME", "contacts")
TRANSCRIPT_SHEET_NAME = os.getenv("TRANSCRIPT_SHEET_NAME", "transcripts")
GOOGLE_SA_JSON = os.getenv("GOOGLE_SA_JSON")
GOOGLE_SA_PATH = os.getenv("GOOGLE_SA_PATH")

_gs_ready = False
_ws_contacts = None
_ws_transcripts = None

def _kst_now_str():
    # 기록은 KST(+09:00) 기준
    return (datetime.now(timezone.utc) + timedelta(hours=9)).strftime("%Y-%m-%d %H:%M:%S")

def _init_sheets():
    global _gs_ready, _ws_contacts, _ws_transcripts
    if not SHEET_ID:
        _gs_ready = False
        return
    try:
        import gspread
        from google.oauth2.service_account import Credentials
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        if GOOGLE_SA_JSON:
            info = json.loads(GOOGLE_SA_JSON)
            creds = Credentials.from_service_account_info(info, scopes=scopes)
        elif GOOGLE_SA_PATH:
            creds = Credentials.from_service_account_file(GOOGLE_SA_PATH, scopes=scopes)
        else:
            _gs_ready = False
            return

        gc = gspread.authorize(creds)
        sh = gc.open_by_key(SHEET_ID)

        # contacts
        try:
            _ws_contacts = sh.worksheet(CONTACT_SHEET_NAME)
        except gspread.WorksheetNotFound:
            _ws_contacts = sh.add_worksheet(title=CONTACT_SHEET_NAME, rows=1000, cols=10)
            _ws_contacts.append_row(["created_at(KST)", "user_id", "name", "phone", "note"])
        # transcripts
        try:
            _ws_transcripts = sh.worksheet(TRANSCRIPT_SHEET_NAME)
        except gspread.WorksheetNotFound:
            _ws_transcripts = sh.add_worksheet(title=TRANSCRIPT_SHEET_NAME, rows=3000, cols=10)
            _ws_transcripts.append_row(["created_at(KST)", "user_id", "utterance", "reply"])

        _gs_ready = True
    except Exception:
        _gs_ready = False

def sheet_append_contact(user_id, name, phone, note):
    if not _gs_ready or _ws_contacts is None:
        return
    try:
        _ws_contacts.append_row(
            [_kst_now_str(), user_id or "", name or "", phone or "", note or ""],
            value_input_option="USER_ENTERED"
        )
    except Exception:
        pass

def sheet_append_transcript(user_id, utterance, reply):
    if not _gs_ready or _ws_transcripts is None:
        return
    try:
        max_len = 20000
        _ws_transcripts.append_row(
            [_kst_now_str(), user_id or "", (utterance or "")[:max_len], (reply or "")[:max_len]],
            value_input_option="USER_ENTERED"
        )
    except Exception:
        pass

_init_sheets()

# ======================
# 3) OpenAI 설정
# ======================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_ORG = os.getenv("OPENAI_ORG") or None
OPENAI_PROJECT = os.getenv("OPENAI_PROJECT") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")

SYSTEM_PROMPT = """
당신은 '행정사 상담·고객유치 전담 챗봇'이다.
원칙:
1) 불필요한 수다 금지. 사실·절차·선택지·다음 행동 제시.
2) 검색·외부링크 제안 금지(서버 미지원).
3) 첫 대화: 인사 → 가능한 분야 요약 → 한 줄 질문 → 안내.
4) 연락처 유도는 자연스럽게(이름/전화/희망 연락시간).
5) 불확실한 법률사안은 '확실치 않음'을 명시하고, 통상 절차와 서류 안내.
톤: 간결·단정·직진.
"""

client = OpenAI(api_key=OPENAI_API_KEY, organization=OPENAI_ORG, project=OPENAI_PROJECT)

# ======================
# 4) 카카오 응답 유틸
# ======================
PHONE_RE = re.compile(r"(01[016789])[-.\s]?\d{3,4}[-.\s]?\d{4}")
NAME_RE = re.compile(r"(이름|성함)\s*[:=]?\s*([가-힣]{2,4})")

WELCOME_TRIGGERS = {"웰컴", "시작", "시작하기", "hello", "hi", "/start"}
CONTACT_TRIGGERS = {"연락처 남기기", "연락처 남길게", "전화번호 남기기"}
HELP_TRIGGERS = {"도움말", "상담영역"}

def parse_name(text: str):
    m = NAME_RE.search(text or "")
    return m.group(2) if m else None

def parse_phone(text: str):
    m = PHONE_RE.search(text or "")
    return m.group(0).replace(" ", "").replace(".", "").replace("-", "") if m else None

def simple_text(text: str, quick=None):
    res = {"version": "2.0","template":{"outputs":[{"simpleText":{"text":text}}]}}
    if quick:
        res["template"]["quickReplies"] = quick
    return res

def quick(label: str, message_text: str | None = None):
    return {"label": label, "action": "message", "messageText": message_text or label}

def looks_like_welcome(utterance: str, intent_name: str | None = None) -> bool:
    u = (utterance or "").strip().lower()
    if u in WELCOME_TRIGGERS: return True
    if (intent_name or "").upper() in {"WELCOME","WELCOME_BLOCK"}: return True
    if u == "": return True
    return False

def quickset_default():
    return [quick("상담영역"), quick("연락처 남기기"), quick("진행 상황 공유")]

# ======================
# 5) 모델 호출
# ======================
@backoff.on_exception(backoff.expo, Exception, max_time=10)
def call_openai(user_text: str) -> str:
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.4,
        messages=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":user_text}
        ]
    )
    return resp.choices[0].message.content.strip()

# ======================
# 6) FastAPI 엔드포인트
# ======================
app = FastAPI()

class KakaoReq(BaseModel):
    userRequest: dict
    bot: dict | None = None
    intent: dict | None = None
    action: dict | None = None

@app.get("/health")
def health():
    return {"ok": True, "gsheets": _gs_ready}

@app.get("/admin/contacts")
def admin_contacts(token: str):
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden")
    rows = list_contacts()
    lines = ["id,user_id,name,phone,note,created_at"]
    for r in rows:
        rid, uid, name, phone, note, ts = r
        note_csv = (note or "").replace('"','""').replace("\n"," ")
        lines.append(f'{rid},{uid or ""},{name or ""},{phone or ""},"{note_csv}",{ts}')
    return PlainTextResponse("\n".join(lines), media_type="text/csv")

@app.post("/skill")
async def kakao_skill(req: Request):
    try:
        body = await req.json()
    except Exception:
        return JSONResponse(simple_text("요청 해석 오류. 잠시 후 다시 시도해주세요."))

    data = KakaoReq(**body)
    user = data.userRequest.get("user", {}) if data.userRequest else {}
    user_id = user.get("id") or user.get("properties", {}).get("appUserId") or "unknown"
    utter = data.userRequest.get("utterance", "") if data.userRequest else ""
    intent_name = (data.intent or {}).get("name")

    # 6-1) 웰컴
    if looks_like_welcome(utter, intent_name):
        return JSONResponse(simple_text(
            "안녕하세요. 행정사 상담 챗봇입니다.\n간단히 상황을 적어주시면 절차·서류·가능한 선택지를 바로 정리해 드립니다.\n\n무엇을 도와드릴까요?",
            quickset_default()
        ))

    # 6-2) 도움말
    if utter in HELP_TRIGGERS:
        return JSONResponse(simple_text(
            "주요 상담영역:\n• 행정심판·이의신청·진정·내용증명\n• 학교폭력(분쟁조정/행정심판)\n• 인허가(식품위생/공장등록/보완)\n• 출입국·비자(E-7/F-4/연장)\n• 법인/비영리(설립/정관/사업계획)\n• 정보공개청구·사실조회·사실확인서·녹취록",
            quickset_default()
        ))

    # 6-3) 연락처 유도 문구
    if utter in CONTACT_TRIGGERS:
        return JSONResponse(simple_text(
            "연락처 남기기 안내:\n형식 예시) 이름 김민수 / 010-1234-5678 / 평일 저녁 희망\n이름과 전화번호만 주셔도 됩니다.",
            quickset_default()
        ))

    # 6-4) 자연어에서 연락처 파싱 → 저장
    name = parse_name(utter)
    phone = parse_phone(utter)
    if phone:
        save_contact_db(user_id, name, phone, utter)
        sheet_append_contact(user_id, name, phone, utter)  # 실패해도 무시
        return JSONResponse(simple_text(
            "연락처가 안전하게 접수되었습니다. 담당자가 확인 후 연락드리겠습니다.",
            quickset_default()
        ))

    # 6-5) 일반 질의 → OpenAI
    try:
        gpt_reply = call_openai(utter)
        save_transcript_db(user_id, utter, gpt_reply)
        sheet_append_transcript(user_id, utter, gpt_reply)  # 실패해도 무시
        cta = "\n\n필요하시면 이름/연락처와 희망 연락시간을 남겨주세요."
        return JSONResponse(simple_text(gpt_reply + cta, quickset_default()))
    except Exception as e:
        return JSONResponse(simple_text(f"답변 생성 오류: {e}"))
