import os
import re
import time
import asyncio
from dataclasses import dataclass
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
    inference,
    room_io,
)

# STT / TTS — imported lazily so text-only mode still works if not installed
def _get_stt():
    return None  # text-only  # text-only mode

def _get_vad():
    try:
        from livekit.plugins.silero import VAD
        vad = VAD.load(min_silence_duration=0.3, prefix_padding_duration=0.1)
        print("[VAD] silero loaded OK", flush=True)
        return vad
    except Exception as e:
        print(f"[VAD] silero not available: {e}", flush=True)
        return None

def _get_tts():
    return None  # text-only

_room_ref = None

async def _say(session, text: str) -> None:
    """Publish text to frontend via LiveKit data channel."""
    global _room_ref
    import json
    payload = json.dumps({"type": "agent_message", "text": text}).encode()
    # Retry until local_participant is available (max 5s)
    for attempt in range(50):
        try:
            room = _room_ref
            if room and room.local_participant:
                await room.local_participant.publish_data(
                    payload, reliable=True, topic="lk.agent_msg"
                )
                return
        except Exception:
            pass
        await asyncio.sleep(0.1)
    print(f"[SAY timeout] {text[:50]}", flush=True)




try:
    from livekit.agents import llm as lk_llm
except Exception:
    lk_llm = None


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env.local"), override=True)


@dataclass
class InterviewData:
    stage: str = "intro"
    stage_started_at: float = 0.0

    intro_q_idx: int = 0
    exp_q_idx: int = 0

    intro_answers: int = 0
    exp_answers: int = 0

    busy: bool = False
    terminated: bool = False

    name: str = ""
    target_role: str = ""
    experience_title: str = ""

    intro_text: list[str] = None
    exp_text: list[str] = None

    studying: str = ""

    last_agent_msg_at: float = 0.0
    ack_i: int = 0
    last_ack: str = ""

    def __post_init__(self):
        self.intro_text = self.intro_text or []
        self.exp_text = self.exp_text or []


INTRO_PROMPTS = [
    "Tell me your name, what you're studying/doing, and the roles you're targeting.",
    "Add 1-2 lines on what you enjoy building (projects, agents, ML systems, etc.).",
    "Wrap up your intro with 1 strength and what you're looking for next.",
]

EXP_PROMPTS = [
    "Tell me about one past experience (project/internship). Start with the goal and your role.",
    "What was the hardest part, and how did you solve it? Share an outcome/metric if possible.",
    "Which parts of that experience are most relevant to the role you're targeting, and why?",
]


def reset_stage(data: InterviewData, stage: str) -> None:
    data.stage = stage
    data.stage_started_at = time.time()
    if stage == "intro":
        data.intro_q_idx = 0
        data.intro_answers = 0
        data.intro_text = []
    elif stage == "experience":
        data.exp_q_idx = 0
        data.exp_answers = 0
        data.exp_text = []
        data.experience_title = ""


async def _safe_say(session: AgentSession, data: InterviewData, msg: str, min_gap_s: float = 0.22) -> None:
    now = time.time()
    if now - data.last_agent_msg_at < min_gap_s:
        return
    data.last_agent_msg_at = now
    await _say(session, msg)


def _is_greeting(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {"hi", "hello", "hey", "hiya", "yo", "good morning", "good afternoon", "good evening"}


def extract_name_best_effort(text: str) -> str:
    s = (text or "").strip()
    for pat in [
        r"\bthis is\s+([A-Za-z][A-Za-z\-']{1,30})\b",
        r"\bmy name is\s+([A-Za-z][A-Za-z\-']{1,30})\b",
        r"\bi[' ]?m\s+([A-Za-z][A-Za-z\-']{1,30})\b",
    ]:
        m = re.search(pat, s, re.I)
        if m:
            return m.group(1).strip()
    toks = re.split(r"[\s,|;/]+", s)
    if toks:
        first = toks[0].strip()
        if first and first[0].isupper() and first.isalpha() and 2 <= len(first) <= 30:
            if first.lower() not in {"hello", "hi", "hey"}:
                return first
    return ""


ROLE_KEYWORDS = [
    "intern", "engineer", "developer", "scientist", "researcher",
    "manager", "analyst", "designer", "devops", "sre", "backend",
    "frontend", "fullstack", "full-stack", "security", "quant",
    "rl", "reinforcement", "ml", "machine learning", "applied ml",
    "deep learning", "nlp", "cv", "computer vision", "data",
    "ai", "llm", "agent",
]


def _clean_role(role: str, name: str) -> str:
    r = re.sub(r"\s+", " ", (role or "").strip())
    if not r:
        return ""
    if name:
        r = re.sub(rf"^\s*{re.escape(name)}\s+", "", r, flags=re.I)
    r = r.strip(" ,.-")
    return r[:80]


# Words that appear in study field names — don't treat as role keywords
STUDY_ONLY_WORDS = {
    "engineering", "science", "technology", "mathematics", "physics",
    "chemistry", "biology", "economics", "electronics", "communication",
    "information", "architecture", "and", "of", "in", "the",
}

# Role indicator words — these clearly signal a role, not a study field
ROLE_INDICATORS = [
    "intern", "engineer", "developer", "scientist", "researcher",
    "manager", "analyst", "designer", "devops", "sre", "backend",
    "frontend", "fullstack", "quant", "rl", "reinforcement learning",
    "ml engineer", "ai engineer", "data scientist", "data engineer",
]

def extract_studying_and_role(text: str, name: str) -> tuple:
    """
    Split intro text into (studying, role).
    Handles multi-word study fields:
      'Diya Applied ML RL intern'               -> studying='Applied ML', role='RL intern'
      'Diya Electronics and Communication Engg'  -> studying='Electronics and Communication Engg'
      'Diya Software Engineering ML engineer'    -> studying='Software Engineering', role='ML engineer'
    """
    s = (text or "").strip()
    if name:
        s = re.sub(rf"^\s*{re.escape(name)}\s*[,]?\s*", "", s, flags=re.I).strip()

    studying = ""
    role = ""

    # 1. Explicit trigger words take priority
    for pat in [
        r"\btarget(?:ing)?\s+(.+)$",
        r"\broles?\s*[:\-]\s*(.+)$",
        r"\blooking for\s+(.+?)(?:\s+roles?)?$",
        r"\baiming for\s+(.+)$",
    ]:
        m = re.search(pat, s, re.I)
        if m:
            role     = _clean_role(m.group(1), name)
            studying = s[:m.start()].strip(" ,")
            return studying, role

    # 2. Find first ROLE_INDICATOR — split there
    # Role indicators are unambiguous (intern, developer, researcher etc.)
    tokens = re.split(r"\s+", s)
    role_start = None
    for i, tok in enumerate(tokens):
        t = re.sub(r"[^\w\-]+", "", tok.lower())
        # Only split if token is a clear role indicator, not a study-field word
        is_role = (t in {"intern", "developer", "researcher", "analyst",
                         "designer", "devops", "sre", "backend", "frontend",
                         "fullstack", "quant"} or
                   t in {"rl", "reinforcement"} or
                   (t in {"engineer", "scientist", "manager"} and i > 0 and
                    re.sub(r"[^\w]+", "", tokens[i-1].lower()) not in STUDY_ONLY_WORDS))
        if is_role:
            role_start = i
            break

    if role_start is not None:
        studying = " ".join(tokens[:role_start]).strip(" ,")
        role     = _clean_role(" ".join(tokens[role_start:]), name)
    else:
        # No clear role — whole thing is studying
        studying = s

    return studying, role


def extract_role_from_intro_best_effort(text: str, name: str) -> str:
    _, role = extract_studying_and_role(text, name)
    return role


def extract_studying_from_intro(text: str, name: str) -> str:
    studying, _ = extract_studying_and_role(text, name)
    return studying


def extract_experience_title_best_effort(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    return s[:80]


def extract_metrics_hint(texts: list[str]) -> str:
    blob = " ".join(texts).lower()
    keys = []
    for k in ["f1", "accuracy", "auc", "precision", "recall", "latency", "throughput", "cost", "rmse", "mae"]:
        if k in blob:
            keys.append(k)
    if not keys:
        return "no metric mentioned"
    return ", ".join(sorted(set(keys)))


def next_ack(data: InterviewData) -> str:
    """Fallback ack only used if LLM ack fails."""
    name = data.name.strip()
    prefix = f"Thanks, {name}. " if name else "Thanks. "
    variants = [
        "Got it.",
        "Makes sense.",
        "Clear-thanks.",
        "Nice, that's helpful context.",
        "Good-keep it concrete like that.",
        "Great-thanks for the detail.",
    ]
    msg = prefix + variants[data.ack_i % len(variants)]
    data.ack_i += 1
    if msg == data.last_ack:
        msg = prefix + variants[data.ack_i % len(variants)]
        data.ack_i += 1
    data.last_ack = msg
    return msg


async def ai_personalised_ack(session: AgentSession, data: InterviewData,
                               stage: str, answer: str) -> str:
    """LLM-powered personalised acknowledgment + role-relevant coaching tip."""
    aux_llm: inference.LLM = getattr(session, "_aux_llm", None)
    if aux_llm is None:
        return next_ack(data)

    name  = data.name or "the candidate"
    role  = data.target_role or "not yet specified"
    study = getattr(data, "studying", "") or (data.intro_text[0] if data.intro_text else "")

    system = (
        f"You are a warm, sharp interview coach.\n"
        f"Candidate name: {name}.\n"
        f"They appear to be studying/working in: {study or 'unknown'}.\n"
        f"Target role: {role}.\n\n"
        "Write exactly 2 sentences:\n"
        "Sentence 1: Acknowledge their answer warmly — use their name, reference "
        "a specific word or detail they actually said.\n"
        "Sentence 2: One concrete, role-relevant coaching tip or observation "
        "tailored to their target role. No generic advice.\n"
        "Total under 40 words. No questions."
    )
    user = f"Stage: {stage}\nAnswer: {answer}"
    result = await with_timeout(try_ai_text(aux_llm, system, user), 4.0)
    return result if result else next_ack(data)


async def with_timeout(coro, timeout_s: float):
    try:
        return await asyncio.wait_for(coro, timeout=timeout_s)
    except Exception:
        return ""


async def try_ai_text(aux_llm, system: str, user: str) -> str:
    """Call LLM using livekit.plugins.openai."""
    try:
        from livekit.plugins import openai as lk_openai
        from livekit.agents import llm as lk_llm_mod
        llm = lk_openai.LLM(model="gpt-4o-mini")
        ctx = lk_llm_mod.ChatContext()
        ctx.add_message(role="system", content=system)
        ctx.add_message(role="user", content=user)
        stream = llm.chat(chat_ctx=ctx)
        resp   = await stream.collect()
        # resp may be ChatCompletion or LLMStream — handle both
        if hasattr(resp, "text"):
            txt = (resp.text or "").strip()
        elif hasattr(resp, "choices"):
            txt = (resp.choices[0].message.content or "").strip()
        else:
            # collect() on newer SDK returns the accumulated message
            txt = str(resp).strip()
        print(f"[LLM OK] {txt[:80]!r}", flush=True)
        return txt
    except Exception as e:
        print(f"[LLM ERR] {type(e).__name__}: {e}", flush=True)
        return ""


async def ai_micro_coach(session: AgentSession, data: InterviewData, context: str) -> str:
    aux_llm: inference.LLM = getattr(session, "_aux_llm", None)
    if aux_llm is None:
        return ""
    system = (
        "You are an interview coach. "
        "Write ONE sentence (max 18 words) that is specific and role-aware. "
        "No questions. No fluff."
    )
    latest = ""
    if data.exp_text:
        latest = data.exp_text[-1]
    elif data.intro_text:
        latest = data.intro_text[-1]
    user = (
        f"Name: {data.name or 'unknown'}\n"
        f"Target role: {data.target_role or 'unknown'}\n"
        f"Experience: {data.experience_title or 'unknown'}\n"
        f"Context: {context}\n"
        f"Latest answer: {latest}\n"
    )
    return await with_timeout(try_ai_text(aux_llm, system, user), 4.0)


async def ai_wrap(session: AgentSession, data: InterviewData) -> str:
    aux_llm: inference.LLM = getattr(session, "_aux_llm", None)
    role = data.target_role.strip() or "not specified"
    exp = data.experience_title.strip() or "not specified"
    metrics = extract_metrics_hint(data.exp_text)

    if aux_llm is None:
        who = f"{data.name} - " if data.name else ""
        return f"{who}Target role: {role}. Experience: {exp}. Metrics: {metrics}. Improve: baseline->improved + tradeoff + system constraint."

    system = (
        "You are an interview coach. Keep under 90 words.\n"
        "Include:\n"
        "1) Target role\n"
        "2) Experience summary (1 line)\n"
        "3) 2 strengths grounded in their answers\n"
        "4) 2 improvements tailored to the role\n"
        "No fluff."
    )
    studying = getattr(data, "studying", "") or (data.intro_text[0] if data.intro_text else "unknown")
    user = (
        f"Name: {data.name or 'unknown'}\n"
        f"Studying/background: {studying}\n"
        f"Target role: {role}\n"
        f"Experience title: {exp}\n"
        f"All intro answers: {data.intro_text}\n"
        f"All experience answers: {data.exp_text}\n"
        f"Metrics detected: {metrics}\n"
    )
    out = await with_timeout(try_ai_text(aux_llm, system, user), 5.0)
    if out:
        return out
    who = f"{data.name} - " if data.name else ""
    return f"{who}Target role: {role}. Experience: {exp}. Metrics: {metrics}. Improve: baseline->improved + tradeoff + system constraint."


class IntroAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="SELF-INTRODUCTION stage interviewer. Be brief and professional.")


class ExperienceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="PAST-EXPERIENCE stage interviewer. Be brief and professional.")


async def _end_session_after_delay(session: AgentSession, data: InterviewData, delay_s: float = 1.2) -> None:
    await asyncio.sleep(delay_s)
    data.terminated = True
    try:
        await session.aclose()
    except Exception:
        pass


async def _transition_to_experience(session: AgentSession, data: InterviewData, reason: str) -> None:
    if data.stage != "intro" or data.terminated:
        return
    role_suffix = f" ({data.target_role})" if data.target_role else ""
    await _safe_say(session, data, f"{reason}{role_suffix}")
    reset_stage(data, "experience")
    session.update_agent(ExperienceAgent())
    await _say(session, EXP_PROMPTS[0])
    data.exp_q_idx = 1



def generate_report(data: InterviewData) -> str:
    """Generate a standalone HTML interview report from collected interview data."""
    import json, os, time as _time

    name        = data.name or "Candidate"
    role        = data.target_role or "Not specified"
    studying    = getattr(data, "studying", "") or "Unknown"
    experience  = data.experience_title or "Not specified"
    metrics_raw = extract_metrics_hint(data.exp_text)

    # Derive simple scores from answer quality/length
    def score_from_texts(texts, weight=1.0):
        if not texts: return 50
        avg_len = sum(len(t.split()) for t in texts) / len(texts)
        s = min(95, max(40, int(40 + avg_len * 1.5 * weight)))
        return s

    intro_score = score_from_texts(data.intro_text)
    exp_score   = score_from_texts(data.exp_text)
    metrics_score = 85 if metrics_raw != "no metric mentioned" else 52
    rl_score    = 88 if any(k in " ".join(data.exp_text + data.intro_text).lower()
                            for k in ["rl","reinforcement","reward","policy","agent"]) else 60
    lang_score  = 80 if any(k in " ".join(data.exp_text).lower()
                            for k in ["langchain","langgraph","langsmith","llm","gpt","openai"]) else 55
    comm_score  = score_from_texts(data.intro_text + data.exp_text, 0.8)
    overall     = int((intro_score + exp_score + metrics_score + rl_score + comm_score) / 5)

    rings = [
        {"label": "Intro",       "score": intro_score,    "color": "#7c6af7"},
        {"label": "Experience",  "score": exp_score,      "color": "#6af7c8"},
        {"label": "Metrics",     "score": metrics_score,  "color": "#f7a26a"},
        {"label": "Role Fit",    "score": rl_score,       "color": "#f76a8a"},
        {"label": "Communication","score": comm_score,    "color": "#a26af7"},
    ]

    dims = [
        {"label": "Self-Introduction", "score": intro_score,  "color": "#7c6af7"},
        {"label": "Past Experience",   "score": exp_score,    "color": "#6af7c8"},
        {"label": "Metrics Usage",     "score": metrics_score,"color": "#f7a26a"},
        {"label": "RL Knowledge",      "score": rl_score,     "color": "#f76a8a"},
        {"label": "LangChain/Agents",  "score": lang_score,   "color": "#a26af7"},
    ]

    radar_axes   = ["RL Theory","Agentic AI","LangChain","Problem Solving","Communication","Self-Intro"]
    radar_scores = [rl_score, lang_score, lang_score, exp_score, comm_score, intro_score]

    # studying is already extracted cleanly (e.g. "Applied ML")
    # use it as a tag only if it's short and doesn't contain the name
    def clean_study_tag(s, nm):
        if not s: return ""
        words = s.strip().split()
        # remove name if it crept in
        if nm and words and words[0].lower() == nm.lower():
            words = words[1:]
        tag = " ".join(words).strip().title()
        # only use if 1-4 words and no weird characters
        if 1 <= len(words) <= 4 and tag.replace(" ","").isalpha():
            return tag
        return ""

    study_tag = clean_study_tag(studying, name)

    strengths = []
    if rl_score   >= 70: strengths.append("RL Exposure")
    if lang_score >= 70: strengths.append("LangChain / LangGraph")
    if exp_score  >= 70: strengths.append("Hands-on Experience")
    if study_tag:        strengths.append(study_tag)
    if not strengths:    strengths = ["Applied ML Background"]
    if "agentic" in " ".join(data.intro_text + data.exp_text).lower():
        strengths.append("Agentic AI")
    if "langchain" in " ".join(data.exp_text).lower():
        if "LangChain / LangGraph" not in strengths:
            strengths.append("LangChain")

    improvements = []
    if metrics_score < 70: improvements.append("Add Baseline Metrics")
    improvements += ["STAR Structure", "Quantify Outcomes", "Tradeoff Articulation"]

    # Verdict text
    verdict = (
        f"{name} has hands-on experience as {experience} and is studying {studying}. "
        f"Targeting {role} — showing {'strong' if rl_score >= 75 else 'developing'} RL awareness "
        f"and {'good' if lang_score >= 70 else 'emerging'} agentic tooling knowledge. "
        f"{'Metrics were mentioned which is great.' if metrics_score >= 70 else 'Adding concrete metrics would strengthen answers significantly.'}"
    )

    feedback = []
    if rl_score >= 75:
        feedback.append({"icon":"🤖","type":"strength","title":"RL Foundation",
            "text":f"Real RL experience at {experience} is a strong differentiator. Highlight reward design and environment setup explicitly."})
    if metrics_score < 70:
        feedback.append({"icon":"📊","type":"improve","title":"Quantify Impact",
            "text":"Mention a baseline → improved metric (e.g. 'F1 from 0.71 → 0.84'). Every technical claim needs a number."})
    if lang_score >= 70:
        feedback.append({"icon":"🔗","type":"strength","title":"Agentic Tooling",
            "text":"LangChain/LangGraph signals current tooling awareness — tie this to your RL workflow explicitly in interviews."})
    feedback.append({"icon":"⚡","type":"improve","title":"STAR Structure",
        "text":"Practice a 60-second STAR story for your best project. Situation → Task → Action → Result framing makes every answer crisper."})

    # Build the full HTML
    timestamp = __import__('datetime').datetime.now().strftime("%A, %B %d, %Y")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Jobnova Report – {name}</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');
:root{{--bg:#0a0a0f;--surface:#12121a;--card:#1a1a26;--border:#2a2a3e;--accent:#7c6af7;--accent2:#f7a26a;--accent3:#6af7c8;--accent4:#f76a8a;--text:#e8e8f0;--muted:#6b6b8a;}}
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100vh;overflow-x:hidden;}}
body::before{{content:'';position:fixed;inset:0;background:radial-gradient(ellipse 60% 40% at 20% 20%,rgba(124,106,247,.12) 0%,transparent 60%),radial-gradient(ellipse 50% 30% at 80% 80%,rgba(247,162,106,.08) 0%,transparent 60%);pointer-events:none;z-index:0;}}
.container{{position:relative;z-index:1;max-width:900px;margin:0 auto;padding:40px 24px 80px;}}
.header{{text-align:center;margin-bottom:56px;animation:fadeUp .8s ease both;}}
.logo{{font-family:'Syne',sans-serif;font-weight:800;font-size:13px;letter-spacing:.3em;text-transform:uppercase;color:var(--accent);margin-bottom:24px;display:flex;align-items:center;justify-content:center;gap:8px;}}
.logo::before,.logo::after{{content:'';height:1px;width:40px;background:var(--accent);opacity:.4;}}
.candidate-name{{font-family:'Syne',sans-serif;font-weight:800;font-size:clamp(42px,8vw,72px);line-height:1;background:linear-gradient(135deg,#fff 30%,var(--accent) 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:12px;}}
.role-badge{{display:inline-flex;align-items:center;gap:8px;background:rgba(124,106,247,.15);border:1px solid rgba(124,106,247,.3);border-radius:100px;padding:6px 18px;font-family:'DM Mono',monospace;font-size:13px;color:var(--accent);margin-bottom:8px;}}
.timestamp{{font-size:12px;color:var(--muted);font-family:'DM Mono',monospace;}}
.scores-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:16px;margin-bottom:32px;animation:fadeUp .8s .2s ease both;}}
.score-card{{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:24px 16px;text-align:center;position:relative;overflow:hidden;transition:transform .2s ease,border-color .2s ease;}}
.score-card:hover{{transform:translateY(-4px);border-color:var(--accent);}}
.score-card::before{{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--card-accent,var(--accent));}}
.score-ring{{width:80px;height:80px;margin:0 auto 12px;position:relative;}}
.score-ring svg{{transform:rotate(-90deg);width:80px;height:80px;}}
.track{{fill:none;stroke:var(--border);stroke-width:6;}}
.fill-ring{{fill:none;stroke-width:6;stroke-linecap:round;stroke-dasharray:201;stroke-dashoffset:201;transition:stroke-dashoffset 1.5s cubic-bezier(.4,0,.2,1);}}
.score-value{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-family:'Syne',sans-serif;font-weight:800;font-size:22px;color:var(--text);}}
.score-label{{font-size:12px;font-weight:500;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;}}
.section{{background:var(--card);border:1px solid var(--border);border-radius:24px;padding:28px;margin-bottom:20px;animation:fadeUp .8s ease both;}}
.section-title{{font-family:'Syne',sans-serif;font-weight:700;font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--muted);margin-bottom:20px;display:flex;align-items:center;gap:10px;}}
.section-title::after{{content:'';flex:1;height:1px;background:var(--border);}}
.dim-row{{display:flex;align-items:center;gap:14px;margin-bottom:14px;}}
.dim-label{{width:140px;font-size:13px;color:var(--text);flex-shrink:0;}}
.dim-track{{flex:1;height:8px;background:rgba(255,255,255,.06);border-radius:100px;overflow:hidden;}}
.dim-fill{{height:100%;border-radius:100px;width:0%;transition:width 1.2s cubic-bezier(.4,0,.2,1);}}
.dim-score{{width:36px;text-align:right;font-family:'DM Mono',monospace;font-size:13px;font-weight:500;}}
.radar-wrap{{display:flex;justify-content:center;padding:10px 0;}}
.tags{{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px;}}
.tag{{padding:5px 14px;border-radius:100px;font-size:12px;font-family:'DM Mono',monospace;border:1px solid;}}
.tag.strength{{background:rgba(106,247,200,.08);border-color:rgba(106,247,200,.25);color:var(--accent3);}}
.tag.improve{{background:rgba(247,106,138,.08);border-color:rgba(247,106,138,.25);color:var(--accent4);}}
.feedback-item{{display:flex;gap:14px;padding:14px 0;border-bottom:1px solid var(--border);}}
.feedback-item:last-child{{border-bottom:none;}}
.feedback-icon{{width:32px;height:32px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;}}
.feedback-text{{font-size:14px;line-height:1.6;color:var(--text);padding-top:6px;}}
.feedback-text strong{{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-bottom:4px;font-weight:500;}}
.verdict{{background:linear-gradient(135deg,rgba(124,106,247,.15),rgba(247,162,106,.08));border:1px solid rgba(124,106,247,.25);border-radius:24px;padding:32px;text-align:center;margin-bottom:20px;animation:fadeUp .8s .1s ease both;}}
.verdict-score{{font-family:'Syne',sans-serif;font-weight:800;font-size:80px;line-height:1;background:linear-gradient(135deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:8px;}}
.verdict-label{{font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.15em;margin-bottom:16px;}}
.verdict-text{{font-size:15px;line-height:1.7;color:var(--text);max-width:560px;margin:0 auto;}}
.footer{{text-align:center;color:var(--muted);font-size:12px;font-family:'DM Mono',monospace;margin-top:48px;}}
@keyframes fadeUp{{from{{opacity:0;transform:translateY(24px)}}to{{opacity:1;transform:translateY(0)}}}}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="logo">Jobnova AI · Interview Report</div>
    <div class="candidate-name">{name}</div>
    <div class="role-badge">🎯 {role}</div><br>
    <div class="timestamp">{timestamp}</div>
  </div>
  <div class="verdict">
    <div class="verdict-score">{overall}</div>
    <div class="verdict-label">Overall Interview Score</div>
    <div class="verdict-text">{verdict}</div>
  </div>
  <div class="scores-grid" id="rings"></div>
  <div class="section"><div class="section-title">Performance Breakdown</div><div id="dims"></div></div>
  <div class="section"><div class="section-title">Skill Radar</div><div class="radar-wrap"><canvas id="radar" width="320" height="320"></canvas></div></div>
  <div class="section"><div class="section-title">Strengths</div><div class="tags" id="stags"></div></div>
  <div class="section"><div class="section-title">Areas to Improve</div><div class="tags" id="itags"></div></div>
  <div class="section"><div class="section-title">Coaching Notes</div><div id="fb"></div></div>
  <div class="footer">Generated by Jobnova AI · {timestamp}</div>
</div>
<script>
const RINGS={json.dumps(rings)};
const DIMS={json.dumps(dims)};
const RADAR={{axes:{json.dumps(radar_axes)},scores:{json.dumps(radar_scores)},color:"#7c6af7"}};
const STRENGTHS={json.dumps(strengths)};
const IMPROVEMENTS={json.dumps(improvements)};
const FEEDBACK={json.dumps(feedback)};

const ringsEl=document.getElementById('rings');
RINGS.forEach(r=>{{const c=2*Math.PI*32;const off=c*(1-r.score/100);ringsEl.innerHTML+=`<div class="score-card" style="--card-accent:${{r.color}}"><div class="score-ring"><svg viewBox="0 0 80 80"><circle class="track" cx="40" cy="40" r="32"/><circle class="fill-ring" cx="40" cy="40" r="32" stroke="${{r.color}}" data-offset="${{off}}" style="stroke-dasharray:${{c}};stroke-dashoffset:${{c}}"/></svg><div class="score-value">${{r.score}}</div></div><div class="score-label">${{r.label}}</div></div>`;}});
const dimEl=document.getElementById('dims');
DIMS.forEach(d=>{{dimEl.innerHTML+=`<div class="dim-row"><div class="dim-label">${{d.label}}</div><div class="dim-track"><div class="dim-fill" data-w="${{d.score}}" style="background:${{d.color}}"></div></div><div class="dim-score">${{d.score}}</div></div>`;}});
document.getElementById('stags').innerHTML=STRENGTHS.map(s=>`<span class="tag strength">${{s}}</span>`).join('');
document.getElementById('itags').innerHTML=IMPROVEMENTS.map(s=>`<span class="tag improve">${{s}}</span>`).join('');
const fbEl=document.getElementById('fb');
FEEDBACK.forEach(f=>{{const bg=f.type==='strength'?'rgba(106,247,200,0.08)':'rgba(247,106,138,0.08)';fbEl.innerHTML+=`<div class="feedback-item"><div class="feedback-icon" style="background:${{bg}}">${{f.icon}}</div><div class="feedback-text"><strong>${{f.title}}</strong>${{f.text}}</div></div>`;}});
window.addEventListener('load',()=>{{
  setTimeout(()=>{{
    document.querySelectorAll('.fill-ring').forEach(el=>{{el.style.strokeDashoffset=el.dataset.offset;}});
    document.querySelectorAll('.dim-fill').forEach(el=>{{el.style.width=el.dataset.w+'%';}});
  }},400);
  drawRadar();
}});
function drawRadar(){{
  const canvas=document.getElementById('radar');
  const ctx=canvas.getContext('2d');
  const cx=160,cy=160,r=120,n=RADAR.axes.length;
  const scores=RADAR.scores.map(s=>s/100);
  let p=0;
  function draw(){{
    p=Math.min(p+0.04,1);
    ctx.clearRect(0,0,320,320);
    for(let ring=1;ring<=5;ring++){{const rr=r*ring/5;ctx.beginPath();for(let i=0;i<n;i++){{const a=(i/n)*Math.PI*2-Math.PI/2;const x=cx+rr*Math.cos(a);const y=cy+rr*Math.sin(a);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}}ctx.closePath();ctx.strokeStyle='rgba(255,255,255,0.06)';ctx.lineWidth=1;ctx.stroke();}}
    for(let i=0;i<n;i++){{const a=(i/n)*Math.PI*2-Math.PI/2;ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx+r*Math.cos(a),cy+r*Math.sin(a));ctx.strokeStyle='rgba(255,255,255,0.08)';ctx.lineWidth=1;ctx.stroke();}}
    ctx.beginPath();for(let i=0;i<n;i++){{const a=(i/n)*Math.PI*2-Math.PI/2;const rr=r*scores[i]*p;i===0?ctx.moveTo(cx+rr*Math.cos(a),cy+rr*Math.sin(a)):ctx.lineTo(cx+rr*Math.cos(a),cy+rr*Math.sin(a));}}ctx.closePath();ctx.fillStyle=RADAR.color+'28';ctx.fill();ctx.strokeStyle=RADAR.color;ctx.lineWidth=2;ctx.stroke();
    for(let i=0;i<n;i++){{const a=(i/n)*Math.PI*2-Math.PI/2;const rr=r*scores[i]*p;ctx.beginPath();ctx.arc(cx+rr*Math.cos(a),cy+rr*Math.sin(a),4,0,Math.PI*2);ctx.fillStyle=RADAR.color;ctx.fill();}}
    ctx.font='12px DM Sans,sans-serif';ctx.fillStyle='#6b6b8a';ctx.textAlign='center';for(let i=0;i<n;i++){{const a=(i/n)*Math.PI*2-Math.PI/2;ctx.fillText(RADAR.axes[i],cx+(r+22)*Math.cos(a),cy+(r+22)*Math.sin(a)+4);}}
    if(p<1)requestAnimationFrame(draw);
  }}
  setTimeout(draw,600);
}}
</script>
</body>
</html>"""
    return html


def save_report(data: InterviewData) -> str:
    """Save HTML report to disk, return filepath."""
    import os, time as _time
    html    = generate_report(data)
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    fname   = f"report_{(data.name or 'candidate').lower().replace(' ','_')}_{int(_time.time())}.html"
    fpath   = os.path.join(reports_dir, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(html)
    return fpath


async def _transition_to_done(session: AgentSession, data: InterviewData, why: str | None = None) -> None:
    if data.terminated or data.stage == "done":
        return
    data.stage = "done"
    if why:
        await _say(session, why)
    if data.name:
        await _say(session, f"Thanks, {data.name}! That completes the self-introduction + past-experience demo.")
    else:
        await _say(session, "Thanks! That completes the self-introduction + past-experience demo.")
    await _say(session, "Quick wrap-up:")
    await _say(session, await ai_wrap(session, data))
    # Generate and save the HTML report
    report_path = save_report(data)
    print(f"[REPORT] Saved to: {report_path}", flush=True)
    # Sentinel — client watches for this to auto-terminate
    await _say(session, "INTERVIEW_COMPLETE")
    asyncio.get_event_loop().create_task(_end_session_after_delay(session, data))


async def stage_watchdog(session: AgentSession, data: InterviewData) -> None:
    while True:
        await asyncio.sleep(1.0)
        if data.terminated or data.stage == "done":
            return
        if data.busy:
            continue
        elapsed = time.time() - data.stage_started_at
        if data.stage == "intro":
            if elapsed >= 90 and data.intro_answers >= 2:
                data.busy = True
                try:
                    await _transition_to_experience(session, data, "Thanks-time check. Let's move on to past experience.")
                finally:
                    data.busy = False
        elif data.stage == "experience":
            if elapsed >= 150 and data.exp_answers >= 1:
                data.busy = True
                try:
                    await _transition_to_done(session, data, "Time check-wrapping up this demo.")
                finally:
                    data.busy = False


def text_input_handler(session: AgentSession, event: room_io.TextInputEvent) -> None:
    data: InterviewData = session.userdata
    stripped = (event.text or "").strip()
    lower = stripped.lower()
    transition_words = ["done", "next", "moving on", "finished", "that's me", "ready"]

    async def _handle():
        if data.busy or data.terminated:
            return
        data.busy = True
        try:
            if data.stage == "done" or data.terminated:
                return

            if data.stage == "intro" and data.intro_q_idx == 0 and _is_greeting(stripped):
                await asyncio.sleep(0.5)  # wait for room to be fully ready
                await _say(session, "Hi! I'm your AI interviewer for this mock interview demo.")
                await _say(session, "We'll start with a short self-introduction, then move to past experience.")
                await _say(session, "You can answer briefly-1-3 sentences is enough.")
                await _say(session, INTRO_PROMPTS[0])
                data.intro_q_idx = 1
                return

            if data.stage == "intro" and any(w in lower for w in transition_words):
                await _transition_to_experience(session, data, "Great-now we'll move to past experience.")
                return

            # INTRO
            if data.stage == "intro":
                if not stripped:
                    if data.intro_q_idx == 0:
                        await _say(session, INTRO_PROMPTS[0])
                        data.intro_q_idx = 1
                    else:
                        await _say(session, INTRO_PROMPTS[max(data.intro_q_idx - 1, 0)])
                    return

                data.intro_answers += 1
                data.intro_text.append(stripped)

                if not data.name:
                    nm = extract_name_best_effort(stripped)
                    if nm:
                        data.name = nm

                if not data.target_role or not getattr(data, "studying", ""):
                    studying, role = extract_studying_and_role(stripped, data.name)
                    if role and not data.target_role:
                        data.target_role = role
                    if studying and not getattr(data, "studying", ""):
                        data.studying = studying

                ack = await ai_personalised_ack(session, data, "intro", stripped)
                await _say(session, ack)

                if data.intro_q_idx >= len(INTRO_PROMPTS):
                    coach = await ai_micro_coach(session, data, "End of self-introduction. Give one improvement tip.")
                    if coach:
                        await _say(session, coach)
                    namep = f"{data.name}, " if data.name else ""
                    await _transition_to_experience(session, data, f"Great-let's move to past experience. {namep}Pick one project/internship you're proud of")
                    return

                await _say(session, INTRO_PROMPTS[data.intro_q_idx])
                data.intro_q_idx += 1
                return

            # EXPERIENCE
            if data.stage == "experience":
                if not stripped:
                    if data.exp_q_idx == 0:
                        await _say(session, EXP_PROMPTS[0])
                        data.exp_q_idx = 1
                    else:
                        await _say(session, EXP_PROMPTS[max(data.exp_q_idx - 1, 0)])
                    return

                data.exp_answers += 1
                data.exp_text.append(stripped)

                if data.exp_q_idx == 1 and not data.experience_title:
                    data.experience_title = extract_experience_title_best_effort(stripped)

                ack = await ai_personalised_ack(session, data, "experience", stripped)
                await _say(session, ack)

                if data.exp_q_idx in (2, 3):
                    coach = await ai_micro_coach(session, data, f"After experience answer to Q{data.exp_q_idx}. Give one role-aware tip.")
                    if coach:
                        await _say(session, coach)

                if data.exp_q_idx >= len(EXP_PROMPTS):
                    await _transition_to_done(session, data)
                    return

                next_q = EXP_PROMPTS[data.exp_q_idx]
                if data.exp_q_idx == 2 and data.target_role:
                    next_q = f"{next_q} (Think about {data.target_role} requirements.)"
                await _say(session, next_q)
                data.exp_q_idx += 1
                return

        finally:
            await asyncio.sleep(0.05)
            data.busy = False

    asyncio.get_event_loop().create_task(_handle())


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    userdata = InterviewData(stage_started_at=time.time())
    reset_stage(userdata, "intro")


    session = AgentSession[InterviewData](
        llm=inference.LLM("openai/gpt-4.1-mini"),
        userdata=userdata,
    )
    session._aux_llm = inference.LLM("openai/gpt-4.1-mini")

    global _room_ref
    _room_ref = ctx.room

    await session.start(
        agent=IntroAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            text_input=room_io.TextInputOptions(text_input_cb=text_input_handler),
            text_output=True,
            audio_input=False,
            audio_output=False,
            close_on_disconnect=False,
        ),
    )

    # Wait for human participant to join before sending opening messages
    async def _send_opening():
        # Wait until a remote participant is in the room
        for _ in range(100):
            if ctx.room.remote_participants:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.3)  # small buffer
        await _say(session, "Hi! I'm your AI interviewer for this mock interview demo.")
        await _say(session, "We'll start with a short self-introduction, then move to past experience.")
        await _say(session, "You can answer briefly-1-3 sentences is enough.")
        await _say(session, INTRO_PROMPTS[0])
        userdata.intro_q_idx = 1

    asyncio.create_task(_send_opening())
    asyncio.create_task(stage_watchdog(session, userdata))


if __name__ == "__main__":
    cli.run_app(server)