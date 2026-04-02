# PitchReady — AI Mock Interview Agent

AI mock interview agent built with LiveKit's multi-agent framework. Coordinates autonomous agents across two interview stages, gives real-time GPT-4 coaching per answer, and auto-generates a scored visual report at the end.

---

## What it does

- **Two-stage interview** — self-introduction and past experience, with automatic stage transitions
- **Real-time coaching** — personalized GPT-4 feedback after every answer, tailored to your target role
- **Live web UI** — text-based interview over WebRTC, no audio lag, instant responses
- **Auto-generated report** — scored HTML report with radar chart, coaching notes, and strengths/improvements opens in the browser at the end

---

## Tech Stack

- **LiveKit Agents** — multi-agent orchestration and WebRTC
- **OpenAI GPT-4** — interview logic, acknowledgments, coaching
- **Python** — agent backend, token server, report generation
- **Vanilla JS / HTML / CSS** — frontend
- **JWT** — session token auth

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add credentials to `.env.local`**
```
LIVEKIT_URL=ws://127.0.0.1:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=devsecret_devsecret_devsecret_123456
OPENAI_API_KEY=your_openai_key_here
DEEPGRAM_API_KEY=your_deepgram_key_here
```

**3. Run — 3 terminals**

```bash
# Terminal 1 — LiveKit server
livekit-server --config livekit.yaml

# Terminal 2 — AI agent
source venv/bin/activate && python part1_interview/livekit_part1.py dev

# Terminal 3 — Frontend server
source venv/bin/activate && python part1_interview/server.py
```

**4. Open in browser**
```
http://localhost:8080/frontend.html
```

---

## How it works

1. Browser connects to LiveKit room via WebSocket — token generated server-side
2. Agent spins up, waits for participant to join, then starts the interview
3. User types answers — agent responds with acknowledgment + coaching tip in real time
4. After all questions, agent generates a scored HTML report and saves it locally
5. Click **View Full Report** — opens the report instantly in a new tab via `/report` endpoint

---

## Challenges

- **WebRTC on macOS** — Docker blocks UDP ports needed for WebRTC; switched to native LiveKit via Homebrew
- **STT latency** — Whisper is batch-based (2-3s lag); switched to Deepgram streaming, then went text-only for a clean demo
- **Multi-agent coordination** — async race conditions on stage handoff fixed with a busy flag and stage watchdog task
- **Report delivery** — report auto-generates from raw interview text and is served live via `/report` so it opens directly in the browser
