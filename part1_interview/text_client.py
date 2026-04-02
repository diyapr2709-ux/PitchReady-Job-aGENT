import os
import time
import asyncio
import jwt
from dotenv import load_dotenv
from livekit import rtc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env.local"), override=True)

LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
API_KEY     = os.environ["LIVEKIT_API_KEY"]
API_SECRET  = os.environ["LIVEKIT_API_SECRET"]

RUN_ID    = int(time.time())
ROOM_NAME = f"jobnova-{RUN_ID}"
IDENTITY  = f"candidate-{RUN_ID}"

_active_tasks       = set()
_handler_registered = False
_done               = False


def make_token(room: str, identity: str) -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "jti": f"{identity}-{now}",
            "iss": API_KEY,
            "sub": identity,
            "name": identity,
            "nbf": now - 10,
            "exp": now + 3600,
            "video": {
                "roomJoin": True,
                "room": room,
                "canPublish": True,
                "canSubscribe": True,
                "canPublishData": True,
            },
        },
        API_SECRET,
        algorithm="HS256",
    )


def on_text_stream(reader: rtc.TextStreamReader, participant_identity: str):
    async def _read():
        global _done
        try:
            txt = await reader.read_all()
            if reader.info.topic != "lk.transcription":
                return

            if txt.strip() == "INTERVIEW_COMPLETE":
                print("\n" + "=" * 58, flush=True)
                print("  Interview complete — thanks for participating!", flush=True)
                print("=" * 58 + "\n", flush=True)
                _done = True
                await asyncio.sleep(1.0)
                os._exit(0)
                return

            print(f"\n🤖 Agent: {txt}\n> ", end="", flush=True)

        except Exception as e:
            print(f"stream error: {e}", flush=True)

    t = asyncio.create_task(_read())
    _active_tasks.add(t)
    t.add_done_callback(lambda _: _active_tasks.discard(t))


async def main():
    global _handler_registered

    print("=" * 58, flush=True)
    print("  Jobnova AI Mock Interview", flush=True)
    print("=" * 58, flush=True)
    print(f"  Server  : {LIVEKIT_URL}", flush=True)
    print(f"  Room    : {ROOM_NAME}", flush=True)
    print(f"  You     : {IDENTITY}", flush=True)
    print("=" * 58, flush=True)
    print("  Type your answers. Ctrl+C to quit early.\n", flush=True)

    token = make_token(ROOM_NAME, IDENTITY)
    room  = rtc.Room()

    if not _handler_registered:
        room.register_text_stream_handler("lk.transcription", on_text_stream)
        _handler_registered = True

    print("Connecting...", flush=True)
    await room.connect(LIVEKIT_URL, token)
    print("Connected — waiting for the agent...\n", flush=True)

    while not _done:
        try:
            msg = await asyncio.to_thread(input, "")
            msg = msg.strip()
            if not msg or _done:
                continue
            await room.local_participant.send_text(msg, topic="lk.chat")
        except KeyboardInterrupt:
            print("\nExiting client...")
            break
        except EOFError:
            break

    await asyncio.sleep(1.0)
    try:
        await room.disconnect()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(main())