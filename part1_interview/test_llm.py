import os, asyncio, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import os
from dotenv import load_dotenv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env.local"), override=True)

print(f"OPENAI_API_KEY present: {bool(os.getenv('OPENAI_API_KEY'))}")

async def test():
    try:
        from livekit.plugins import openai as lk_openai
        from livekit.agents import llm as lk_llm_mod
        
        llm = lk_openai.LLM(model="gpt-4o-mini")
        ctx = lk_llm_mod.ChatContext()
        ctx.add_message(role="system", content="You are a helpful assistant.")
        ctx.add_message(role="user", content="Say hello in 5 words.")
        
        stream = llm.chat(chat_ctx=ctx)
        resp = await stream.collect()
        
        print(f"resp type: {type(resp)}")
        print(f"resp attrs: {[a for a in dir(resp) if not a.startswith('_')]}")
        
        if hasattr(resp, "text"):
            print(f"resp.text = {resp.text!r}")
        if hasattr(resp, "choices"):
            print(f"resp.choices[0] = {resp.choices[0].message.content!r}")
            
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")

asyncio.run(test())