"""Demo page: ask a question, see the answer and the invoices it came from.

  uvicorn khataqa.app:app --reload      (run from the src folder)
  then open http://127.0.0.1:8000
Set KHATAQA_SOURCE=ocr to demo the baseline instead of Patram.
"""
from __future__ import annotations

import html
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .agent import KhataAgent
from .common import INVOICES

SOURCE = os.environ.get("KHATAQA_SOURCE", "patram")
app = FastAPI(title="KhataQA")
_agents: dict[str, KhataAgent] = {}


def agent(source: str) -> KhataAgent:
    if source not in _agents:
        _agents[source] = KhataAgent(source)
    return _agents[source]


class Ask(BaseModel):
    question: str
    source: str = SOURCE


@app.post("/ask")
def ask(body: Ask):
    if body.source not in {"patram", "ocr"}:
        raise HTTPException(400, "source must be patram or ocr")
    out = agent(body.source).ask(body.question)
    return {"answer": out["final"], "result": out["result"]}


@app.get("/invoice/{doc_id}.png")
def invoice(doc_id: str):
    path = (INVOICES / f"{doc_id}.png").resolve()
    if path.parent != INVOICES.resolve() or not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>KhataQA</title>
<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 16px;color:#222}
input{width:70%;padding:10px;font-size:16px}button,select{padding:10px;font-size:16px}
#ans{margin:20px 0;padding:14px;background:#f4f6f8;border-radius:8px;white-space:pre-wrap}
.thumbs img{width:200px;margin:6px;border:1px solid #ccc}.ex{color:#555;cursor:pointer;text-decoration:underline}</style></head>
<body><h1>KhataQA</h1><p>Ask questions across 40 synthetic GST invoices, read by BharatGen's Patram 1.5.
Answers cite their invoices, and the system refuses when a value can't be trusted (invoice VF/26-27/691 has a stained total).
<a href="https://github.com/pratyushp15/KhataQA" target="_blank">Code and evaluation</a></p>
<p><select id="src"><option value="patram">Patram 1.5</option><option value="ocr">OCR baseline</option></select>
<input id="q" placeholder="How much GST did we pay to Sharma Traders in November 2026?"><button onclick="go()">Ask</button></p>
<p>Try: __EXAMPLES__</p><div id="ans"></div><div class="thumbs" id="th"></div>
<script>
async function go(){const q=document.getElementById('q').value;const s=document.getElementById('src').value;
document.getElementById('ans').textContent='Thinking...';
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,source:s})});
const j=await r.json();document.getElementById('ans').textContent=j.answer;
document.getElementById('th').innerHTML=(j.result.cited_docs||[]).slice(0,6).map(d=>`<a href="/invoice/${d}.png" target="_blank"><img src="/invoice/${d}.png" title="${d}"></a>`).join('');}
document.querySelectorAll('.ex').forEach(e=>e.onclick=()=>{document.getElementById('q').value=e.textContent;go();});
</script></body></html>"""

EXAMPLES = ["How much GST did we pay to Sharma Traders in December 2026?",
            "Which invoices include Steel Almirah?",
            "What was the total taxable amount spent on HSN code 8471?",
            "What is the grand total of invoice VF/26-27/691?",
            "Which vendors charged IGST?"]


@app.get("/", response_class=HTMLResponse)
def home():
    ex = " · ".join(f'<span class="ex">{html.escape(e)}</span>' for e in EXAMPLES)
    return PAGE.replace("__EXAMPLES__", ex)
