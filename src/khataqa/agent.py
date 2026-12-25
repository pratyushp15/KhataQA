"""LangGraph agent: route a question to a tool, run it, write the answer.

  route   rules first (exact templates); otherwise an open LLM picks a tool and
          its arguments as JSON
  act     run the tool over the index (abstains when values can't be trusted)
  answer  turn the tool result into one sentence with citations

The LLM is an open model (default Llama 3.3 70B) served through Groq's
OpenAI-compatible API, set GROQ_API_KEY. Any OpenAI-compatible server works:
set LLM_BASE_URL and LLM_MODEL (e.g. a local vLLM or Ollama). Without a key
the agent still answers every templated question.

  python -m khataqa.agent --source patram "How much GST did we pay to Sharma Traders in November 2026?"
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional, TypedDict

from .common import extract_json_block
from .engine import MONTHS, Answer, Tools, route_rules
from .index import Index

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

TOOL_SPEC = """Tools (pick exactly one):
- invoice_field(invoice_no, field)   field in: total, taxable_value, cgst, sgst, igst, invoice_date, vendor_name, vendor_gstin
- vendor_sum(vendor, month, fields)  month 1-12 or null; fields subset of [cgst, sgst, igst, total, taxable_value]
- vendor_count(vendor)
- vendor_gstin(vendor)
- item_lookup(item)
- hsn_spend(hsn)
- largest_in_month(month)
- igst_vendors()
Reply ONLY with JSON: {"tool": "...", "args": {...}}. If no tool fits, reply {"tool": "none", "args": {}}."""


def llm_chat(messages, max_tokens=300) -> Optional[str]:
    key = os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key and "groq.com" in LLM_BASE_URL:
        return None
    import requests

    r = requests.post(f"{LLM_BASE_URL}/chat/completions", timeout=60,
                      headers={"Authorization": f"Bearer {key}"} if key else {},
                      json={"model": LLM_MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


class State(TypedDict, total=False):
    question: str
    plan: dict
    result: dict
    final: str


class KhataAgent:
    def __init__(self, source: str = "patram", folder=None):
        self.index = Index(source, folder)
        self.tools = Tools(self.index)
        self.graph = self._build_graph()

    # ---- nodes ----
    def route(self, state: State) -> State:
        ans = route_rules(self.tools, state["question"])
        if ans is not None:
            return {"plan": {"tool": "rules"}, "result": ans.to_dict()}
        reply = llm_chat([{"role": "system", "content": "You route questions about a shop's GST invoices.\n" + TOOL_SPEC},
                          {"role": "user", "content": state["question"]}])
        plan = extract_json_block(reply or "") or {"tool": "none", "args": {}}
        return {"plan": plan}

    def act(self, state: State) -> State:
        if "result" in state:
            return {}
        plan = state.get("plan") or {}
        name, args = plan.get("tool"), plan.get("args") or {}
        if isinstance(args.get("month"), str):
            args["month"] = MONTHS.get(args["month"].lower())
        fn = getattr(self.tools, name, None) if name and name != "none" else None
        if fn is None:
            return {"result": Answer(abstain=True, reason="I can only answer questions about these invoices' "
                                     "totals, taxes, vendors, items, HSN codes and dates.").to_dict()}
        try:
            return {"result": fn(**args).to_dict()}
        except TypeError as e:
            return {"result": Answer(abstain=True, reason=f"Could not run {name}: {e}").to_dict()}

    def answer(self, state: State) -> State:
        r = state["result"]
        docs = r.get("cited_docs") or []
        cites = ", ".join(docs[:5]) + (f" and {len(docs) - 5} more" if len(docs) > 5 else "")
        if r.get("abstain"):
            text = f"I can't answer that reliably. {r.get('reason', '')}".strip()
        else:
            value = r["answer"]
            if isinstance(value, float):
                value = f"Rs {value:,.2f}"
            elif isinstance(value, list):
                value = ", ".join(map(str, value)) or "none"
            text = str(value)
            phrased = llm_chat([
                {"role": "system", "content": "Answer in one short sentence using ONLY the given value. Do not change numbers."},
                {"role": "user", "content": f"Question: {state['question']}\nValue: {text}"}], max_tokens=80)
            if phrased and all(tok in phrased for tok in text.replace(",", " ").split()[:3]):
                text = phrased.strip()
        if cites:
            text += f" (source: {cites})"
        return {"final": text}

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph
        except ImportError:
            return None
        g = StateGraph(State)
        g.add_node("route", self.route)
        g.add_node("act", self.act)
        g.add_node("answer", self.answer)
        g.set_entry_point("route")
        g.add_edge("route", "act")
        g.add_edge("act", "answer")
        g.add_edge("answer", END)
        return g.compile()

    def ask(self, question: str) -> dict:
        state: State = {"question": question}
        if self.graph is not None:
            return self.graph.invoke(state)
        for node in (self.route, self.act, self.answer):  # same flow without LangGraph installed
            state.update(node(state))
        return state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--source", default="patram", choices=["patram", "ocr", "truth"])
    args = ap.parse_args()
    out = KhataAgent(args.source).ask(args.question)
    print(out["final"])
    print(json.dumps(out.get("result"), indent=2, default=str))


if __name__ == "__main__":
    main()
