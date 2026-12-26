"""KhataQA demo for a free Hugging Face Space (Gradio SDK, CPU).

At startup it downloads the public KhataQA repo, which holds the code, the
invoices and Patram 1.5's saved readings, so no GPU or token is needed.
"""
import os
import subprocess
import sys

REPO = "https://github.com/pratyushp15/KhataQA.git"
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "khataqa_repo")

if not os.path.exists(os.path.join(CODE, "src")):
    subprocess.run(["git", "clone", "--depth", "1", REPO, CODE], check=True)
os.environ["KHATAQA_ROOT"] = CODE
sys.path.insert(0, os.path.join(CODE, "src"))

import gradio as gr  # noqa: E402

try:  # On ZeroGPU hardware, Hugging Face requires at least one @spaces.GPU function to exist.
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        """Never called: the demo answers from saved Patram outputs on the CPU."""
        return None
except ImportError:  # CPU basic hardware: nothing needed
    pass

from khataqa.agent import KhataAgent  # noqa: E402
from khataqa.common import INVOICES  # noqa: E402

SOURCES = {"Patram 1.5": "patram", "OCR baseline (Tesseract)": "ocr"}
_agents = {}


def ask(question, source_label):
    question = (question or "").strip()
    if not question:
        return "Type a question first.", []
    source = SOURCES[source_label]
    if source not in _agents:
        _agents[source] = KhataAgent(source)
    out = _agents[source].ask(question)
    docs = (out.get("result") or {}).get("cited_docs") or []
    images = [(str(INVOICES / f"{d}.png"), d) for d in docs[:6] if (INVOICES / f"{d}.png").exists()]
    return out["final"], images


EXAMPLES = [
    ["How much GST did we pay to Sharma Traders in December 2026?", "Patram 1.5"],
    ["Which invoices include Steel Almirah?", "Patram 1.5"],
    ["What was the total taxable amount spent on HSN code 8471?", "Patram 1.5"],
    ["What is the grand total of invoice VF/26-27/691?", "Patram 1.5"],
    ["How much GST did we pay to Sharma Traders in December 2026?", "OCR baseline (Tesseract)"],
]

with gr.Blocks(title="KhataQA") as demo:
    gr.Markdown(
        "# KhataQA\n"
        "Ask questions across 40 synthetic GST invoices, read by BharatGen's **Patram 1.5**. "
        "Answers cite their invoices, and the system refuses when a value can't be trusted "
        "(invoice VF/26-27/691 has a stained total). "
        "[Code and evaluation](https://github.com/pratyushp15/KhataQA)"
    )
    with gr.Row():
        question = gr.Textbox(label="Question", scale=4,
                              placeholder="How much GST did we pay to Sharma Traders in December 2026?")
        source = gr.Radio(list(SOURCES), value="Patram 1.5", label="Reader", scale=1)
    button = gr.Button("Ask", variant="primary")
    answer = gr.Textbox(label="Answer", lines=2)
    gallery = gr.Gallery(label="Invoices used", columns=3, height="auto")
    gr.Examples(EXAMPLES, inputs=[question, source])
    button.click(ask, [question, source], [answer, gallery])
    question.submit(ask, [question, source], [answer, gallery])

demo.launch()
