"""Read every invoice image with Patram 1.5 and cache the results.

Needs a GPU with about 20 GB free (or two 16 GB cards with device_map=auto,
e.g. Kaggle's 2 x T4). The model repo is gated: accept its terms on Hugging
Face first and set HF_TOKEN.

Two backends:
  hf    load the model with Transformers in this process (default)
  vllm  call a running `vllm serve bharatgenai/Patram1.5-7B` server

Outputs per page, in data/patram_outputs/:
  <doc_id>.json  raw replies, parsed fields, latency
  <doc_id>.md    full Markdown transcription (used for text search)

Run:  python -m khataqa.read_patram --backend hf
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import time
from pathlib import Path

from PIL import Image

from .common import INVOICES, PATRAM_OUT, extract_json_block, normalise_record, write_json

MODEL_ID = os.environ.get("PATRAM_MODEL_ID", "bharatgenai/Patram1.5-7B")

EXTRACT_PROMPT = """You are reading an Indian GST tax invoice.
Return ONLY a JSON object with exactly these keys:
invoice_no, invoice_date (YYYY-MM-DD), vendor_name, vendor_gstin, buyer_name,
taxable_value, cgst, sgst, igst, total,
items (a list of objects with description, hsn, qty, rate, amount).
Write amounts as plain numbers without commas or currency symbols.
Use 0 for a tax that is not charged on the invoice.
If a value is not printed, is covered, or you cannot read it with confidence,
write null for it. Do not guess."""

TRANSCRIBE_PROMPT = "Transcribe this document page to Markdown. Keep tables as Markdown tables."


VISION_HINTS = ("vision", "visual", "vit", "projector", "pool", "adapter", "connector", "mm_", "image")
FALLBACK_SKIP = ["vision_tower", "projector", "pooling", "connector", "adapter"]


def vision_module_names(token):
    """Find the image-side modules by building an empty copy of the model (no weights loaded)."""
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForImageTextToText

        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
        with init_empty_weights():
            skeleton = AutoModelForImageTextToText.from_config(config, trust_remote_code=True)
        names = [n for n, _ in skeleton.named_modules()
                 if n and any(h in n.split(".")[-1].lower() for h in VISION_HINTS)]
        top = [n for n in names if not any(n != o and n.startswith(o + ".") for o in names)]
        del skeleton
        return top or FALLBACK_SKIP
    except Exception as e:  # noqa: BLE001
        print("Could not inspect the model, using default names:", e)
        return FALLBACK_SKIP


class HFBackend:
    """quant: none (full precision, needs ~20 GB GPU), 8bit (~9 GB), 4bit (~6 GB, fits a free Colab T4)."""

    def __init__(self, max_new_tokens: int = 1024, quant: str = "none"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        token = os.environ.get("HF_TOKEN")
        self.torch = torch
        # T4 and older GPUs have no fast bfloat16, so fall back to float16 there
        bf16_ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # Ampere or newer
        self.dtype = torch.bfloat16 if bf16_ok else torch.float16
        kwargs = dict(trust_remote_code=True, token=token, dtype=self.dtype, device_map="auto")
        if quant in {"4bit", "8bit"}:
            from transformers import BitsAndBytesConfig

            # Quantize only the language model. The vision tower, projector and pooling layers stay in
            # float16: the model code casts image patches to the vision weights' dtype, which becomes
            # uint8 under bitsandbytes and breaks LayerNorm.
            skip = vision_module_names(token) + ["lm_head"]
            print("Keeping in float16:", skip)
            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=self.dtype, bnb_4bit_use_double_quant=True,
                                   llm_int8_skip_modules=skip)
                if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
            )
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs).eval()
        self.max_new_tokens = max_new_tokens
        print(f"Loaded {MODEL_ID} quant={quant} dtype={self.dtype}")

    def ask(self, image: Image.Image, prompt: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        moved = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                v = v.to(self.model.device)
                if self.torch.is_floating_point(v):
                    v = v.to(self.dtype)  # image tensors must match the model's dtype
            moved[k] = v
        inputs = moved
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[-1]
        return self.processor.decode(out[0][prompt_len:], skip_special_tokens=True).strip()


class VLLMBackend:
    def __init__(self, url: str, max_new_tokens: int = 1024):
        import requests

        self.requests = requests
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.max_new_tokens = max_new_tokens

    def ask(self, image: Image.Image, prompt: str) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        body = {
            "model": MODEL_ID + (f" ({args.quant})" if args.backend == "hf" and args.quant != "none" else ""),
            "temperature": 0,
            "max_tokens": self.max_new_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]}],
        }
        r = self.requests.post(self.url, json=body, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--images", default=str(INVOICES), help="folder of page images")
    ap.add_argument("--out", default=str(PATRAM_OUT))
    ap.add_argument("--limit", type=int, default=0, help="read only the first N pages (smoke test)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--quant", choices=["none", "8bit", "4bit"], default="none",
                    help="4bit fits a 16 GB T4 (Colab free); note it in the write-up if used")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    backend = (HFBackend(args.max_new_tokens, args.quant) if args.backend == "hf"
               else VLLMBackend(args.url, args.max_new_tokens))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.limit:
        pages = pages[: args.limit]

    for page in pages:
        doc_id = page.stem
        if args.skip_existing and (out_dir / f"{doc_id}.json").exists():
            continue
        image = Image.open(page).convert("RGB")
        t0 = time.perf_counter()
        raw_fields = backend.ask(image, EXTRACT_PROMPT)
        t1 = time.perf_counter()
        markdown = backend.ask(image, TRANSCRIBE_PROMPT)
        t2 = time.perf_counter()
        parsed = extract_json_block(raw_fields)
        record = normalise_record(parsed) if parsed else None
        write_json(out_dir / f"{doc_id}.json", {
            "doc_id": doc_id,
            "model": MODEL_ID + (f" ({args.quant})" if args.backend == "hf" and args.quant != "none" else ""),
            "raw_extract": raw_fields,
            "parsed_ok": parsed is not None,
            "record": record,
            "latency_s": {"extract": round(t1 - t0, 2), "transcribe": round(t2 - t1, 2)},
        })
        (out_dir / f"{doc_id}.md").write_text(markdown, encoding="utf-8")
        print(f"{doc_id}: parsed={parsed is not None} extract={t1 - t0:.1f}s transcribe={t2 - t1:.1f}s")


if __name__ == "__main__":
    main()
