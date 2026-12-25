# KhataQA: question answering across a shop's invoices with Patram 1.5
Track 2: Read, then retrieve

## 1. Problem
Small shops in India collect GST invoices from many suppliers, each with its own layout, often as phone photos. Questions like "how much GST did I pay this supplier last month?" or "which bills had a barcode scanner?" mean digging through paper. A wrong number here is worse than no number, because it ends up in a tax return.

## 2. Approach
- Patram 1.5 reads each page twice: a fixed JSON schema with `null` for anything unreadable, and a Markdown transcript.
- Arithmetic checks (taxable + taxes = total, line items = taxable, CGST = SGST) mark suspect fields. If the line items confirm the taxable value, only the total is blamed.
- Fields go into SQLite, transcripts into a BM25 index.
- A LangGraph agent routes each question to one of 8 tools. Tools abstain when a value they need is unreadable or suspect, and every answer cites its invoices.
- Patram does all reading. An open LLM (Llama 3.3) only routes free-form questions and phrases answers.

## 3. Evaluation
- 40 synthetic invoices, 8 vendors, 3 layouts, 5 page conditions (clean, rotated, blurred, low resolution, phone photo), 3 with a stained total.
- 52 labelled questions across 10 types, 4 of which should be refused.
- Baseline: Tesseract 5 + generic regular expressions feeding the same index and tools.
- Metrics: accuracy, wrong answers (silent errors), abstention on answerable questions, correct refusals, citation match, per-field reading accuracy, seconds per page.
- One command reproduces everything from cached outputs: `python eval/run_eval.py`.

## 4. Results
(table from run_eval.py; one sentence on the gap, one on silent errors)

## 5. Failures
(two or three real examples from results.json: what was misread and whether the checks caught it)

## 6. Next steps
Hindi and mixed-language bills, more document types, multi-step questions that combine tools.
