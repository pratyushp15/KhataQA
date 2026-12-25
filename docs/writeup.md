---
title: "KhataQA: question answering across a shop's invoices with Patram 1.5"
subtitle: "Patram Innovision Hackathon by BharatGen · Track 2: Read, then retrieve · Pratyush Patel · github.com/pratyushp15/KhataQA"
geometry: margin=2cm
fontsize: 10pt
---

## 1. Problem

Small shops in India collect GST invoices from many suppliers, each with its own layout, and often only as phone photos. Questions like "how much GST did I pay this supplier in December?" or "which bills had a barcode scanner?" mean digging through paper. A wrong number is worse than no number, because it can end up in a tax return. KhataQA answers such questions across all of a shop's invoices, cites the invoices it used, and refuses when a value can't be trusted.

## 2. Approach

- **Read:** Patram 1.5 reads each page twice: once into a fixed JSON schema (vendor, GSTIN, date, line items, HSN, taxable value, CGST, SGST, IGST, total), told to return `null` for anything unreadable, and once as a Markdown transcript.
- **Check:** arithmetic checks (taxable + taxes = total, line items = taxable, CGST = SGST) mark suspect amounts. If the line items confirm the taxable value, only the total is blamed. Dates and GSTINs, which arithmetic can't verify, are cross-checked against Patram's transcript (dates day-first; GSTINs must be 15 characters in the official format).
- **Index:** fields go into SQLite, transcripts into a BM25 text index.
- **Answer:** a LangGraph agent routes each question to one of eight tools (invoice lookup, vendor totals by month, counts, GSTIN, item search, HSN spend, largest invoice, IGST vendors). Tools abstain when a value they need is unreadable or suspect, and every answer lists its invoices. Known question shapes are routed by rules; other questions go to an open LLM (Llama 3.3) that only picks the tool and phrases the answer.

Patram does all document reading. It ran in 4-bit on a free Colab T4 GPU, with the vision layers kept in float16.

## 3. Evaluation

- **Data:** 40 synthetic GST invoices from 8 invented vendors, 3 layouts with different labels, 5 page conditions (clean, rotated, blurred, low resolution, phone photo). Three have the grand total covered by a stain, where the right answer is to refuse. No real GSTINs or personal data.
- **Questions:** 52 labelled questions across 10 types, built from the ground truth; 4 should be refused.
- **Baseline:** Tesseract 5 with generic regular expressions, feeding the same checks, index and tools.
- **Metrics:** accuracy (a correct refusal counts as correct), wrong answers (silent errors), abstention on answerable questions, correct refusals, citation match, per-field reading accuracy, seconds per page. One command reproduces everything from cached outputs: `python eval/run_eval.py`.

## 4. Results

| System | Accuracy | Wrong | Abstained | Correct refusals | Citations | s/page |
|---|---|---|---|---|---|---|
| Patram 1.5 (4-bit), first run | 96.2% | 3.8% | 0% | 100% | 100% | 44.1 |
| Patram 1.5 + transcript cross-check | 100% | 0% | 0% | 100% | 97.9% | 44.1 |
| Tesseract + regex | 48.1% | 9.6% | 45.8% | 100% | 71.4% | 0.6 |

Patram read every amount on all 40 pages correctly, including photos and blurred pages, and refused all three stained totals. The baseline's totals were right only 51% of the time; the checks caught most of them, so it answered only half the questions. The cross-check was added after studying the first run's two errors on this same question set, so the first-run row is the clean result.

## 5. Failures

- **Day and month swapped (2 of 40 invoices):** Patram's transcript copied `05/12/2026` correctly, but its JSON converted it month-first to `2026-05-12`. A December invoice left the December GST total for one vendor, a silent error the arithmetic checks couldn't catch. Fixed by parsing the printed date day-first.
- **GSTIN characters dropped or doubled (7 of 40):** for one vendor the same misread appeared on 4 of 5 invoices, so a majority vote chose the wrong GSTIN. Fixed with a format check: an invalid GSTIN is replaced from the transcript if valid, otherwise treated as unreadable.
- **Speed:** 44 seconds per page in 4-bit on a T4, against 0.6 for Tesseract. Fine for a monthly batch, not for real time.

## 6. Next steps

Confirm the cross-check on unseen invoices; Hindi and mixed-language bills once Patram supports them; more document types (e-way bills, credit notes); multi-step questions that combine tools.
