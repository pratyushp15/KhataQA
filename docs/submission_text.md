# Text for the HackerEarth submission form

**Title:** KhataQA: ask questions across a shop's invoices, with Patram 1.5

**Track:** Track 2, Read, then retrieve

**Short description:**
Small shops keep stacks of scanned and photographed GST invoices from many suppliers but can't search them. KhataQA uses Patram 1.5 to read every page into structured fields and a transcript, checks the amounts with GST arithmetic and cross-checks dates and GSTINs against the transcript, then uses a LangGraph agent to answer questions across all invoices with citations. When a value can't be trusted, it refuses instead of guessing. On 52 labelled questions over 40 synthetic invoices in 3 layouts and 5 page conditions, Patram 1.5 (4-bit, free Colab T4) answered 96.2% correctly on the first run, against 48.1% for a Tesseract baseline, and read every amount correctly. A transcript cross-check, added after error analysis, fixed both remaining errors (100%). Everything reproduces from cached outputs with one command.

**Repository:** https://github.com/pratyushp15/KhataQA

**Write-up:** docs/writeup.pdf in the repository (2 pages)

**Demo link:** https://huggingface.co/spaces/Pratyush15HF/KhataQA

**Video:** (your video link)
