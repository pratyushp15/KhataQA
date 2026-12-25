# Demo video script (under 3 minutes)

Record your screen with the demo page open (`uvicorn khataqa.app:app` from `src`, then http://127.0.0.1:8000) and a terminal beside it.

**0:00 to 0:20, the problem.** Show a few invoice images from `data/invoices`, including a phone photo and the stained one.
"A small shop gets GST invoices from many suppliers, all in different layouts, often as phone photos. Answering a simple question like how much GST did I pay this supplier last month means digging through paper. And a wrong number here can end up in a tax return."

**0:20 to 0:50, how it works.** Show the diagram in the README.
"KhataQA reads every page with Patram 1.5, twice: once into structured fields, once as a transcript. Arithmetic checks and a cross-check against the transcript decide which values can be trusted. A LangGraph agent then answers questions across all invoices and cites the invoices it used."

**0:50 to 1:50, live demo.** Ask on the demo page, Patram selected:
1. "How much GST did we pay to Sharma Traders in December 2026?" Point at the answer and the cited invoices.
2. "Which invoices include Barcode Scanner?"
3. "What is the grand total of invoice VF/26-27/691?" (the stained one). "It refuses, because the total is covered. That's the behaviour we want."
4. Switch to "OCR baseline" and ask question 1 again. Show it can't answer.

**1:50 to 2:30, results.** In the terminal run `python eval/run_eval.py`.
"On 52 labelled questions over 40 invoices, Patram answers 96% correctly on the first run against 48% for Tesseract, and reads every amount correctly. Its two mistakes were a day-month swap and a misread GSTIN. A cross-check against Patram's own transcript fixes both, though we still need to confirm that on fresh invoices."

**2:30 to 2:55, close.**
"Everything is reproducible from cached Patram outputs with one command. Patram ran in 4-bit on a free Colab GPU, at about 44 seconds a page, fine for a monthly batch. Next: Hindi bills and more document types. Thanks."
