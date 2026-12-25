"""Generate synthetic GST invoices (PNG) with exact ground truth (JSON).

Everything here is invented: vendor names, GSTINs, addresses and amounts.
Run:  python -m khataqa.generate_invoices --n 40 --seed 7
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .common import GROUND_TRUTH, INVOICES, write_json

BUYER = {"name": "Annapurna Kirana Store", "city": "Bengaluru", "state": "29"}

VENDORS = [
    {"name": "Sharma Traders", "city": "Bengaluru", "state": "29", "pan": "AFKPS4821Q"},
    {"name": "Lakshmi Wholesale Mart", "city": "Mysuru", "state": "29", "pan": "BLWPL7710C"},
    {"name": "Deccan Agro Supplies", "city": "Hyderabad", "state": "36", "pan": "AADCD5523M"},
    {"name": "Ganesh Packaging Co", "city": "Chennai", "state": "33", "pan": "AAGFG9034L"},
    {"name": "Nirmal Home Care", "city": "Bengaluru", "state": "29", "pan": "CNHPN3365K"},
    {"name": "TechKart Systems", "city": "Pune", "state": "27", "pan": "AATCT8812H"},
    {"name": "Kaveri Oils and Foods", "city": "Mandya", "state": "29", "pan": "AAKFK1209D"},
    {"name": "Vijay Furniture Works", "city": "Hubballi", "state": "29", "pan": "BVJPV6643R"},
]

# description, HSN, GST rate %, unit price range (Rs), which vendors sell it
CATALOG = [
    ("Sona Masoori Rice 25kg", "1006", 5, (1150, 1450), [0, 1, 2]),
    ("Sugar 50kg", "1701", 5, (1900, 2250), [0, 1]),
    ("Toor Dal 10kg", "0713", 5, (1250, 1600), [0, 1, 2]),
    ("Sunflower Oil 15L Tin", "1512", 5, (1850, 2300), [6, 1]),
    ("Groundnut Oil 5L", "1508", 5, (880, 1050), [6]),
    ("Assam Tea 1kg", "0902", 5, (380, 520), [0, 1]),
    ("Glucose Biscuits Carton", "1905", 18, (540, 720), [0, 1, 6]),
    ("Detergent Powder 1kg x 20", "3402", 18, (1500, 1900), [4, 1]),
    ("Toothpaste 150g x 24", "3306", 18, (1700, 2100), [4]),
    ("Floor Cleaner 5L", "3808", 18, (420, 610), [4]),
    ("Corrugated Boxes x 100", "4819", 12, (1350, 1700), [3]),
    ("Carry Bags 2kg Roll", "3923", 18, (300, 420), [3]),
    ("Printer Paper A4 Ream", "4802", 12, (240, 310), [3, 5]),
    ("Laptop 14 inch i5", "8471", 18, (42000, 52000), [5]),
    ("Thermal Receipt Printer", "8443", 18, (6200, 7800), [5]),
    ("Barcode Scanner", "8471", 18, (2100, 2900), [5]),
    ("LED Bulb 9W x 10", "8539", 12, (650, 820), [5, 4]),
    ("Steel Almirah", "9403", 18, (8800, 11500), [7]),
    ("Plastic Chair", "9401", 18, (520, 690), [7]),
    ("Billing Counter Table", "9403", 18, (6400, 8200), [7]),
]

FONT_CANDIDATES = [
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def load_font(size: int, bold: bool = False):
    names = FONT_CANDIDATES
    if bold:
        names = [n.replace("DejaVuSans", "DejaVuSans-Bold").replace("arial", "arialbd") for n in names] + names
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def inr(x: float) -> str:
    """Indian digit grouping: 1234567.5 -> 12,34,567.50"""
    neg = x < 0
    whole, frac = f"{abs(x):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + "." + frac


def make_gstin(state: str, pan: str, rng: random.Random) -> str:
    return f"{state}{pan}{rng.randint(1, 3)}Z{rng.choice('0123456789ABCDEFGHJK')}"


def build_invoice(idx: int, rng: random.Random, gstins: dict, v_i: int) -> dict:
    vendor = VENDORS[v_i]
    start = date(2026, 10, 1)
    inv_date = start + timedelta(days=rng.randrange(0, 91))  # Oct 1 to Dec 30
    sellable = [c for c in CATALOG if v_i in c[4]] or CATALOG
    n_items = rng.randint(1, min(5, len(sellable)))
    lines = []
    for desc, hsn, rate_pct, (lo, hi), _ in rng.sample(sellable, n_items):
        qty = rng.randint(1, 3) if lo > 5000 else rng.randint(1, 12)
        rate = round(rng.uniform(lo, hi), 0)
        amount = round(qty * rate, 2)
        lines.append({"description": desc, "hsn": hsn, "qty": qty, "rate": rate,
                      "amount": amount, "gst_rate": rate_pct})
    taxable = round(sum(l["amount"] for l in lines), 2)
    intra = vendor["state"] == BUYER["state"]
    tax = round(sum(l["amount"] * l["gst_rate"] / 100 for l in lines), 2)
    cgst = round(tax / 2, 2) if intra else 0.0
    sgst = round(tax - cgst, 2) if intra else 0.0
    igst = 0.0 if intra else tax
    total = round(taxable + cgst + sgst + igst, 2)
    prefix = "".join(w[0] for w in vendor["name"].split()[:2]).upper()
    return {
        "doc_id": f"inv_{idx:03d}",
        "invoice_no": f"{prefix}/{inv_date.year % 100}-{inv_date.year % 100 + 1}/{rng.randint(100, 999)}",
        "invoice_date": inv_date.isoformat(),
        "vendor_name": vendor["name"],
        "vendor_city": vendor["city"],
        "vendor_gstin": gstins[vendor["name"]],
        "buyer_name": BUYER["name"],
        "taxable_value": taxable,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "total": total,
        "items": lines,
        "degradation": "clean",
        "occluded_fields": [],
    }


# Vendors print different labels and layouts; a reader must cope with all three.
TEMPLATES = [
    {"no": "Invoice No:", "date": "Date:", "bill": "Bill To:", "taxable": "Taxable Value", "cgst": "CGST",
     "sgst": "SGST", "igst": "IGST", "total": "Grand Total (Rs)", "date_fmt": "%d/%m/%Y", "sno": True},
    {"no": "Bill No.", "date": "Dated", "bill": "Buyer:", "taxable": "Total Before Tax", "cgst": "Central Tax",
     "sgst": "State Tax", "igst": "Integrated Tax", "total": "Total Amount Payable", "date_fmt": "%d-%m-%Y",
     "sno": False},
    {"no": "Invoice #", "date": "Invoice Date", "bill": "Customer:", "taxable": "Sub Total", "cgst": "CGST @",
     "sgst": "SGST @", "igst": "IGST @", "total": "Net Amount", "date_fmt": "%d %b %Y", "sno": True},
]


def render(inv: dict, rng: random.Random, style: int) -> Image.Image:
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_big = load_font(40, True), load_font(30, True)
    f, f_small = load_font(24), load_font(20)
    x0, y = 80, 70

    d.text((x0, y), inv["vendor_name"].upper(), font=f_title, fill="black"); y += 56
    d.text((x0, y), f"{inv['vendor_city']}, India", font=f, fill="black"); y += 34
    d.text((x0, y), f"GSTIN: {inv['vendor_gstin']}", font=f, fill="black"); y += 60
    d.text((W // 2 - 110, y), "TAX INVOICE", font=f_big, fill="black"); y += 60

    tp = TEMPLATES[inv["template"]]
    date_str = date.fromisoformat(inv["invoice_date"]).strftime(tp["date_fmt"])
    d.text((x0, y), f"{tp['no']} {inv['invoice_no']}", font=f, fill="black")
    d.text((W - 460, y), f"{tp['date']} {date_str}", font=f, fill="black"); y += 40
    d.text((x0, y), f"{tp['bill']} {inv['buyer_name']}, {BUYER['city']}", font=f, fill="black"); y += 40
    d.text((x0, y), "Place of supply: Karnataka (29)", font=f_small, fill="black"); y += 50

    if tp["sno"]:
        cols = [x0, x0 + 70, x0 + 560, x0 + 690, x0 + 790, x0 + 950]
        heads = ["S.No", "Description", "HSN", "Qty", "Rate", "Amount (Rs)"]
    else:
        cols = [None, x0, x0 + 500, x0 + 650, x0 + 790, x0 + 950]
        heads = ["", "Item", "HSN/SAC", "Qty", "Rate", "Amount"]
    d.rectangle([x0 - 10, y - 8, W - 80, y + 36], outline="black", width=2)
    for c, h in zip(cols, heads):
        if c is not None:
            d.text((c, y), h, font=f_small, fill="black")
    y += 48
    for i, it in enumerate(inv["items"], 1):
        row = [str(i), it["description"], it["hsn"], str(it["qty"]), inr(it["rate"]), inr(it["amount"])]
        for c, val in zip(cols, row):
            if c is not None:
                d.text((c, y), val, font=f_small, fill="black")
        y += 38
    d.line([x0 - 10, y, W - 80, y], fill="black", width=2); y += 30

    tot_x, val_x = W - 560, W - 270
    def line(label, value, font=f):
        nonlocal y
        d.text((tot_x, y), label, font=font, fill="black")
        d.text((val_x, y), value, font=font, fill="black")
        y += 40
    line(tp["taxable"], inr(inv["taxable_value"]))
    if inv["igst"]:
        line(tp["igst"], inr(inv["igst"]))
    else:
        line(tp["cgst"], inr(inv["cgst"]))
        line(tp["sgst"], inr(inv["sgst"]))
    total_box = (val_x - 10, y - 4, W - 50, y + 40)
    if inv["template"] == 1:  # label and amount on two lines
        d.text((tot_x, y), tp["total"], font=f_big, fill="black"); y += 44
        total_box = (val_x - 100, y - 4, W - 50, y + 40)
        d.text((val_x - 90, y), "Rs " + inr(inv["total"]), font=f_big, fill="black"); y += 44
    else:
        line(tp["total"], inr(inv["total"]), f_big)
    y += 40
    d.text((x0, y), "Goods once sold will not be taken back. Subject to local jurisdiction.", font=f_small, fill="black")
    d.text((W - 420, H - 160), f"For {inv['vendor_name']}", font=f_small, fill="black")
    d.text((W - 420, H - 110), "Authorised Signatory", font=f_small, fill="black")

    if inv["degradation"] == "smudged_total":
        # A coffee-stain-like blot over the grand total: the right answer is to abstain.
        x1, y1, x2, y2 = total_box
        for _ in range(60):
            cx, cy = rng.uniform(x1, x2), rng.uniform(y1, y2)
            r = rng.uniform(8, 22)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(90, 70, 55))
    return img


def degrade(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    if kind == "rotated":
        img = img.rotate(rng.uniform(-3.5, 3.5), expand=True, fillcolor="white")
    elif kind == "blurred":
        img = img.filter(ImageFilter.GaussianBlur(1.4))
    elif kind == "low_res":
        w, h = img.size
        img = img.resize((w // 2, h // 2)).resize((w, h))
    elif kind == "phone_photo":
        img = phone_photo(img, rng)
    return img


def phone_photo(img: Image.Image, rng: random.Random) -> Image.Image:
    """Tilted, unevenly lit, slightly noisy JPEG, like a photo taken on a counter."""
    import io
    w, h = img.size
    j = lambda m: rng.uniform(0, m)
    quad = (j(60), j(50), j(50), h - j(60), w - j(50), h - j(50), w - j(60), j(60))
    img = img.transform((w, h), Image.Transform.QUAD, quad, resample=Image.Resampling.BICUBIC, fillcolor=(235, 232, 225))
    shade = Image.linear_gradient("L").resize((w, h)).rotate(rng.choice([0, 90, 180, 270]))
    shade = shade.point(lambda p: 150 + p * 105 // 255)
    img = Image.composite(img, Image.new("RGB", (w, h), (40, 40, 40)), shade)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=45)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gstins = {v["name"]: make_gstin(v["state"], v["pan"], rng) for v in VENDORS}
    INVOICES.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH.mkdir(parents=True, exist_ok=True)
    plan = ["clean", "rotated", "blurred", "low_res", "phone_photo"]
    smudged = set(rng.sample(range(args.n), 3))
    vendor_order = [i % len(VENDORS) for i in range(args.n)]  # every vendor appears equally often
    rng.shuffle(vendor_order)
    for i in range(args.n):
        inv = build_invoice(i, rng, gstins, vendor_order[i])
        inv["template"] = [v["name"] for v in VENDORS].index(inv["vendor_name"]) % len(TEMPLATES)
        inv["degradation"] = "smudged_total" if i in smudged else plan[i % len(plan)]
        if i in smudged:
            inv["occluded_fields"] = ["total"]
        img = render(inv, rng, style=i)
        img = degrade(img, inv["degradation"], rng)
        img.save(INVOICES / f"{inv['doc_id']}.png", optimize=True)
        write_json(GROUND_TRUTH / f"{inv['doc_id']}.json", inv)
    print(f"Wrote {args.n} invoices to {INVOICES} and ground truth to {GROUND_TRUTH}")


if __name__ == "__main__":
    main()
