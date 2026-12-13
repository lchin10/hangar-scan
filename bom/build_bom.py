"""Makes bom/hangar-scan-bom.pdf: the parts in bom.csv as a table, then writeup.md with numbers from finished runs.

python bom/build_bom.py RUN_LOG.json   (a run of the sample 787; needs Chrome or Edge to print the page)
"""
import csv
import json
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
BROWSERS = ["chrome", "google-chrome", "msedge", r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
CSS = """
@page { size: letter landscape; margin: 14mm 12mm 15mm; @bottom-right { content: "Page " counter(page); font: 7.5pt Arial; color: #666; }
  @bottom-left { content: "Hangar Scan Challenge, Lukas Chin. Bill of materials and system write-up. Prices are estimates, not quotes."; font: 7.5pt Arial; color: #666; } }
body { font: 8.5pt/1.4 Arial, sans-serif; color: #1a1a1a; margin: 0; } h1 { font-size: 17pt; margin: 0 0 4pt; }
.lead { color: #555; max-width: 240mm; } .tiles { display: flex; border: 1px solid #d8d4c4; margin: 8pt 0; }
.tiles div { flex: 1; padding: 6pt 8pt; border-right: 1px solid #d8d4c4; } .tiles div:last-child { border: 0; } .tiles span { display: block; font-size: 7pt; color: #666; text-transform: uppercase; }
.tiles b { font-size: 13pt; } table { border-collapse: collapse; width: 100%; } th { text-align: left; font-size: 7pt; text-transform: uppercase; color: #555; border-bottom: 1.5px solid #333; padding: 4pt; }
td { vertical-align: top; padding: 4pt; border-bottom: 1px solid #ddd9cc; } .bom tr, .text table { break-inside: avoid; } .r { text-align: right; white-space: nowrap; } small { color: #666; font-size: 7pt; } .notes { font-size: 7.2pt; color: #444; width: 37%; }
.group td { color: #98690c; font-weight: bold; text-transform: uppercase; padding-top: 8pt; break-after: avoid; } .sum td { background: #f2e6c4; font-weight: bold; } a { color: #98690c; text-decoration: none; }
.text { max-width: 235mm; font-size: 9pt; } .text h1 { font-size: 14pt; margin-top: 12pt; } .text h1.new { break-before: page; } .text h2 { font-size: 10pt; margin: 9pt 0 2pt; break-after: avoid; } .text p, .text ol { margin: 0 0 5pt; } .text table { width: auto; margin: 4pt 0 8pt; } .text td, .text th { padding: 2.5pt 12pt 2.5pt 4pt; }
"""


def inline(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text, quote=False))


def markdown(text):
    """The little Markdown that writeup.md uses: headings, paragraphs, numbered lists, tables."""
    out = []
    for block in re.split(r"\n\s*\n|(?<=\n)(?=#)", text.strip()):
        lines = block.strip().splitlines()
        if not lines:
            continue
        if lines[0].startswith("#"):
            level = len(lines[0]) - len(lines[0].lstrip("#"))
            title = lines[0].lstrip("# ")
            out.append(f"<h{level}{' class=new' if level == 1 else ''}>{inline(title)}</h{level}>")
            lines = lines[1:]
        if lines and lines[0].startswith("|"):
            rows = [[inline(c.strip()) for c in line.strip("|").split("|")] for line in lines if not set(line) <= set("|- ")]
            out.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in rows[0]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows[1:]) + "</table>")
        elif lines and re.match(r"\d\. ", lines[0]):
            out.append("<ol>" + "".join(f"<li>{inline(line[3:])}</li>" for line in lines) + "</ol>")
        elif lines:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return "".join(out)


def usd(value):
    return f"${value:,.0f}"


def price_table(rows):
    body, totals = "", [0, 0, 0]
    for group in dict.fromkeys(r["group"] for r in rows):
        sums = [0, 0, 0]
        body += f"<tr class=group><td colspan=8>{group}</td></tr>"
        for r in (r for r in rows if r["group"] == group):
            qty, unit, low, high = (int(r[k]) for k in ("qty", "unit", "low", "high"))
            assert low <= unit <= high, r["item"]
            sums = [s + qty * v for s, v in zip(sums, (unit, low, high))]
            source = f"<a href='{escape(r['url'])}'>{escape(r['source'])}</a>" if r["url"] else escape(r["source"])
            body += (f"<tr><td>{escape(r['item'])}</td><td>{escape(r['make'])}<br><small>{escape(r['model'])}</small></td><td class=r>{qty}</td>"
                     f"<td class=r>{usd(unit)}<br><small>{usd(low)} to {usd(high)}</small></td><td class=r>{usd(qty * unit)}</td>"
                     f"<td>{escape(r['basis'])}</td><td>{source}</td><td class=notes>{inline(r['notes']).replace('||', '<br><br>')}</td></tr>")
        body += f"<tr class=sum><td colspan=4>Subtotal, {group.lower()}</td><td class=r>{usd(sums[0])}</td><td></td><td colspan=2>Range {usd(sums[1])} to {usd(sums[2])}</td></tr>"
        totals = [t + s for t, s in zip(totals, sums)]
    body += f"<tr class=sum><td colspan=4>Total</td><td class=r>{usd(totals[0])}</td><td></td><td colspan=2>Range {usd(totals[1])} to {usd(totals[2])}</td></tr>"
    head = "".join(f"<th{' class=r' if h in ('Qty', 'Unit price', 'Extended') else ''}>{h}</th>" for h in
                   ("Item", "Make and model", "Qty", "Unit price", "Extended", "Basis", "Source", "Notes"))
    return f"<table class=bom><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>", totals


if __name__ == "__main__":
    log = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rows = list(csv.DictReader((HERE / "bom.csv").open(encoding="utf-8")))
    table, (total, low, high) = price_table(rows)
    open_price = [int(r["qty"]) * int(r["unit"]) for r in rows if r["basis"] in ("estimate", "quote required")]
    units, robots = log["units"], log["robots"]
    text = re.sub(r"<!--.*?-->", "", (HERE / "writeup.md").read_text(encoding="utf-8"), flags=re.S).format(
        battery=f"{max(r['battery_used'] for r in robots) * 100:.1f}", cov3=f"{log['score']['coverage']['0.003'] * 100:.1f}",
        ang_before=f"{max(u['survey_angle_deg'] for u in units):.2f}", ang_after=f"{max(u['estimate_angle_deg'] for u in units):.2f}",
        odo=f"{max(r['odometry_worst_mm'] for r in robots) / 1000:.1f}", rob=f"{max(r['estimate_worst_mm'] for r in robots) / 10:.0f}",
        points=f"{log['output_points']:,}", rms=f"{log['score']['rms_mm']:.0f}")
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><title>Hangar Scan Challenge: bill of materials</title><style>{CSS}</style>
<h1>Hangar Scan Challenge: bill of materials</h1>
<p class=lead>Ten low-cost lidars find and scan an unknown object: two on the moving crane, six on the walls and one on each of two Clearpath Husky robots.
Prices are in USD. They are estimates from public sources, not quotes. The Notes column justifies each premium item. The system write-up is at the end. Date: 2026-12-13.</p>
<div class=tiles><div><span>Point estimate</span><b>{usd(total)}</b></div><div><span>Range</span><b>{usd(low)} to {usd(high)}</b></div><div><span>Line items</span><b>{len(rows)}</b></div>
<div><span>No public price</span><b>{len(open_price)} lines, {sum(open_price) / total:.0%} of the value</b></div></div>
{table}<div class=text>{markdown(text)}</div></html>"""
    source = HERE / "bom.html"
    source.write_text(page, encoding="utf-8")
    browser = next((path for path in map(shutil.which, BROWSERS) if path), None)
    if browser is None:
        sys.exit("No Chrome or Edge found. One of them prints the PDF: install it, or add its path to BROWSERS in this file.")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={HERE / 'hangar-scan-bom.pdf'}", source.as_uri()], check=True, capture_output=True)
    source.unlink()
    print(f"wrote {HERE / 'hangar-scan-bom.pdf'}: {len(rows)} lines, {usd(total)} ({usd(low)} to {usd(high)})")
