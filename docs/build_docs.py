"""Render docs/*.md to PDF (headless Chrome) and assemble the Moodle submission PDF.

Usage: python docs/build_docs.py [--user DOCKERHUB_USER]
Requires: markdown, google-chrome (or chromium) and, for the slides, libreoffice.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "pdf"
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d2329; }
h1 { font-size: 19pt; color: #14563f; border-bottom: 2px solid #1b7f5a; padding-bottom: 4px; }
h2 { font-size: 14pt; color: #14563f; margin-top: 20px; }
h3 { font-size: 11.5pt; color: #24323d; }
table { border-collapse: collapse; margin: 8px 0; width: 100%; font-size: 9.2pt; }
th, td { border: 1px solid #c9d1d9; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #e8f3ee; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f4f6f8; }
pre { padding: 8px; white-space: pre-wrap; border-radius: 4px; }
blockquote { border-left: 4px solid #1b7f5a; margin: 8px 0; padding: 4px 12px; background: #f3faf6; }
img { max-width: 100%; }
.pagebreak { page-break-before: always; }
"""
ORDER = [
    ("03_final_report.md", "Final_Report.pdf"),
    ("04_feasibility_memo.md", "Feasibility_Memo.pdf"),
    ("01_proposal.md", "Proposal_Week4.pdf"),
    ("02_mdp_specification.md", "MDP_Specification_Week7.pdf"),
    ("06_mentor_feedback_and_verification.md", "Mentor_Checkpoints_and_Verification.pdf"),
    ("05_mentor_agreement_email.md", "Mentor_Agreement_Email.pdf"),
    ("00_moodle_cover.md", None),
]


def chrome():
    for c in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(c):
            return shutil.which(c)
    sys.exit("Chrome/Chromium not found")


def to_html(md_text, base):
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    return (f"<html><head><meta charset='utf-8'><base href='{base.as_uri()}/'>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def html_to_pdf(html, pdf):
    tmp = pdf.with_suffix(".html")
    tmp.write_text(html, encoding="utf-8")
    subprocess.run([chrome(), "--headless=new", "--no-sandbox", "--disable-gpu",
                    "--no-pdf-header-footer", f"--print-to-pdf={pdf}", tmp.as_uri()],
                   check=True, capture_output=True)
    tmp.unlink()


def numbers():
    """Values for {{placeholders}} in the Markdown docs, taken from results/eval_results.json."""
    import json
    r = json.loads((DOCS.parent / "results" / "eval_results.json").read_text())
    ov = r["overall"]
    rl = [k for k in ov if k.startswith("RL PPO")]
    st, pa = ov["Sticker schedule (30%/50%)"], ov["Sell-through pacing rule"]
    dep_key = "RL PPO seed %d" % r["manifest"]["agents"][r["manifest"]["deployed"]]["seed"]
    dep = ov[dep_key]
    rl_waste = sum(ov[k]["waste_rate"] for k in rl) / len(rl)
    gain_sticker = dep["profit"] - st["profit"]
    units_saved = (st["total_expired"] - dep["total_expired"]) / dep["episodes"] * 40 * 365
    pct = lambda x: f"{100 * x:.1f}%"
    return {
        "sticker_waste": pct(st["waste_rate"]), "sticker_profit": f"{st['profit']:.0f}",
        "pacing_waste": pct(pa["waste_rate"]), "pacing_profit": f"{pa['profit']:.0f}",
        "rl_profit": f"{r['rl_seed_mean_profit']:.0f}", "rl_std": f"{r['rl_seed_std_profit']:.0f}",
        "rl_waste": pct(rl_waste), "gain": f"{r['deployed_vs_best_baseline']['profit_gain']:.0f}",
        "win": pct(r["deployed_vs_best_baseline"]["win_rate"]),
        "gain_sticker": f"{gain_sticker:.0f}",
        "annual_sticker": f"{gain_sticker * 40 * 365 / 1e6:.2f}",
        "units_saved": f"{units_saved:,.0f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="reem21")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    vals = numbers()

    def fill(text):
        text = text.replace("reem21", args.user)
        return re.sub(r"\{\{(\w+)\}\}", lambda m: vals[m.group(1)], text)

    # slides
    subprocess.run([sys.executable, str(DOCS / "make_slides.py")], check=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT),
                    str(DOCS / "FreshPrice_Slides.pptx")], check=True, capture_output=True)
    (OUT / "FreshPrice_Slides.pdf").replace(OUT / "Slides.pdf")
    (OUT / "slides").mkdir(exist_ok=True)
    subprocess.run(["pdftoppm", "-png", "-r", "80", str(OUT / "Slides.pdf"),
                    str(OUT / "slides" / "slide")], check=True)

    for md, pdf in ORDER:
        if pdf:
            html_to_pdf(to_html(fill((DOCS / md).read_text()), DOCS), OUT / pdf)

    # Moodle bundle: cover (links + commands) + report + slides + mentor comment + memo
    parts = [fill((DOCS / "00_moodle_cover.md").read_text())]
    parts.append("<div class='pagebreak'></div>\n\n" + fill((DOCS / "03_final_report.md").read_text()))
    parts.append("<div class='pagebreak'></div>\n\n# Slides\n\n" + "\n\n".join(
        f"![slide {i}](pdf/slides/slide-{i:02d}.png)" for i in range(1, 99)
        if (OUT / "slides" / f"slide-{i:02d}.png").exists()))
    parts.append("<div class='pagebreak'></div>\n\n" +
                 fill((DOCS / "06_mentor_feedback_and_verification.md").read_text()))
    parts.append("<div class='pagebreak'></div>\n\n" + fill((DOCS / "04_feasibility_memo.md").read_text()))
    html = to_html("\n\n".join(parts), DOCS)
    html = re.sub(r"<p>(<img[^>]+slide[^>]+>)</p>",
                  r"<p style='page-break-inside:avoid'>\1</p>", html)
    html_to_pdf(html, OUT / "Moodle_Submission_freshprice.pdf")
    print("PDFs written to", OUT)


if __name__ == "__main__":
    main()
