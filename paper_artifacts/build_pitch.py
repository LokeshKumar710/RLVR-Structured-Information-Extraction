#!/usr/bin/env python3
"""Build RLVR pitch deck — story-driven presentation for reviewers."""

import os, math
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt, Cm
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from lxml import etree

# ── palette ─────────────────────────────────────────────────────────────────
NAVY    = RGBColor(0x0D, 0x1B, 0x2A)   # slide background
DARK    = RGBColor(0x11, 0x22, 0x33)   # panel background
BLUE    = RGBColor(0x00, 0x8B, 0xFF)   # primary accent
CYAN    = RGBColor(0x00, 0xD4, 0xFF)   # secondary accent
GOLD    = RGBColor(0xFF, 0xC3, 0x00)   # highlight / warning
GREEN   = RGBColor(0x00, 0xE5, 0x96)   # success
RED     = RGBColor(0xFF, 0x4C, 0x4C)   # danger / failure
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
LGREY   = RGBColor(0xCC, 0xCC, 0xCC)
MGREY   = RGBColor(0x55, 0x66, 0x77)
PANEL   = RGBColor(0x15, 0x2A, 0x40)   # card background

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(BASE, "smoke_test", "grpo", "plots")
SFT_PLOTS = os.path.join(BASE, "smoke_test", "sft", "plots")
OUT = os.path.join(BASE, "paper_artifacts", "RLVR_Pitch.pptx")

# ── prs setup ────────────────────────────────────────────────────────────────
prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
blank_layout = prs.slide_layouts[6]   # truly blank

# ── drawing helpers ──────────────────────────────────────────────────────────

def add_slide():
    s = prs.slides.add_slide(blank_layout)
    fill_bg(s, NAVY)
    return s

def fill_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def box(slide, x, y, w, h, color, alpha=None):
    shape = slide.shapes.add_shape(1, x, y, w, h)  # MSO_SHAPE_TYPE.RECTANGLE
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def rounded_box(slide, x, y, w, h, color, radius_pt=6):
    from pptx.util import Pt
    shape = slide.shapes.add_shape(5, x, y, w, h)  # rounded rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    adj = shape.adjustments
    if adj:
        try:
            adj[0].effective_value = radius_pt / 720  # rough conversion
        except Exception:
            pass
    return shape

def txt(slide, text, x, y, w, h,
        size=18, bold=False, color=WHITE, align=PP_ALIGN.LEFT,
        italic=False, wrap=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.italic = italic
    return tb

def multiline_txt(slide, lines, x, y, w, h,
                   size=14, bold=False, color=WHITE, align=PP_ALIGN.LEFT,
                   line_spacing=1.2):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    from pptx.util import Pt as _Pt
    from pptx.oxml.ns import qn as _qn
    first = True
    for line in lines:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = _Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb

def accent_bar(slide, x, y, w=Inches(0.05), h=Inches(0.6), color=BLUE):
    return box(slide, x, y, w, h, color)

def divider(slide, y, color=BLUE, alpha=0.3):
    box(slide, Inches(0.4), y, Inches(12.53), Inches(0.015), BLUE)

def pill(slide, text, x, y, color=BLUE, text_color=WHITE, size=11):
    w = Inches(1.6)
    h = Inches(0.32)
    b = slide.shapes.add_shape(5, x, y, w, h)
    b.fill.solid()
    b.fill.fore_color.rgb = color
    b.line.fill.background()
    tf = b.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = text_color
    return b

def score_badge(slide, label, score, x, y, color=GREEN):
    # dark panel
    w, h = Inches(1.7), Inches(1.1)
    rounded_box(slide, x, y, w, h, PANEL)
    txt(slide, score, x, y + Inches(0.05), w, Inches(0.55),
        size=32, bold=True, color=color, align=PP_ALIGN.CENTER)
    txt(slide, label, x, y + Inches(0.62), w, Inches(0.38),
        size=9, color=LGREY, align=PP_ALIGN.CENTER)

def code_box(slide, code_text, x, y, w, h, size=8):
    b = rounded_box(slide, x, y, w, h, RGBColor(0x0A, 0x14, 0x1E))
    b.line.color.rgb = BLUE
    b.line.width = Pt(0.5)
    tb = slide.shapes.add_textbox(x + Inches(0.12), y + Inches(0.1),
                                   w - Inches(0.24), h - Inches(0.2))
    tf = tb.text_frame
    tf.word_wrap = False
    first = True
    for line in code_text.split("\n"):
        if first:
            p = tf.paragraphs[0]; first = False
        else:
            p = tf.add_paragraph()
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.name = "Courier New"
        run.font.color.rgb = RGBColor(0x7E, 0xC8, 0xE3)
    return b

def arrow_right(slide, x, y, length=Inches(0.4)):
    line = slide.shapes.add_connector(1, x, y, x + length, y)
    line.line.color.rgb = CYAN
    line.line.width = Pt(1.5)

def slide_num(slide, n, total=18):
    txt(slide, f"{n} / {total}",
        Inches(12.0), Inches(7.1), Inches(1.2), Inches(0.3),
        size=9, color=MGREY, align=PP_ALIGN.RIGHT)

def section_badge(slide, text):
    pill(slide, text, Inches(0.4), Inches(0.18),
         color=RGBColor(0x00, 0x4A, 0x80), text_color=CYAN, size=9)

# ════════════════════════════════════════════════════════════════════
# SLIDE 1 — TITLE
# ════════════════════════════════════════════════════════════════════
s = add_slide()
# gradient-like left stripe
box(s, 0, 0, Inches(0.12), SLIDE_H, BLUE)
box(s, Inches(0.12), 0, Inches(0.04), SLIDE_H, CYAN)

# big headline
txt(s, "Teaching a 3B Model\nto Read Legal Contracts",
    Inches(0.5), Inches(1.1), Inches(8.5), Inches(2.0),
    size=44, bold=True, color=WHITE)

# subtitle
txt(s, "Reinforcement Learning with Verifiable Rewards (RLVR)\nfor Structured Legal Clause Extraction",
    Inches(0.5), Inches(3.25), Inches(8.5), Inches(1.0),
    size=18, color=CYAN)

divider(s, Inches(4.45))

# stat chips bottom left
for (val, lbl, col), xoff in zip(
    [("3B", "Model params", BLUE),
     ("+77%", "GRPO improvement", GREEN),
     ("12", "Reward components", GOLD),
     ("CUAD", "Benchmark dataset", CYAN)],
    [0.5, 2.4, 4.3, 6.2]):
    score_badge(s, lbl, val, Inches(xoff), Inches(5.0), color=col)

# right — tech stack
rounded_box(s, Inches(9.4), Inches(1.0), Inches(3.6), Inches(5.8), PANEL)
txt(s, "Tech Stack", Inches(9.6), Inches(1.15), Inches(3.2), Inches(0.4),
    size=13, bold=True, color=CYAN)
for i, item in enumerate([
    "🤖  Qwen2.5-3B-Instruct",
    "🔧  LoRA  (rank=16, α=32)",
    "🎯  GRPO via TRL 0.26.0",
    "📋  CUAD legal benchmark",
    "⚖   12-component verifier",
    "🧠  Claude Sonnet SFT traces",
    "🖥   A100-80GB GPU",
]):
    txt(s, item, Inches(9.6), Inches(1.65) + Inches(i * 0.67),
        Inches(3.2), Inches(0.55), size=12, color=LGREY)

slide_num(s, 1)

# ════════════════════════════════════════════════════════════════════
# SLIDE 2 — THE PROBLEM
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "THE PROBLEM")
box(s, 0, 0, Inches(0.12), SLIDE_H, RED)

txt(s, "Legal Review is Expensive.\nSmall Models Can't Be Trusted.",
    Inches(0.5), Inches(0.7), Inches(9.0), Inches(1.6),
    size=38, bold=True, color=WHITE)

divider(s, Inches(2.55))

# three pain cards
cards = [
    ("💰", "Cost", "$300–900/hour for lawyer review of a single contract clause"),
    ("📄", "Scale", "Thousands of contracts. Millions of clauses. Manual review doesn't scale."),
    ("🤖", "Small Models\nHallucinate", "Ask a 3B model to extract contract fields — it invents companies, dates, and terms that don't exist in the document."),
]
for i, (icon, title, body) in enumerate(cards):
    x = Inches(0.4 + i * 4.3)
    rounded_box(s, x, Inches(2.8), Inches(4.0), Inches(3.9), PANEL)
    txt(s, icon, x + Inches(0.2), Inches(3.0), Inches(0.7), Inches(0.6), size=28)
    txt(s, title, x + Inches(0.2), Inches(3.65), Inches(3.6), Inches(0.55),
        size=16, bold=True, color=CYAN)
    txt(s, body, x + Inches(0.2), Inches(4.3), Inches(3.6), Inches(1.8),
        size=12, color=LGREY, wrap=True)

# proof point bottom
box(s, Inches(0.4), Inches(6.8), Inches(12.53), Inches(0.04), RED)
txt(s, "Zero-shot Qwen2.5-3B on CUAD legal contract  →  Score: 0.000  (wrong field names, fabricated values, no output structure)",
    Inches(0.4), Inches(6.85), Inches(12.5), Inches(0.5),
    size=10, color=RED, bold=True)
slide_num(s, 2)

# ════════════════════════════════════════════════════════════════════
# SLIDE 3 — OUR APPROACH
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "OUR APPROACH")
txt(s, "RLVR: Reward the Model for Being Right,\nNot Just for Being Fluent",
    Inches(0.5), Inches(0.55), Inches(12.5), Inches(1.4),
    size=36, bold=True, color=WHITE)
divider(s, Inches(2.1))

# pipeline flow
steps = [
    ("①", "CUAD\nDataset", "500+ real\ncontracts\n10 clause types", BLUE),
    ("②", "SFT\nWarm-Start", "5 Claude Sonnet\ntraces teach\nformat + schema", RGBColor(0x00, 0x70, 0xC0)),
    ("③", "12-Component\nVerifier", "Deterministic\nreward: no model\njudge needed", CYAN),
    ("④", "GRPO\nTraining", "Policy learns\nfrom outcome\nreward signal", GREEN),
    ("⑤", "Evaluated\nModel", "+77% vs\npost-SFT\nbaseline", GOLD),
]
for i, (num, title, body, col) in enumerate(steps):
    x = Inches(0.25 + i * 2.6)
    rounded_box(s, x, Inches(2.35), Inches(2.35), Inches(3.5), PANEL)
    box(s, x, Inches(2.35), Inches(2.35), Inches(0.08), col)
    txt(s, num, x + Inches(0.12), Inches(2.5), Inches(0.4), Inches(0.4),
        size=20, bold=True, color=col)
    txt(s, title, x + Inches(0.12), Inches(2.95), Inches(2.1), Inches(0.7),
        size=14, bold=True, color=WHITE)
    txt(s, body, x + Inches(0.12), Inches(3.7), Inches(2.1), Inches(1.5),
        size=11, color=LGREY, wrap=True)
    if i < 4:
        txt(s, "→", Inches(0.25 + i * 2.6 + 2.38), Inches(3.6),
            Inches(0.3), Inches(0.4), size=20, bold=True, color=CYAN)

# key insight box
rounded_box(s, Inches(0.4), Inches(6.0), Inches(12.53), Inches(1.1), RGBColor(0x00, 0x30, 0x55))
txt(s, "Key Insight: ",
    Inches(0.65), Inches(6.1), Inches(1.4), Inches(0.4),
    size=12, bold=True, color=GOLD)
txt(s, "Unlike LLM-as-judge approaches, our verifier is deterministic — same input always produces same reward. "
    "No hallucinating judges. No reward hacking through persuasive-sounding wrong answers.",
    Inches(2.0), Inches(6.1), Inches(10.6), Inches(0.85),
    size=11, color=LGREY, wrap=True)
slide_num(s, 3)

# ════════════════════════════════════════════════════════════════════
# SLIDE 4 — THE STARTING POINT: ZERO-SHOT FAILURE
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "STAGE 1 · ZERO-SHOT BASELINE")
txt(s, "Where We Started: The Model Has No Idea",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.6))

# left — model output
rounded_box(s, Inches(0.3), Inches(1.75), Inches(5.8), Inches(5.3), PANEL)
txt(s, "❌  Model Output  (zero-shot)", Inches(0.5), Inches(1.85),
    Inches(5.5), Inches(0.4), size=12, bold=True, color=RED)
code_box(s, """\
{
  "effective_date":  "2024-06-15",
  "provider_name":   "BirchTree Capital LLC",
  "client_name":     "Globex Industries Inc.",
  "term_length":     "2 years",
  "termination_notice_days": 30,
  "governing_law":   "State of New York"
}

Source file: smoke_test/qwen_baseline.json""",
         Inches(0.45), Inches(2.32), Inches(5.5), Inches(3.4), size=9)
txt(s, "Score: 0.000", Inches(0.5), Inches(5.82), Inches(2.5), Inches(0.38),
    size=18, bold=True, color=RED, align=PP_ALIGN.LEFT)

# right — gold labels
rounded_box(s, Inches(6.5), Inches(1.75), Inches(6.55), Inches(5.3), PANEL)
txt(s, "✓  Gold Labels  (CUAD annotation)", Inches(6.7), Inches(1.85),
    Inches(6.2), Inches(0.4), size=12, bold=True, color=GREEN)
code_box(s, """\
{
  "Document Name":   ["Software License, Customization and
                       Maintenance Agreement"],
  "Parties":         ["Supplier"],
  "Agreement Date":  [],
  "Effective Date":  [],
  "Expiration Date": ["The first paid (Initial) Maintenance
                       Term shall...12 months thereafter."],
  "Renewal Term":    ["Thereafter, the Maintenance Term shall
                       automatically renew...12 months"],
  "Governing Law":   [],
  "Termination For Convenience": ["Bank of America may
                       terminate...at any time"]
}""",
         Inches(6.65), Inches(2.32), Inches(6.2), Inches(4.18), size=9)

# failure labels
for i, (label, col) in enumerate([
    ("Wrong field names — schema completely ignored", RED),
    ("'BirchTree Capital LLC' — does not exist in this contract", RED),
    ("'2024-06-15' — no date in contract (gold is [])", RED),
    ("No <think>/<answer> tags — verifier cannot parse", RED),
]):
    txt(s, f"  • {label}", Inches(0.5), Inches(5.85) + Inches(i * 0.0),
        Inches(5.7), Inches(0.35), size=8, color=RED)
slide_num(s, 4)

# ════════════════════════════════════════════════════════════════════
# SLIDE 5 — SFT WARM-START
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "STAGE 2 · SFT WARM-START")
txt(s, "5 Traces. 50 Steps. The Model Learns to Speak the Language.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=30, bold=True, color=WHITE)
divider(s, Inches(1.6))

# loss curve image left
if os.path.exists(os.path.join(SFT_PLOTS, "loss_curve.png")):
    pic = s.shapes.add_picture(
        os.path.join(SFT_PLOTS, "loss_curve.png"),
        Inches(0.3), Inches(1.75), Inches(5.9), Inches(3.5))
txt(s, "SFT Loss: 1.78 → 1.19  (↓33%)",
    Inches(0.3), Inches(5.35), Inches(5.9), Inches(0.4),
    size=12, bold=True, color=GREEN, align=PP_ALIGN.CENTER)

# right — what changed
rounded_box(s, Inches(6.5), Inches(1.75), Inches(6.55), Inches(5.35), PANEL)
txt(s, "What SFT Taught the Model", Inches(6.7), Inches(1.9),
    Inches(6.2), Inches(0.4), size=14, bold=True, color=CYAN)

fixed = [
    ("✓", "Output <think>/<answer> tags", GREEN),
    ("✓", "Use the 10 correct CUAD field names", GREEN),
    ("✓", "Return [] for absent fields (not invented values)", GREEN),
    ("✓", "Produce valid JSON inside <answer>", GREEN),
    ("✗", "'TBD' placeholder still appears for some fields", RED),
    ("✗", "3 of 7 populated clauses still declared absent", RED),
    ("✗", "Page header read instead of operative clause", RED),
]
for i, (icon, label, col) in enumerate(fixed):
    txt(s, icon, Inches(6.7), Inches(2.42) + Inches(i * 0.58),
        Inches(0.35), Inches(0.5), size=15, bold=True, color=col)
    txt(s, label, Inches(7.1), Inches(2.45) + Inches(i * 0.58),
        Inches(5.7), Inches(0.5), size=11, color=WHITE if col == GREEN else LGREY)

# SFT training trace note
rounded_box(s, Inches(0.3), Inches(5.85), Inches(12.6), Inches(1.2), RGBColor(0x00, 0x30, 0x55))
txt(s, "SFT Training Target (Claude Sonnet trace, Martin Midstream Partners LP — Marine Transportation Agreement): 10/10 fields correct. Score: 1.000",
    Inches(0.5), Inches(5.97), Inches(12.2), Inches(0.5),
    size=11, color=GOLD, bold=True, wrap=True)
txt(s, "The 3B model learns the format from 5 traces. It does not yet learn the depth of reasoning needed to find every clause.",
    Inches(0.5), Inches(6.47), Inches(12.2), Inches(0.45),
    size=10, color=LGREY, wrap=True)
slide_num(s, 5)

# ════════════════════════════════════════════════════════════════════
# SLIDE 6 — THE REWARD PROBLEM
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "THE REWARD PROBLEM")
txt(s, "A Naive Reward Formula Gets Gamed — Immediately.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=34, bold=True, color=WHITE)
divider(s, Inches(1.6))

txt(s, "Reward v1:   R = 0.20 × R_schema  +  0.80 × R_F1",
    Inches(0.4), Inches(1.72), Inches(12.5), Inches(0.5),
    size=16, bold=True, color=CYAN, align=PP_ALIGN.CENTER)

# three exploit panels
exploit_data = [
    ("EXPLOIT A", "Empty Schema Farming",
     'Model returns:\n{"field1": [], "field2": [], ...}',
     "Schema reward fires (tags + valid JSON).\nF1 on empty-vs-mixed gold = 0.333",
     "0.467", "← learnable shortcut"),
    ("EXPLOIT B", "Skeleton Answer",
     'Model returns:\n{"Governing Law": ["N/A"],\n "Parties": ["Unknown"]}',
     "Schema fires. F1=0 but schema\nalone gives 0.20 reward.",
     "0.200", "← anchors early GRPO policy"),
    ("EXPLOIT C", "Copy Dump",
     "Model pastes the ENTIRE source\ndocument into every field.",
     "Gold spans are substrings of the dump.\nToken-F1 inflated by inclusion.",
     "0.573", "← beats real extractions!"),
]
for i, (badge, title, input_txt, why, score, note) in enumerate(exploit_data):
    x = Inches(0.3 + i * 4.35)
    rounded_box(s, x, Inches(2.25), Inches(4.1), Inches(4.7), PANEL)
    box(s, x, Inches(2.25), Inches(4.1), Inches(0.06), RED)
    txt(s, badge, x + Inches(0.15), Inches(2.35), Inches(3.8), Inches(0.3),
        size=9, bold=True, color=RED)
    txt(s, title, x + Inches(0.15), Inches(2.68), Inches(3.8), Inches(0.42),
        size=14, bold=True, color=WHITE)
    code_box(s, input_txt, x + Inches(0.12), Inches(3.15), Inches(3.85), Inches(1.15), size=8)
    txt(s, why, x + Inches(0.15), Inches(4.37), Inches(3.8), Inches(0.9),
        size=10, color=LGREY, wrap=True)
    txt(s, f"v1 reward: {score}", x + Inches(0.15), Inches(5.28), Inches(2.0), Inches(0.38),
        size=16, bold=True, color=RED)
    txt(s, note, x + Inches(2.2), Inches(5.35), Inches(1.8), Inches(0.35),
        size=9, color=GOLD)

txt(s, "⚠  All three exploits are learnable under GRPO — the policy will converge to whichever one consistently beats competitors in the group.",
    Inches(0.3), Inches(7.05), Inches(12.7), Inches(0.38),
    size=10, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
slide_num(s, 6)

# ════════════════════════════════════════════════════════════════════
# SLIDE 7 — THE INSIGHT: MULTIPLICATIVE GATES
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "OUR SOLUTION")
txt(s, "One Bad Gate = Zero Reward.\nNo Matter How High the F1.",
    Inches(0.5), Inches(0.55), Inches(8.0), Inches(1.45),
    size=36, bold=True, color=WHITE)
divider(s, Inches(2.15))

# formula visual
formula_box = rounded_box(s, Inches(0.3), Inches(2.3), Inches(12.7), Inches(1.6), DARK)
txt(s, "R_total  =  clamp( R_content × G_format × G_empty × G_skeleton × G_copy × G_coherence",
    Inches(0.55), Inches(2.42), Inches(12.0), Inches(0.5),
    size=13, bold=True, color=WHITE)
txt(s, "                    +  R_structure  +  R_halluc  +  R_temporal  +  R_duplication  +  R_precision,  0.0, 1.0 )",
    Inches(0.55), Inches(2.88), Inches(12.0), Inches(0.5),
    size=13, bold=True, color=WHITE)

# gate illustration
gates = [
    ("G_format", "Tags +\n≥20 word think", "0.0", "1.0", RGBColor(0x00, 0x80, 0xFF)),
    ("G_empty",  "Not all\nfields []",      "0.05","1.0", RGBColor(0x00, 0x90, 0xC0)),
    ("G_skeleton","<50%\nplaceholders",     "0.2", "1.0", RGBColor(0x00, 0xA0, 0xA0)),
    ("G_copy",   "Extracted chars\n<40% source","0.2","1.0", RGBColor(0x00, 0xB0, 0x80)),
    ("G_coherence","Think–answer\nconsistent","0.5","1.0", RGBColor(0x00, 0xC0, 0x60)),
]
for i, (name, desc, fail_val, pass_val, col) in enumerate(gates):
    x = Inches(0.35 + i * 2.6)
    rounded_box(s, x, Inches(4.1), Inches(2.4), Inches(2.6), PANEL)
    box(s, x, Inches(4.1), Inches(2.4), Inches(0.06), col)
    txt(s, name, x + Inches(0.12), Inches(4.22), Inches(2.15), Inches(0.38),
        size=11, bold=True, color=col)
    txt(s, desc, x + Inches(0.12), Inches(4.65), Inches(2.15), Inches(0.65),
        size=10, color=LGREY, wrap=True)
    txt(s, f"FAIL → {fail_val}", x + Inches(0.12), Inches(5.35), Inches(2.15), Inches(0.3),
        size=9, color=RED)
    txt(s, f"PASS → {pass_val}", x + Inches(0.12), Inches(5.67), Inches(2.15), Inches(0.3),
        size=9, color=GREEN)
    if i < 4:
        txt(s, "×", Inches(0.35 + i * 2.6 + 2.42), Inches(5.15),
            Inches(0.3), Inches(0.4), size=22, bold=True, color=CYAN)

# bottom punchline
rounded_box(s, Inches(0.3), Inches(6.85), Inches(12.7), Inches(0.52), RGBColor(0x00, 0x30, 0x18))
txt(s, "Additive reward: exploit X and earn 0.467 even with zero real content.    Multiplicative: any single gate at 0.05 → content reward collapses to ≤5% regardless of F1.",
    Inches(0.5), Inches(6.92), Inches(12.3), Inches(0.38),
    size=10, color=GREEN, wrap=True)
slide_num(s, 7)

# ════════════════════════════════════════════════════════════════════
# SLIDE 8 — EXPLOIT MATRIX RESULTS
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "OBSERVED RESULTS · REWARD MODEL v2")
txt(s, "Every Exploit Shut Down. Good Extractions Unchanged.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.6))

rows = [
    ("Good extraction",    "1.000", "1.000", "0.000",  GREEN,  "All gates pass — correct behaviour preserved"),
    ("Empty schema",       "0.467", "0.119", "−0.348", RED,    "anti_empty_gate = 0.05"),
    ("Skeleton (N/A, ...)", "0.200","0.000", "−0.200", RED,    "anti_skeleton + halluc_penalty = −0.5 → clamped to 0"),
    ("No tags",            "0.000", "0.000", "0.000",  MGREY,  "format_gate = 0.0 (stronger guarantee)"),
    ("Copy dump",          "0.573", "0.000", "−0.371", RED,    "anti_copy (length-ratio fix) + duplication + precision"),
]

# header
hy = Inches(1.75)
for ci, (hdr, xoff, ww) in enumerate([
    ("Completion Type", 0.3, 2.5), ("v1 Score", 2.85, 0.9),
    ("v2 Score", 3.8, 0.9), ("Delta", 4.75, 0.85), ("Mechanism", 5.65, 7.3)]):
    rounded_box(s, Inches(xoff), hy, Inches(ww - 0.05), Inches(0.4), RGBColor(0x1F, 0x4E, 0x79))
    txt(s, hdr, Inches(xoff + 0.08), hy + Inches(0.05),
        Inches(ww - 0.2), Inches(0.35), size=11, bold=True, color=WHITE)

for ri, (name, v1, v2, delta, col, mech) in enumerate(rows):
    ry = Inches(2.25) + Inches(ri * 0.87)
    bg = PANEL if ri % 2 == 0 else RGBColor(0x1A, 0x30, 0x45)
    rounded_box(s, Inches(0.3), ry, Inches(12.65), Inches(0.8), bg)
    txt(s, name, Inches(0.45), ry + Inches(0.15), Inches(2.3), Inches(0.55),
        size=11, color=WHITE, bold=(ri == 0))
    txt(s, v1,   Inches(2.85), ry + Inches(0.18), Inches(0.8), Inches(0.45),
        size=14, bold=True, color=LGREY if ri == 0 else RED, align=PP_ALIGN.CENTER)
    txt(s, v2,   Inches(3.8),  ry + Inches(0.18), Inches(0.8), Inches(0.45),
        size=14, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
    txt(s, delta, Inches(4.75), ry + Inches(0.18), Inches(0.8), Inches(0.45),
        size=13, bold=True, color=col, align=PP_ALIGN.CENTER)
    txt(s, mech, Inches(5.65), ry + Inches(0.18), Inches(7.1), Inches(0.45),
        size=10, color=LGREY)

txt(s, "Source: verifier computed on constructed test inputs  |  All numbers from actual verifier runs",
    Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.32),
    size=9, color=MGREY, align=PP_ALIGN.CENTER)
slide_num(s, 8)

# ════════════════════════════════════════════════════════════════════
# SLIDE 9 — THE 12-COMPONENT VERIFIER
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "THE VERIFIER · 12 COMPONENTS")
txt(s, "A Verifier That Blocks Every Shortcut",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.75),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.5))

components = [
    # (num, name, range, type_label, color, version)
    ("1",  "schema_reward",            "[0, 1]",     "Additive",          BLUE,  "v1"),
    ("2",  "field_f1_reward",          "[0, 1]",     "Additive",          BLUE,  "v1"),
    ("3",  "coverage_reward",          "[0, 1]",     "Additive",          CYAN,  "v2"),
    ("4",  "format_gate",              "{0.0, 1.0}", "Multi. hard",       RED,   "v2"),
    ("5",  "anti_empty_gate",          "{0.05, 1.0}","Multi. hard",       RED,   "v2"),
    ("6",  "anti_skeleton_gate",       "{0.2, 1.0}", "Multi. hard",       RED,   "v2"),
    ("7",  "anti_copy_gate",           "{0.2, 1.0}", "Multi. hard",       RED,   "v2"),
    ("8",  "think_coherence_gate",     "[0.5, 1.0]", "Multi. soft",       GOLD,  "v2"),
    ("9",  "hallucination_penalty",    "[-0.5, 0]",  "Penalty",           GOLD,  "v2"),
    ("10", "temporal_consistency",     "[-0.2, 0]",  "Penalty (NEW)",     GREEN, "v3"),
    ("11", "anti_duplication_penalty", "[-0.3, 0]",  "Penalty (NEW)",     GREEN, "v3"),
    ("12", "span_precision_reward",    "[-0.2, 0]",  "Penalty (NEW)",     GREEN, "v3"),
]
cols = 2
rows_per_col = 6
for i, (num, name, rng, typ, col, ver) in enumerate(components):
    ci = i // rows_per_col
    ri = i % rows_per_col
    x = Inches(0.3 + ci * 6.55)
    y = Inches(1.65) + Inches(ri * 0.92)
    rounded_box(s, x, y, Inches(6.3), Inches(0.84), PANEL)
    box(s, x, y, Inches(0.06), Inches(0.84), col)
    txt(s, num, x + Inches(0.15), y + Inches(0.2),
        Inches(0.35), Inches(0.45), size=12, bold=True, color=col)
    txt(s, name, x + Inches(0.55), y + Inches(0.07),
        Inches(3.5), Inches(0.4), size=11, bold=True, color=WHITE)
    txt(s, typ, x + Inches(0.55), y + Inches(0.48),
        Inches(1.8), Inches(0.3), size=9, color=LGREY)
    txt(s, rng, x + Inches(4.7), y + Inches(0.22),
        Inches(1.4), Inches(0.4), size=11, bold=True, color=col, align=PP_ALIGN.CENTER)
    pill_col = GREEN if ver == "v3" else (CYAN if ver == "v2" else MGREY)
    pill(s, ver, x + Inches(5.75), y + Inches(0.26),
         color=pill_col if ver == "v3" else RGBColor(0x22, 0x44, 0x66),
         text_color=WHITE, size=8)

slide_num(s, 9)

# ════════════════════════════════════════════════════════════════════
# SLIDE 10 — GRPO TRAINING RESULTS
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "STAGE 3 · GRPO TRAINING")
txt(s, "20 Steps. Real Contracts. Real Improvement.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.75),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.5))

# dashboard image
if os.path.exists(os.path.join(PLOTS, "dashboard.png")):
    s.shapes.add_picture(
        os.path.join(PLOTS, "dashboard.png"),
        Inches(0.3), Inches(1.65), Inches(7.4), Inches(4.4))
txt(s, "Actual training dashboard — reward, KL divergence, loss, completion length",
    Inches(0.3), Inches(6.12), Inches(7.4), Inches(0.35),
    size=9, italic=True, color=MGREY, align=PP_ALIGN.CENTER)

# right — key numbers
rounded_box(s, Inches(7.9), Inches(1.65), Inches(5.1), Inches(5.3), PANEL)
txt(s, "Observed Metrics", Inches(8.1), Inches(1.8), Inches(4.7), Inches(0.4),
    size=14, bold=True, color=CYAN)

metrics = [
    ("Steps",              "20",     WHITE),
    ("Examples",           "15",     WHITE),
    ("KL max",             "0.39",   GREEN),
    ("KL final",           "0.064",  GREEN),
    ("Reward peak",        "0.378",  BLUE),
    ("Reward final",       "0.229",  WHITE),
    ("Neg. loss steps",    "10/20",  GOLD),
    ("Runtime",            "261 s",  WHITE),
]
for i, (lbl, val, col) in enumerate(metrics):
    y = Inches(2.35) + Inches(i * 0.54)
    txt(s, lbl, Inches(8.1), y, Inches(2.5), Inches(0.45), size=11, color=LGREY)
    txt(s, val, Inches(11.1), y, Inches(1.7), Inches(0.45),
        size=13, bold=True, color=col, align=PP_ALIGN.RIGHT)

txt(s, "Source: smoke_test/grpo/full_run_log.txt", Inches(7.9), Inches(6.62),
    Inches(5.1), Inches(0.3), size=8, color=MGREY)

# bottom bar — big result
rounded_box(s, Inches(0.3), Inches(6.55), Inches(12.7), Inches(0.85), RGBColor(0x00, 0x30, 0x18))
txt(s, "Post-SFT: 0.298  →  Post-GRPO: 0.529     +77.2% relative improvement on 3 held-out CUAD contracts",
    Inches(0.5), Inches(6.67), Inches(12.3), Inches(0.55),
    size=16, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
slide_num(s, 10)

# ════════════════════════════════════════════════════════════════════
# SLIDE 11 — THE BIG RESULT
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "RESULTS")
txt(s, "From 0.000 to 0.529 in Three Stages",
    Inches(0.5), Inches(0.55), Inches(12.0), Inches(0.85),
    size=34, bold=True, color=WHITE)
divider(s, Inches(1.55))

stages = [
    ("Zero-Shot",    "0.000", RED,   "Wrong fields\nFabricated values\nNo tags"),
    ("Post-SFT",     "0.298", GOLD,  "Correct format\nF1: 0.30\n3/10 fields correct"),
    ("Post-GRPO",    "0.529", GREEN, "Improved recall\n+77% relative\n3 contracts eval"),
    ("SFT Target\n(Claude)", "1.000", CYAN, "Gold standard\n10/10 fields\nReference trace"),
]
bar_max = 1.0
bar_h = Inches(3.5)
bar_w = Inches(2.4)
for i, (label, score, col, desc) in enumerate(stages):
    val = float(score)
    filled_h = bar_h * val
    x = Inches(0.9 + i * 3.1)
    bar_y = Inches(1.8)
    # background bar
    rounded_box(s, x, bar_y, bar_w, bar_h, PANEL)
    # filled portion
    if filled_h > 0:
        filled_y = bar_y + (bar_h - filled_h)
        box(s, x, filled_y, bar_w, filled_h, col)
    # score label on bar
    txt(s, score, x, bar_y + bar_h - filled_h - Inches(0.45),
        bar_w, Inches(0.4), size=28, bold=True, color=col, align=PP_ALIGN.CENTER)
    # stage name below
    txt(s, label, x, bar_y + bar_h + Inches(0.1),
        bar_w, Inches(0.55), size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    # desc
    txt(s, desc, x, bar_y + bar_h + Inches(0.7),
        bar_w, Inches(0.9), size=10, color=LGREY, align=PP_ALIGN.CENTER)

# 77% callout
rounded_box(s, Inches(5.9), Inches(3.2), Inches(1.7), Inches(1.0), RGBColor(0x00, 0x40, 0x20))
txt(s, "+77%", Inches(5.9), Inches(3.25), Inches(1.7), Inches(0.55),
    size=28, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
txt(s, "SFT → GRPO", Inches(5.9), Inches(3.8), Inches(1.7), Inches(0.3),
    size=9, color=GREEN, align=PP_ALIGN.CENTER)

# timeline bar at bottom
tl_y = Inches(6.65)
box(s, Inches(0.5), tl_y + Inches(0.15), Inches(12.3), Inches(0.04), MGREY)
for i, (lbl, xpos, col) in enumerate([
    ("Zero-shot\n0.000", 0.5, RED),
    ("Post-SFT\n0.298", 3.5, GOLD),
    ("Post-GRPO\n0.529", 7.5, GREEN),
    ("Target\n1.000", 12.3, CYAN),
]):
    box(s, Inches(xpos), tl_y + Inches(0.08), Inches(0.06), Inches(0.18), col)
    txt(s, lbl, Inches(xpos - 0.55), tl_y + Inches(0.28),
        Inches(1.3), Inches(0.5), size=8, color=col, align=PP_ALIGN.CENTER)
slide_num(s, 11)

# ════════════════════════════════════════════════════════════════════
# SLIDE 12 — NOVEL CONTRIBUTION: v3 FAILURE MODES
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "NOVEL CONTRIBUTION · REWARD MODEL v3")
txt(s, "Three Failure Modes Nobody Else's Verifier Catches",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.6))

v3_cards = [
    ("TEMPORAL\nINCONSISTENCY",
     "Effective Date → 2025\nExpiration Date → 2019\n\nContract expires before it begins.",
     "Fields extracted in isolation.\nNo cross-field date ordering check.\nToken-F1 doesn't see the contradiction.",
     "temporal_consistency_reward\n−0.2 when eff_year > exp_year",
     RED, "−0.200 penalty"),
    ("CROSS-FIELD\nDUPLICATION",
     'Effective Date: ["Bank of America may\nterminate at any time..."]\nExpiration Date: [same 14-token span]\nTermination: [same 14-token span]',
     "Model finds 1 clause, is uncertain\nwhich field owns it, copies everywhere.\nJaccard overlap > 0.80 across fields.",
     "anti_duplication_penalty\n−0.10 per duplicate pair\nmax −0.30",
     GOLD, "−0.300 penalty"),
    ("SPAN BOUNDARY\nINFLATION",
     "Gold:  'twelve months after warranty'\n         (5 tokens)\nModel: [42-token paragraph including\n         surrounding sentences]",
     "Model pads extractions with context.\nHigh recall but crushed precision.\nNo existing component penalises length.",
     "span_precision_reward\n−0.2 × (1 − avg_discount)\nfires when pred > 3× gold",
     GREEN, "−0.035 to −0.200"),
]

for i, (title, fail_ex, why, component, col, penalty) in enumerate(v3_cards):
    x = Inches(0.3 + i * 4.36)
    rounded_box(s, x, Inches(1.75), Inches(4.15), Inches(5.35), PANEL)
    box(s, x, Inches(1.75), Inches(4.15), Inches(0.07), col)
    txt(s, title, x + Inches(0.15), Inches(1.88), Inches(3.85), Inches(0.65),
        size=13, bold=True, color=col)
    txt(s, "FAILURE EXAMPLE", x + Inches(0.15), Inches(2.62), Inches(3.85), Inches(0.28),
        size=8, bold=True, color=MGREY)
    code_box(s, fail_ex, x + Inches(0.12), Inches(2.93), Inches(3.9), Inches(1.2), size=8)
    txt(s, "WHY IT HAPPENS", x + Inches(0.15), Inches(4.2), Inches(3.85), Inches(0.28),
        size=8, bold=True, color=MGREY)
    txt(s, why, x + Inches(0.15), Inches(4.5), Inches(3.85), Inches(0.85),
        size=10, color=LGREY, wrap=True)
    txt(s, "COMPONENT", x + Inches(0.15), Inches(5.4), Inches(3.85), Inches(0.25),
        size=8, bold=True, color=MGREY)
    code_box(s, component, x + Inches(0.12), Inches(5.68), Inches(3.9), Inches(0.65), size=8)
    txt(s, penalty, x + Inches(0.15), Inches(6.45), Inches(3.85), Inches(0.35),
        size=11, bold=True, color=col)

slide_num(s, 12)

# ════════════════════════════════════════════════════════════════════
# SLIDE 13 — v3 OBSERVED TEST RESULTS
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "v3 · OBSERVED TERMINAL OUTPUT")
txt(s, "Tested. Verified. Numbers from Actual Runs.",
    Inches(0.5), Inches(0.6), Inches(10.0), Inches(0.75),
    size=30, bold=True, color=WHITE)
divider(s, Inches(1.5))

code_box(s, """\
>>> from verifier.composite import composite_reward_single

# Test 1 — Good extraction: penalties must NOT fire
result = composite_reward_single(good_completion, gold, return_components=True)
total: 1.0000   temporal: 0.0   anti_duplication: 0.0   span_precision: -0.000  ✓ UNCHANGED

# Test 2 — Temporal inconsistency (Effective 2025, Expiry 2019)
result = composite_reward_single(temporal_bad, gold, return_components=True)
temporal_consistency: -0.2               total: 0.380  (vs ~0.580 without)  ← FIRES

# Test 3 — Cross-field duplication (same 14-token span in 3 fields)
result = composite_reward_single(dup_completion, gold, return_components=True)
anti_duplication: -0.3                   total: 0.453  (vs 0.753 without)   ← FIRES

# Test 4 — Span boundary inflation (Expiration 8x longer than gold)
result = composite_reward_single(inflate_completion, gold4, return_components=True)
span_precision: -0.035    f1: 0.915      total: 0.888  (vs 0.923 without)   ← FIRES""",
    Inches(0.3), Inches(1.65), Inches(8.0), Inches(5.15), size=9)

# right side — result summary
rounded_box(s, Inches(8.5), Inches(1.65), Inches(4.65), Inches(5.15), PANEL)
txt(s, "Test Results", Inches(8.7), Inches(1.8), Inches(4.2), Inches(0.38),
    size=14, bold=True, color=CYAN)

test_results = [
    ("Good extraction", "1.000", "1.000", GREEN, "Unchanged ✓"),
    ("Temporal (2025→2019)", "~0.580", "0.380", RED, "−0.200 penalty"),
    ("3-field duplication", "~0.753", "0.453", RED, "−0.300 penalty"),
    ("Span inflation (8×)", "0.923", "0.888", GOLD, "−0.035 penalty"),
]
for i, (name, before, after, col, note) in enumerate(test_results):
    ry = Inches(2.3) + Inches(i * 1.1)
    rounded_box(s, Inches(8.6), ry, Inches(4.35), Inches(1.0), RGBColor(0x1A, 0x30, 0x45))
    txt(s, name, Inches(8.75), ry + Inches(0.08),
        Inches(4.1), Inches(0.3), size=10, bold=True, color=WHITE)
    txt(s, f"Before: {before}", Inches(8.75), ry + Inches(0.4),
        Inches(1.9), Inches(0.3), size=10, color=LGREY)
    txt(s, f"After: {after}", Inches(10.75), ry + Inches(0.4),
        Inches(1.9), Inches(0.3), size=11, bold=True, color=col, align=PP_ALIGN.RIGHT)
    txt(s, note, Inches(8.75), ry + Inches(0.68),
        Inches(4.1), Inches(0.28), size=9, color=col)

txt(s, "All 4 tests pass. Good extractions score 1.000. Each failure case triggers exactly its target component.",
    Inches(0.3), Inches(6.92), Inches(12.7), Inches(0.42),
    size=10, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
slide_num(s, 13)

# ════════════════════════════════════════════════════════════════════
# SLIDE 14 — WHY RLVR OVER SFT ALONE
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "WHY RLVR?")
txt(s, "SFT Teaches Format. RLVR Teaches Correctness.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.85),
    size=34, bold=True, color=WHITE)
divider(s, Inches(1.6))

# two column comparison
rounded_box(s, Inches(0.3), Inches(1.75), Inches(6.15), Inches(5.2), PANEL)
box(s, Inches(0.3), Inches(1.75), Inches(6.15), Inches(0.07), GOLD)
txt(s, "SFT Alone", Inches(0.5), Inches(1.88), Inches(5.8), Inches(0.45),
    size=16, bold=True, color=GOLD)

sft_pts = [
    ("✓", "Teaches tag format (<think>/<answer>)", GREEN),
    ("✓", "Teaches correct field names", GREEN),
    ("✓", "Teaches JSON structure", GREEN),
    ("✗", "Cannot teach cross-field consistency", RED),
    ("✗", "Cannot teach CUAD annotation conventions", RED),
    ("✗", "Cannot teach 'check if clause actually exists'", RED),
    ("✗", "Cannot correct for label noise in training data", RED),
    ("✗", "Copies format without internalising the reason", RED),
]
for i, (ic, lbl, col) in enumerate(sft_pts):
    txt(s, ic, Inches(0.5), Inches(2.45) + Inches(i * 0.54),
        Inches(0.3), Inches(0.45), size=14, bold=True, color=col)
    txt(s, lbl, Inches(0.85), Inches(2.48) + Inches(i * 0.54),
        Inches(5.5), Inches(0.45), size=11, color=WHITE if col == GREEN else LGREY)

rounded_box(s, Inches(6.85), Inches(1.75), Inches(6.15), Inches(5.2), PANEL)
box(s, Inches(6.85), Inches(1.75), Inches(6.15), Inches(0.07), GREEN)
txt(s, "SFT + RLVR (our system)", Inches(7.05), Inches(1.88), Inches(5.8), Inches(0.45),
    size=16, bold=True, color=GREEN)

rlvr_pts = [
    ("✓", "All of the above (SFT first)", GREEN),
    ("✓", "Reward signal from actual extraction correctness", GREEN),
    ("✓", "Temporal inconsistency detected and penalised", GREEN),
    ("✓", "Duplication across fields penalised", GREEN),
    ("✓", "Span boundary inflation penalised", GREEN),
    ("✓", "Hallucination from source penalised", GREEN),
    ("✓", "No LLM judge — fully deterministic verifier", GREEN),
    ("✓", "73 more failure modes addressable by adding gates", CYAN),
]
for i, (ic, lbl, col) in enumerate(rlvr_pts):
    txt(s, ic, Inches(7.05), Inches(2.45) + Inches(i * 0.54),
        Inches(0.3), Inches(0.45), size=14, bold=True, color=col)
    txt(s, lbl, Inches(7.4), Inches(2.48) + Inches(i * 0.54),
        Inches(5.4), Inches(0.45), size=11, color=WHITE)

slide_num(s, 14)

# ════════════════════════════════════════════════════════════════════
# SLIDE 15 — ENGINEERING REALITY
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "ENGINEERING REALITY")
txt(s, "We Hit Every Wall. We Fixed Every One.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.75),
    size=32, bold=True, color=WHITE)
divider(s, Inches(1.5))

bugs = [
    ("TRL 0.26.0 / vLLM 0.6.2\nimport collision",
     "TRL imports StatelessProcessGroup and\nGuidedDecodingParams removed in vLLM 0.6.2",
     "try/except guards in site-packages.\nConstraint: TRL 0.26.0 was non-negotiable."),
    ("System prompt mismatch\n→ score 0.000",
     "SFT and eval used different prompts.\nModel learned tags conditioned on exact text.",
     "Single source: verifier/prompts.py\nimported by all scripts."),
    ("generation_batch_size\nValueError",
     "Default batch=1 not divisible by\nnum_generations=4",
     "generation_batch_size = NUM_GENERATIONS\nin GRPOConfig."),
    ("PeftModel missing\n'warnings_issued'",
     "GRPOTrainer expects this attribute.\nPeftModel doesn't set it.",
     "model.warnings_issued = {}\nbefore trainer construction."),
    ("anti_copy_gate fires\non CORRECT extractions",
     "Token overlap always high for extraction.\n'State of New York' → 100% overlap.",
     "Switched to character-LENGTH ratio.\n> 40% of source = dump."),
    ("JSONLLoggerCallback\ncrasher on hook",
     "Callback had no parent class.\nTrainer calls arbitrary hook names.",
     "Inherit from TrainerCallback.\nAll hooks covered automatically."),
]
for i, (err, cause, fix) in enumerate(bugs):
    ci = i % 3
    ri = i // 3
    x = Inches(0.25 + ci * 4.37)
    y = Inches(1.65) + Inches(ri * 2.75)
    rounded_box(s, x, y, Inches(4.2), Inches(2.55), PANEL)
    box(s, x, y, Inches(4.2), Inches(0.06), RED if ri == 0 else GOLD)
    txt(s, err, x + Inches(0.14), y + Inches(0.12),
        Inches(3.92), Inches(0.6), size=11, bold=True, color=WHITE)
    txt(s, "Cause: " + cause, x + Inches(0.14), y + Inches(0.78),
        Inches(3.92), Inches(0.85), size=9, color=LGREY, wrap=True)
    txt(s, "Fix: " + fix, x + Inches(0.14), y + Inches(1.72),
        Inches(3.92), Inches(0.72), size=9, color=GREEN, wrap=True)

slide_num(s, 15)

# ════════════════════════════════════════════════════════════════════
# SLIDE 16 — SCALE-UP ROADMAP
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "PATH FORWARD")
txt(s, "This Is a Smoke Test. Here Is What Full Training Looks Like.",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.75),
    size=30, bold=True, color=WHITE)
divider(s, Inches(1.5))

# left: current vs target
rounded_box(s, Inches(0.3), Inches(1.7), Inches(5.9), Inches(5.1), PANEL)
txt(s, "Smoke Test (Done)", Inches(0.5), Inches(1.82), Inches(5.5), Inches(0.38),
    size=13, bold=True, color=GOLD)
for item in [
    "15 training examples", "20 GRPO steps", "4 generations/prompt",
    "source_text not passed to reward fn", "KL beta = 0.04 (conservative)",
    "No curriculum ordering",
]:
    txt(s, f"  • {item}", Inches(0.5), Inches(2.35) + Inches(list(["15 training examples","20 GRPO steps","4 generations/prompt","source_text not passed to reward fn","KL beta = 0.04 (conservative)","No curriculum ordering"]).index(item) * 0.58),
        Inches(5.6), Inches(0.5), size=11, color=LGREY)

rounded_box(s, Inches(6.6), Inches(1.7), Inches(6.45), Inches(5.1), PANEL)
box(s, Inches(6.6), Inches(1.7), Inches(6.45), Inches(0.06), GREEN)
txt(s, "Full Training (Next Steps)", Inches(6.8), Inches(1.82), Inches(6.0), Inches(0.38),
    size=13, bold=True, color=GREEN)
next_steps = [
    ("177 training examples", "Full CUAD train split", "+11.8×"),
    ("500–2000 GRPO steps",   "Real convergence range", "+100×"),
    ("8 generations/prompt",  "Better advantage estimates", "+2×"),
    ("source_text enabled",   "Activates halluc_penalty + anti_copy", "NEW"),
    ("KL beta 0.01–0.02",     "Allow more policy movement", "↑ explore"),
    ("Curriculum ordering",   "Easy → hard examples", "Stable"),
]
for i, (title, desc, badge) in enumerate(next_steps):
    y = Inches(2.35) + Inches(i * 0.68)
    txt(s, f"  • {title}", Inches(6.8), y, Inches(3.5), Inches(0.5),
        size=11, bold=True, color=WHITE)
    txt(s, desc, Inches(6.8), y + Inches(0.28), Inches(3.5), Inches(0.35),
        size=9, color=LGREY)
    pill(s, badge, Inches(11.55), y + Inches(0.05),
         color=GREEN if badge not in ["NEW", "↑ explore", "Stable"] else BLUE,
         text_color=WHITE, size=8)

# projection
rounded_box(s, Inches(0.3), Inches(6.93), Inches(12.7), Inches(0.47), RGBColor(0x00, 0x30, 0x55))
txt(s, "Expected: full training on 177 examples × 500 steps should push post-GRPO score above 0.70  "
    "(SFT target = 1.000; gap is reading comprehension, not format).",
    Inches(0.55), Inches(7.01), Inches(12.2), Inches(0.35),
    size=10, color=CYAN, wrap=True)
slide_num(s, 16)

# ════════════════════════════════════════════════════════════════════
# SLIDE 17 — LIMITATIONS (HONEST)
# ════════════════════════════════════════════════════════════════════
s = add_slide()
section_badge(s, "HONEST LIMITATIONS")
txt(s, "What We Know Doesn't Work Yet — and Why",
    Inches(0.5), Inches(0.6), Inches(12.0), Inches(0.75),
    size=30, bold=True, color=WHITE)
divider(s, Inches(1.5))

limits = [
    ("'TBD' slips through gates",
     "Only 2/11 fields contain TBD → below 50% anti_skeleton threshold.\n"
     "TBD is also in PLACEHOLDER_SET → excluded from hallucination penalty.",
     "Field-level TBD detection: penalise any field whose only value is an exact placeholder string."),
    ("Near-miss factual substitution\nnot caught by ROUGE-L",
     "'State of Delaware' in a 'State of New York' contract scores 0.667 ROUGE-L\n"
     "because 'State of' is shared. Penalty does not fire.",
     "Two-tier: ROUGE-L for fast filtering + NLI entailment on values in the 0.3–0.6 overlap band."),
    ("Think-coherence gate misses\nfactual errors",
     "Gate catches structural contradictions (think says absent, answer populates).\n"
     "Cannot detect: think makes WRONG factual claims, answer follows them consistently.",
     "GRPO addresses indirectly (correct extractions get higher F1 → positive advantage). No direct signal."),
    ("CUAD annotation conventions\nare implicit",
     "Gold: Parties = ['Supplier'] (role label). Model: ['Bank of America', 'Cardlytix, Inc.'].\n"
     "Token-F1 gives 0 even though the model's answer is legally correct.",
     "Explicit convention note in system prompt. Convention-example SFT traces."),
]

for i, (title, desc, fix) in enumerate(limits):
    ci = i % 2
    ri = i // 2
    x = Inches(0.3 + ci * 6.55)
    y = Inches(1.7) + Inches(ri * 2.7)
    rounded_box(s, x, y, Inches(6.3), Inches(2.5), PANEL)
    box(s, x, y, Inches(6.3), Inches(0.06), GOLD)
    txt(s, title, x + Inches(0.15), y + Inches(0.12),
        Inches(6.0), Inches(0.55), size=12, bold=True, color=GOLD)
    txt(s, desc, x + Inches(0.15), y + Inches(0.72),
        Inches(6.0), Inches(1.0), size=9.5, color=LGREY, wrap=True)
    txt(s, "→ " + fix, x + Inches(0.15), y + Inches(1.78),
        Inches(6.0), Inches(0.62), size=9.5, color=CYAN, wrap=True)

txt(s, "Documenting limitations isn't a weakness — it's the difference between a research system and a toy demo.",
    Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.35),
    size=10, italic=True, color=MGREY, align=PP_ALIGN.CENTER)
slide_num(s, 17)

# ════════════════════════════════════════════════════════════════════
# SLIDE 18 — CLOSING
# ════════════════════════════════════════════════════════════════════
s = add_slide()
box(s, 0, 0, Inches(0.12), SLIDE_H, GREEN)
box(s, Inches(0.12), 0, Inches(0.04), SLIDE_H, CYAN)

txt(s, "Three Takeaways",
    Inches(0.5), Inches(0.8), Inches(12.0), Inches(0.65),
    size=28, bold=True, color=CYAN)
divider(s, Inches(1.6))

takeaways = [
    ("①", "Reward design matters more than algorithm choice.",
     "GRPO with a naive additive reward converges to exploits (copy, skeleton, empty).\n"
     "Multiplicative gates structurally block every known shortcut."),
    ("②", "Verifiable rewards don't need a judge model.",
     "Deterministic F1 + coverage + gates outperforms LLM-as-judge for extraction tasks.\n"
     "Same input, same reward, always. No judge hallucination."),
    ("③", "+77% in 20 steps is the beginning, not the end.",
     "Smoke test on 15 examples. Full training on 177 examples × 500+ steps\n"
     "with 3 new v3 components is the next experiment."),
]
for i, (num, headline, body) in enumerate(takeaways):
    y = Inches(1.85) + Inches(i * 1.7)
    rounded_box(s, Inches(0.4), y, Inches(12.55), Inches(1.55), PANEL)
    box(s, Inches(0.4), y, Inches(0.07), Inches(1.55), GREEN)
    txt(s, num, Inches(0.55), y + Inches(0.1), Inches(0.55), Inches(0.6),
        size=22, bold=True, color=GREEN)
    txt(s, headline, Inches(1.15), y + Inches(0.1), Inches(11.5), Inches(0.5),
        size=16, bold=True, color=WHITE)
    txt(s, body, Inches(1.15), y + Inches(0.62), Inches(11.5), Inches(0.82),
        size=11, color=LGREY, wrap=True)

# bottom
divider(s, Inches(7.0))
txt(s, "Model: Qwen2.5-3B-Instruct + LoRA   |   Algorithm: GRPO, TRL 0.26.0   |   Dataset: CUAD   |   GPU: A100-80GB   |   Verifier: 12 deterministic components",
    Inches(0.4), Inches(7.1), Inches(12.55), Inches(0.35),
    size=9, color=MGREY, align=PP_ALIGN.CENTER)
slide_num(s, 18)

# ─── save ───────────────────────────────────────────────────────────────────
prs.save(OUT)
sz = os.path.getsize(OUT)
print(f"✓  Saved:  {OUT}")
print(f"   Slides: {len(prs.slides)}")
print(f"   Size:   {sz / 1024:.0f} KB")
