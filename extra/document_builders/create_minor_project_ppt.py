from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_THEME_COLOR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "MosaicFormer_Minor_Project_Presentation_Updated.pptx"
ARCH = ROOT / "RESULT" / "mosaicformer_architecture_diagram.png"
CURVE = ROOT / "RESULT" / "training_curves_from_pasted_colab_log_after_warmup.png"

NAVY = RGBColor(12, 23, 47)
BLUE = RGBColor(29, 78, 121)
CYAN = RGBColor(79, 201, 224)
WHITE = RGBColor(246, 248, 252)
MUTED = RGBColor(184, 198, 216)
GREEN = RGBColor(133, 214, 164)
YELLOW = RGBColor(245, 206, 104)
PURPLE = RGBColor(183, 153, 235)


def add_text(slide, text, x, y, w, h, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT, font="Arial"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def add_title(slide, kicker, title, subtitle=None):
    add_text(slide, kicker.upper(), 0.65, 0.28, 12.0, 0.25, 10, CYAN, True)
    add_text(slide, title, 0.65, 0.62, 12.0, 0.55, 26, WHITE, True)
    if subtitle:
        add_text(slide, subtitle, 0.65, 1.25, 12.0, 0.35, 13, MUTED)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.72), Inches(12.0), Inches(0.015))
    line.fill.solid(); line.fill.fore_color.rgb = BLUE; line.line.fill.background()


def add_footer(slide, n):
    add_text(slide, "MosaicFormer | B.Tech. Minor Project | NIMS University Rajasthan, Jaipur", 0.65, 7.12, 10.9, 0.18, 8.5, MUTED)
    add_text(slide, str(n), 12.25, 7.12, 0.45, 0.18, 8.5, MUTED, align=PP_ALIGN.RIGHT)


def setup(slide, n):
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = NAVY
    add_footer(slide, n)


def add_panel(slide, x, y, w, h, title, body, accent=CYAN, body_size=15):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor(20, 39, 72)
    shp.line.color.rgb = RGBColor(42, 76, 115)
    add_text(slide, title, x+0.18, y+0.15, w-0.36, 0.3, 15, accent, True)
    add_text(slide, body, x+0.18, y+0.55, w-0.36, h-0.7, body_size, WHITE)


def add_table(slide, headers, rows, x, y, w, h, font_size=12):
    table = slide.shapes.add_table(len(rows)+1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)).table
    widths = [w/len(headers)] * len(headers)
    for i, width in enumerate(widths): table.columns[i].width = Inches(width)
    for c, head in enumerate(headers):
        cell = table.cell(0, c); cell.text = head; cell.fill.solid(); cell.fill.fore_color.rgb = BLUE
    for r, row in enumerate(rows, 1):
        for c, val in enumerate(row):
            cell = table.cell(r, c); cell.text = str(val); cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(25, 47, 82) if r % 2 else RGBColor(21, 40, 70)
    for r in range(len(rows)+1):
        for c in range(len(headers)):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if c else PP_ALIGN.LEFT
                for run in p.runs:
                    run.font.name = "Arial"; run.font.size = Pt(font_size); run.font.color.rgb = WHITE; run.font.bold = r == 0
    return table


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

# 1 Cover
s = prs.slides.add_slide(blank); setup(s, 1)
add_text(s, "MINOR PROJECT EVALUATION", 0.75, 0.75, 6.5, 0.3, 12, CYAN, True)
add_text(s, "MosaicFormer", 0.75, 1.35, 7.0, 0.75, 38, WHITE, True)
add_text(s, "A chunked decoder-only Transformer with\ncompressed memory and gated fusion", 0.78, 2.25, 6.5, 1.0, 21, MUTED)
add_text(s, "Project team", 0.8, 4.25, 2.0, 0.25, 13, CYAN, True)
add_text(s, "Bharat Gusaiwal\nShri Kishan\nNeeraj Rawani\nChoudhary Renuka Ramkishor", 0.8, 4.6, 4.0, 1.25, 16, WHITE)
add_text(s, "B.Tech. Minor Project\nNIMS University Rajasthan, Jaipur\nDecember 2026", 8.25, 5.5, 4.0, 0.75, 14, MUTED, align=PP_ALIGN.RIGHT)
if ARCH.exists(): s.shapes.add_picture(str(ARCH), Inches(7.55), Inches(1.1), width=Inches(5.0), height=Inches(3.75))

# 2 Problem
s = prs.slides.add_slide(blank); setup(s, 2); add_title(s, "01 | Problem", "Long context is expensive for small-model experiments", "The project asks whether compressed earlier context can complement local attention.")
add_panel(s, 0.75, 2.15, 3.7, 3.6, "Standard causal attention", "Every token compares with earlier tokens.\n\nCompute and memory grow roughly with O(T²).\n\nThis becomes difficult on consumer GPUs when context length increases.", PURPLE, 16)
add_panel(s, 4.8, 2.15, 3.7, 3.6, "The design question", "Can we keep detailed attention local while carrying a compact, learned summary of earlier chunks?\n\nThe summary must remain causal and useful for next-token prediction.", CYAN, 16)
add_panel(s, 8.85, 2.15, 3.7, 3.6, "Target behaviour", "Local branch: nearby detail\nMemory branch: earlier chunks\nGate: learned balance\n\nMeasure quality and practical cost together.", GREEN, 16)

# 3 Objectives
s = prs.slides.add_slide(blank); setup(s, 3); add_title(s, "02 | Objectives", "Build, compare, and inspect every part of the idea", "The evaluation is designed around controlled components rather than one black-box result.")
items = ["Implement local causal attention", "Compress chunks into learned memory tokens", "Retrieve memory with cross-attention", "Blend local and memory context with a gate", "Train a parameter-matched GPT baseline", "Run ablations and synthetic recall", "Save results, curves, and checkpoints", "Document limitations for future research"]
for i, item in enumerate(items):
    x = 0.9 + (i % 2) * 6.1; y = 2.1 + (i // 2) * 1.05
    add_text(s, f"{i+1:02d}", x, y, 0.55, 0.35, 20, CYAN, True)
    add_text(s, item, x+0.7, y+0.02, 5.0, 0.5, 17, WHITE)

# 4 Literature
s = prs.slides.add_slide(blank); setup(s, 4); add_title(s, "03 | Literature survey", "MosaicFormer builds on established memory and sparse-attention ideas", "The project is an educational prototype inspired by prior work; it does not reproduce these systems exactly.")
add_panel(s, 0.75, 2.05, 2.85, 3.9, "Transformer", "Vaswani et al.\nSelf-attention and feed-forward blocks provide the base architecture.", CYAN, 15)
add_panel(s, 3.82, 2.05, 2.85, 3.9, "Transformer-XL", "Dai et al.\nCarries information between segments to extend usable context.", PURPLE, 15)
add_panel(s, 6.89, 2.05, 2.85, 3.9, "Compressive memory", "Rae et al.\nCompresses older representations so memory can cover longer histories.", GREEN, 15)
add_panel(s, 9.96, 2.05, 2.85, 3.9, "Sparse attention", "Longformer and related work\nRestricts attention patterns to reduce long-context cost.", YELLOW, 15)

# 5 Architecture
s = prs.slides.add_slide(blank); setup(s, 5); add_title(s, "04 | Architecture", "The current implementation is decoder-only and chunk based", "Each transformer layer owns a temporary memory bank during one forward pass.")
if ARCH.exists(): s.shapes.add_picture(str(ARCH), Inches(0.85), Inches(1.95), width=Inches(7.3), height=Inches(4.75))
add_panel(s, 8.45, 2.05, 3.95, 1.2, "Input", "Token + position embeddings, then chunking", CYAN, 14)
add_panel(s, 8.45, 3.45, 3.95, 1.2, "Per-layer memory", "Recent compressed summaries only", PURPLE, 14)
add_panel(s, 8.45, 4.85, 3.95, 1.2, "Output", "Final norm → linear logits; softmax is external", GREEN, 14)

# 6 Block flow
s = prs.slides.add_slide(blank); setup(s, 6); add_title(s, "05 | One MosaicFormer block", "Local detail and compressed history meet inside each layer", "Memory is written after the block’s residual attention and feed-forward updates.")
steps = [("Incoming chunk", CYAN), ("Local causal\nattention", PURPLE), ("Memory cross-\nattention", PURPLE), ("Gated fusion\nor fixed average", GREEN), ("Residual +\nfeed-forward", YELLOW), ("Compress to\nnew memory", CYAN)]
for i,(label,col) in enumerate(steps):
    x = 0.7 + i*2.05
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.0), Inches(1.65), Inches(1.2))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(24, 47, 83); sh.line.color.rgb = col
    add_text(s, label, x+0.08, 3.28, 1.5, 0.65, 14, WHITE, True, PP_ALIGN.CENTER)
    if i < len(steps)-1: add_text(s, "→", x+1.72, 3.35, 0.3, 0.3, 20, CYAN, True, PP_ALIGN.CENTER)
add_text(s, "If memory is disabled, the memory modules are not constructed. If no earlier summary exists, the first chunk uses only local attention but still produces a summary for later chunks.", 1.05, 5.1, 11.3, 0.65, 15, MUTED, align=PP_ALIGN.CENTER)

# 7 Implementation
s = prs.slides.add_slide(blank); setup(s, 7); add_title(s, "06 | Implementation", "From raw text to saved experiment", "The code is organised so data, model flow, training state, and evidence can be inspected separately.")
flow = [("Text", "tiktoken"), ("Token IDs", "cache / windows"), ("Model", "baseline or MosaicFormer"), ("Training", "loss + AMP"), ("Evaluation", "PPL + recall"), ("Evidence", "CSV + curves + checkpoint")]
for i,(a,b) in enumerate(flow):
    x = 0.7 + i*2.05
    add_text(s, a, x, 2.35, 1.6, 0.35, 18, CYAN, True, PP_ALIGN.CENTER)
    add_text(s, b, x, 2.85, 1.6, 0.55, 13, WHITE, align=PP_ALIGN.CENTER)
    if i < len(flow)-1: add_text(s, "→", x+1.65, 2.55, 0.35, 0.3, 20, MUTED, True, PP_ALIGN.CENTER)
add_panel(s, 0.9, 4.2, 3.6, 1.55, "Reproducibility", "Lazy slicing, token cache, timestamped result names", CYAN, 14)
add_panel(s, 4.85, 4.2, 3.6, 1.55, "Long runs", "Drive checkpoints for Colab interruption and resume", GREEN, 14)
add_panel(s, 8.8, 4.2, 3.6, 1.55, "Fair comparison", "Parameter-matched GPT and explicit ablations", YELLOW, 14)

# 8 Experiments
s = prs.slides.add_slide(blank); setup(s, 8); add_title(s, "07 | Experimental setup", "Preliminary study on small, controlled runs", "The strongest listed short comparison is the 2,000-batch WikiText-103 run.")
add_table(s, ["Setting", "Value"], [["Vocabulary", "50,257"], ["Context / chunk", "256 / 64"], ["Width / heads / layers", "128 / 4 / 4"], ["Memory tokens", "8"], ["Models", "Matched GPT, full MosaicFormer"], ["Metrics", "Loss, PPL, time, GPU memory, recall"]], 0.85, 2.0, 5.6, 3.9, 14)
add_panel(s, 7.0, 2.0, 5.35, 1.65, "What is controlled", "Tokenizer, context length, width, layer count, and approximate parameter budget.", CYAN, 16)
add_panel(s, 7.0, 3.9, 5.35, 1.65, "What still needs strengthening", "Multiple seeds, matched training tokens, longer contexts, and an established efficient-attention baseline.", YELLOW, 16)

# 9 Results
s = prs.slides.add_slide(blank); setup(s, 9); add_title(s, "08 | Preliminary results", "MosaicFormer was lower in the best listed short run", "This is evidence for further study, not a claim of general superiority.")
add_table(s, ["Run", "Baseline PPL", "MosaicFormer PPL"], [["Smoke", "≈59,718", "≈59,718"], ["Fast", "1,391.16", "1,391.70"], ["2,000 batches", "399.38", "378.34"], ["TinyStories short", "80.20", "74.58"]], 0.9, 2.0, 5.6, 3.0, 15)
if CURVE.exists(): s.shapes.add_picture(str(CURVE), Inches(7.0), Inches(2.05), width=Inches(5.25), height=Inches(3.55))
add_text(s, "Interpretation: memory can help quality in these runs, but the extra modules also add computation. Efficiency must be tested at longer contexts and larger matched workloads.", 1.0, 5.55, 11.2, 0.55, 15, MUTED, align=PP_ALIGN.CENTER)

# 10 Recall
s = prs.slides.add_slide(blank); setup(s, 10); add_title(s, "09 | Recall and limitations", "Both models learned the synthetic memory task", "Needle recall is a diagnostic for a controlled dependency, not a complete language-quality evaluation.")
add_table(s, ["Model", "Final recall accuracy"], [["Baseline GPT parameter matched", "1.0000"], ["MosaicFormer full", "1.0000"]], 2.25, 2.15, 8.85, 1.6, 17)
add_panel(s, 1.0, 4.35, 3.55, 1.35, "What it shows", "The MosaicFormer memory pathway can learn the task.", GREEN, 15)
add_panel(s, 4.9, 4.35, 3.55, 1.35, "What it does not show", "A general advantage over a trained GPT baseline.", YELLOW, 15)
add_panel(s, 8.8, 4.35, 3.55, 1.35, "Next test", "Natural long-range benchmarks and repeated seeds.", CYAN, 15)

# 11 Conclusion
s = prs.slides.add_slide(blank); setup(s, 11); add_title(s, "10 | Conclusion", "A working research prototype with an honest next step", "MosaicFormer turns compressed-memory ideas into inspectable PyTorch modules and measurable experiments.")
add_bullets = ["Decoder-only, chunked processing", "Local causal attention plus per-layer compressed memory", "Memory cross-attention and feature-wise gated fusion", "Parameter-matched GPT baseline and ablations", "Checkpointing and plots for long Colab runs", "Preliminary quality improvement, with higher cost in some runs"]
for i, line in enumerate(add_bullets):
    add_text(s, "✓", 1.0, 2.15+i*0.55, 0.35, 0.25, 18, GREEN, True)
    add_text(s, line, 1.45, 2.16+i*0.55, 10.5, 0.3, 17, WHITE)
add_text(s, "Next: repeated seeds, longer-context benchmarks, matched training budgets, and stronger baselines.", 1.0, 6.0, 11.2, 0.45, 16, CYAN, True, PP_ALIGN.CENTER)

# 12 Thank you
s = prs.slides.add_slide(blank); setup(s, 12)
add_text(s, "Thank you", 0.8, 1.55, 11.7, 0.8, 38, WHITE, True, PP_ALIGN.CENTER)
add_text(s, "Questions and discussion", 0.8, 2.55, 11.7, 0.45, 22, CYAN, True, PP_ALIGN.CENTER)
add_text(s, "MosaicFormer\nBharat Gusaiwal · Shri Kishan · Neeraj Rawani · Choudhary Renuka Ramkishor", 1.1, 4.2, 11.1, 0.8, 16, MUTED, align=PP_ALIGN.CENTER)

prs.core_properties.title = "MosaicFormer Minor Project Evaluation"
prs.core_properties.author = "Bharat Gusaiwal, Shri Kishan, Neeraj Rawani, Choudhary Renuka Ramkishor"
prs.core_properties.subject = "B.Tech. Minor Project Presentation"
prs.save(OUT)
print(OUT)
