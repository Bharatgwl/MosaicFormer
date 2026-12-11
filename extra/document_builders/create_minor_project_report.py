from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "MosaicFormer_Minor_Project_Report.docx"
ARCH = ROOT / "RESULT" / "mosaicformer_architecture_diagram.png"
CURVE = ROOT / "RESULT" / "training_curves_from_pasted_colab_log_after_warmup.png"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def add_para(doc, text, style=None, bold=False, italic=False, align=None, first=True):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.name = "Times New Roman"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        r.font.size = Pt(12)
    if align is not None:
        p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if first and text and style is None:
        p.paragraph_format.first_line_indent = Mm(10)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    r.font.size = Pt(14 if level == 1 else 12)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(item)
        r.font.name = "Times New Roman"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        r.font.size = Pt(12)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(10)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph()
    return table


def add_figure(doc, path, caption, width=5.9):
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(caption)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)


def page_break(doc):
    doc.add_page_break()


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(32)
    sec.bottom_margin = Mm(27)
    sec.left_margin = Mm(38)
    sec.right_margin = Mm(22)
    for style_name in ["Normal", "Body Text"]:
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = "Times New Roman"
            st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            st.font.size = Pt(12)
            st.paragraph_format.line_spacing = 1.5
            st.paragraph_format.space_after = Pt(6)
    add_page_number(sec.footer.paragraphs[0])

    # Front matter
    for _ in range(5):
        doc.add_paragraph()
    add_para(doc, "NIMS UNIVERSITY RAJASTHAN, JAIPUR", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "MINOR PROJECT REPORT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "ON", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "MOSAICFORMER", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "A Chunked Decoder-Only Transformer with Compressed Memory and Gated Fusion", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    for _ in range(4):
        doc.add_paragraph()
    add_para(doc, "Submitted by", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "Bharat Gusaiwal\nShri Kishan\nNeeraj Rawani\nChoudhary Renuka Ramkishor", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "B.Tech. Minor Project\nNIMS University Rajasthan, Jaipur\nDecember 2026", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    page_break(doc)

    add_para(doc, "MOSAICFORMER", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "A Chunked Decoder-Only Transformer with Compressed Memory and Gated Fusion", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "A minor project report submitted in partial fulfillment of the requirements for the B.Tech. degree", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    for _ in range(5):
        doc.add_paragraph()
    add_para(doc, "Project Team", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "Bharat Gusaiwal\nShri Kishan\nNeeraj Rawani\nChoudhary Renuka Ramkishor", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "Project Guide: ______________________________", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "Department: _________________________________", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    add_para(doc, "NIMS University Rajasthan, Jaipur\nDecember 2026", align=WD_ALIGN_PARAGRAPH.CENTER, first=False)
    page_break(doc)

    add_heading(doc, "CERTIFICATE", 1)
    add_para(doc, "This is to certify that the minor project report entitled “MosaicFormer: A Chunked Decoder-Only Transformer with Compressed Memory and Gated Fusion” has been prepared and submitted by Bharat Gusaiwal, Shri Kishan, Neeraj Rawani, and Choudhary Renuka Ramkishor in partial fulfillment of the requirements for the B.Tech. minor project at NIMS University Rajasthan, Jaipur.")
    add_para(doc, "The work described in this report was carried out by the project team under the guidance of the undersigned. The report has been reviewed for its technical content and presentation.")
    for _ in range(6):
        doc.add_paragraph()
    add_para(doc, "Project Guide: ______________________________", first=False)
    add_para(doc, "Signature: __________________________________", first=False)
    add_para(doc, "Date: ______________________________________", first=False)
    page_break(doc)

    add_heading(doc, "DECLARATION", 1)
    add_para(doc, "We declare that this minor project report is our own academic work and has been prepared for the external demonstration and viva of the B.Tech. minor project. The report describes a research prototype implemented in PyTorch. Any external concepts, software libraries, datasets, or prior research used in the project have been acknowledged in the references.")
    add_para(doc, "The experimental results reported here are preliminary results from controlled small-model experiments. They are presented with their limitations and are not claimed to establish a general improvement over all language models.")
    for _ in range(5):
        doc.add_paragraph()
    add_para(doc, "Bharat Gusaiwal ____________________", first=False)
    add_para(doc, "Shri Kishan _________________________", first=False)
    add_para(doc, "Neeraj Rawani _______________________", first=False)
    add_para(doc, "Choudhary Renuka Ramkishor __________", first=False)
    page_break(doc)

    add_heading(doc, "ACKNOWLEDGEMENT", 1)
    add_para(doc, "We express our sincere gratitude to our project guide and faculty members for their guidance, feedback, and support during the development of this minor project. Their suggestions helped us move from an initial idea to a working implementation with measurable experiments.")
    add_para(doc, "We also thank NIMS University Rajasthan, Jaipur, for providing the academic environment in which we could study deep learning, language-model architectures, and experimental evaluation. We are grateful to the open-source PyTorch and tiktoken communities and to the authors of the research papers cited in this report.")
    add_para(doc, "Finally, we thank our families and friends for their encouragement while we learned the implementation details, debugged training runs, and continued experiments across local and Google Colab environments.")
    page_break(doc)

    add_heading(doc, "ABSTRACT", 1)
    add_para(doc, "MosaicFormer is a student research prototype that investigates a memory-compressed alternative to full causal self-attention for small decoder-only language models. The model reads a sequence in fixed-size chunks. Inside each chunk, local causal attention allows a token to use nearby preceding tokens. After a chunk is processed, a learned compressor converts the chunk representation into a small set of memory vectors. Later chunks use memory cross-attention to retrieve information from recent earlier chunks. A feature-wise gated fusion module then learns how much to trust local context and compressed memory for each token and feature.")
    add_para(doc, "The implementation was developed in PyTorch from first principles and includes a parameter-matched GPT-style baseline, ablations, lazy data slicing, token caching, automatic mixed precision, timestamped result files, training curves, and checkpoint support. Preliminary WikiText-103 runs show that the full MosaicFormer reached validation perplexity 378.34 compared with 399.38 for the parameter-matched baseline in one short 2,000-batch comparison. In a separate synthetic needle-recall experiment, both models reached 100% accuracy after extended training. These results are encouraging but preliminary: the MosaicFormer run used more computation and the experiments require multiple seeds, longer matched training, and stronger baselines before any general efficiency claim can be made.")
    add_para(doc, "Keywords: decoder-only transformer, local attention, memory compression, cross-attention, gated fusion, language modelling, PyTorch, efficient attention")
    page_break(doc)

    add_heading(doc, "TABLE OF CONTENTS", 1)
    toc = [
        "Certificate", "Declaration", "Acknowledgement", "Abstract", "List of Tables", "List of Figures", "Abbreviations and Nomenclature",
        "Chapter 1  Introduction", "Chapter 2  Background and Literature Survey", "Chapter 3  Problem Definition and Objectives",
        "Chapter 4  System Architecture and Design", "Chapter 5  Implementation Methodology", "Chapter 6  Experimental Setup",
        "Chapter 7  Results and Discussion", "Chapter 8  Limitations and Future Work", "Conclusion", "References", "Appendices"
    ]
    for i, item in enumerate(toc, 1):
        add_para(doc, f"{i}. {item}", first=False)
    page_break(doc)

    add_heading(doc, "LIST OF TABLES", 1)
    for item in [
        "Table 1. Project objectives", "Table 2. Comparison of attention strategies", "Table 3. Model configuration", "Table 4. Software and hardware environment",
        "Table 5. Experimental modes", "Table 6. Preliminary WikiText-103 comparison", "Table 7. Synthetic needle-recall results", "Table 8. Risks and mitigations"
    ]:
        add_para(doc, item, first=False)
    page_break(doc)

    add_heading(doc, "LIST OF FIGURES", 1)
    for item in [
        "Figure 1. High-level MosaicFormer architecture", "Figure 2. Chunk processing and memory flow", "Figure 3. One MosaicFormer block", "Figure 4. Training and evaluation pipeline", "Figure 5. Preliminary training curves"
    ]:
        add_para(doc, item, first=False)
    page_break(doc)

    add_heading(doc, "LIST OF SYMBOLS, ABBREVIATIONS AND NOMENCLATURE", 1)
    add_table(doc, ["Term", "Meaning"], [
        ["LLM", "Large Language Model"], ["GPT", "Generative Pre-trained Transformer"], ["BPE", "Byte Pair Encoding"],
        ["LM", "Language Model"], ["VRAM", "Video Random Access Memory"], ["GPU", "Graphics Processing Unit"],
        ["AMP", "Automatic Mixed Precision"], ["PPL", "Perplexity"], ["D", "Embedding dimension"],
        ["T", "Sequence length"], ["w", "Local attention window size"], ["M", "Number of memory tokens"],
        ["B", "Batch size"], ["Q, K, V", "Query, Key, and Value representations"]
    ])
    page_break(doc)

    # Chapter 1
    add_heading(doc, "CHAPTER 1  INTRODUCTION", 1)
    add_heading(doc, "1.1 Context", 2)
    add_para(doc, "Transformer language models predict the next token from the tokens that came before it. Their success comes largely from self-attention, which lets every token compare itself with other tokens in the sequence. In a standard causal transformer, a sequence of length T creates an attention score matrix with approximately T² entries. This is manageable for short sequences but becomes expensive as context length grows.")
    add_para(doc, "For students and small research teams, the limiting resource is often not the ability to write a model but the ability to train and evaluate it on available hardware. A consumer GPU can support useful experiments, but full attention, large batches, and long contexts compete for memory. The project therefore focuses on an architecture that keeps detailed attention local while carrying a compact summary of earlier chunks.")
    add_heading(doc, "1.2 Motivation", 2)
    add_para(doc, "The motivation for MosaicFormer is educational and experimental. We wanted to understand how an LLM can retain information beyond a local window, and we wanted each proposed improvement to be visible in code and measurable in an ablation. The model combines three ideas: local causal attention for nearby detail, compressed memory for earlier chunks, and gated fusion for deciding how to combine the two sources.")
    add_heading(doc, "1.3 Scope", 2)
    add_para(doc, "The project is a small decoder-only language-model prototype. It is not a pretrained foundation model and it is not intended to compete with production-scale LLMs. The scope is the design, implementation, and controlled evaluation of the memory mechanism. The code includes a baseline GPT-style transformer so that changes can be compared under similar parameter budgets.")
    add_heading(doc, "1.4 Contributions", 2)
    add_bullets(doc, [
        "A chunked decoder-only transformer with per-layer compressed memory.",
        "A learned memory compressor that produces a fixed number of summary vectors.",
        "Memory cross-attention and feature-wise gated fusion.",
        "A parameter-matched GPT-style baseline and ablation configurations.",
        "A reproducible training runner with token caching, AMP, results, plots, and checkpoints.",
        "A beginner-readable architecture explanation and a set of preliminary experiments."
    ])
    page_break(doc)

    # Chapter 2
    add_heading(doc, "CHAPTER 2  BACKGROUND AND LITERATURE SURVEY", 1)
    add_heading(doc, "2.1 Language modelling", 2)
    add_para(doc, "An autoregressive language model estimates the probability of a token given the tokens before it. During training, the input sequence is shifted by one position so that the model learns to predict the next token. Cross-entropy loss measures how much probability the model assigned to the correct next token. Perplexity is the exponential of the average loss and can be interpreted as an approximate measure of how uncertain the model is.")
    add_heading(doc, "2.2 Transformer blocks", 2)
    add_para(doc, "A transformer block normally contains self-attention, a feed-forward network, residual connections, and layer normalization. The residual path helps information and gradients move through the network. The feed-forward network applies a learned nonlinear transformation independently at each position. MosaicFormer keeps this familiar block structure and changes how attention obtains context across chunks.")
    add_heading(doc, "2.3 Causal attention", 2)
    add_para(doc, "Causal attention prevents a token from reading future tokens. A lower-triangular mask is used so that position i can attend only to positions j less than or equal to i. MosaicFormer applies a local version of this rule: a token also has a finite window, so it attends only to nearby earlier positions. This reduces the detailed attention work within each chunk.")
    add_heading(doc, "2.4 Related directions", 2)
    add_para(doc, "Transformer-XL introduced recurrence between segments by carrying hidden states from previous segments. Compressive Transformer explored compressing older memories. Longformer and related sparse-attention models restrict attention patterns to reduce cost. These works motivate the general direction of combining local detail with a representation of earlier context. MosaicFormer is a small educational implementation inspired by this family of ideas; it does not claim to reproduce any of those systems exactly.")
    add_heading(doc, "2.5 Comparison of strategies", 2)
    add_table(doc, ["Strategy", "Nearby detail", "Earlier context", "Main cost"], [
        ["Full causal attention", "Strong", "Direct", "Quadratic in sequence length"],
        ["Local causal attention", "Strong within window", "Limited", "Linear in local window"],
        ["Local plus compressed memory", "Strong within chunk", "Summary-based", "Extra memory modules"],
        ["MosaicFormer", "Local branch", "Per-layer learned summaries", "More operations per chunk"]
    ])
    page_break(doc)

    # Chapter 3
    add_heading(doc, "CHAPTER 3  PROBLEM DEFINITION AND OBJECTIVES", 1)
    add_heading(doc, "3.1 Problem definition", 2)
    add_para(doc, "The project addresses the following problem: how can a small decoder-only language model access useful information from earlier chunks while keeping the detailed attention computation local? A good solution should preserve causal correctness, expose a controllable memory budget, remain trainable on modest hardware, and be comparable with a baseline of similar size.")
    add_heading(doc, "3.2 Objectives", 2)
    add_table(doc, ["No.", "Objective", "Success indicator"], [
        [1, "Implement local causal attention", "No future-token leakage and correct masking"],
        [2, "Compress chunk representations", "Fixed-shape learned memory vectors"],
        [3, "Retrieve prior memory", "Cross-attention over recent summaries"],
        [4, "Fuse local and memory context", "Learned gate and ablation without gate"],
        [5, "Build a fair baseline", "Parameter-matched GPT configuration"],
        [6, "Measure performance", "Loss, perplexity, time, memory, recall"],
        [7, "Support reproducibility", "Timestamped results, plots, checkpoints"]
    ])
    add_heading(doc, "3.3 Research questions", 2)
    add_para(doc, "RQ1: Can a learned compressed memory help a small language model use information from earlier chunks? RQ2: Does gated fusion behave differently from a fixed average of local and memory context? RQ3: What are the computation and memory costs of adding the memory path? RQ4: Does the behaviour generalise beyond a synthetic recall task and a short training run?")
    add_heading(doc, "3.4 Success criteria and limits", 2)
    add_para(doc, "The prototype is successful if it runs end-to-end, passes causal and shape checks, produces comparable baseline results, and makes the memory pathway measurable. A lower validation loss in one run is evidence for a hypothesis, not proof of a universal improvement. Stronger conclusions require multiple random seeds, matched training tokens, longer runs, and additional baselines.")
    page_break(doc)

    # Chapter 4
    add_heading(doc, "CHAPTER 4  SYSTEM ARCHITECTURE AND DESIGN", 1)
    add_heading(doc, "4.1 High-level design", 2)
    add_para(doc, "MosaicFormer is decoder-only. The input token IDs are embedded, positional embeddings are added, and the sequence is divided into chunks. The model processes chunks from left to right. Each transformer layer has its own memory bank. This is important: memory produced by layer 1 is used by layer 1 in later chunks, and so on; the banks are not one shared tensor for the entire model.")
    add_figure(doc, ARCH, "Figure 1. High-level MosaicFormer architecture.")
    add_heading(doc, "4.2 Chunk processing", 2)
    add_para(doc, "For each chunk, the model loops over layers. A layer receives the current chunk representation and the recent compressed summaries from the same layer. The local attention branch reads the current chunk with a causal local mask. If memory is available, the memory branch reads the summaries through cross-attention. The two outputs are fused, passed through the residual and feed-forward parts of the block, and then compressed to create a new summary for that layer.")
    add_heading(doc, "4.3 Memory lifetime", 2)
    add_para(doc, "The memory bank is created fresh for each forward pass. It is temporary computation state, not a persistent model parameter and not an inference key-value cache. Only the most recent max_memory_chunks entries are read, which bounds the number of summaries available to later chunks. The current implementation keeps the memory tensors connected to the computation graph during training so gradients can flow through the memory path.")
    add_heading(doc, "4.4 One block", 2)
    add_para(doc, "The block uses pre-normalization. First, norm1 is applied before local attention. If memory is enabled and available, norm2 is used before memory cross-attention. The attention outputs are combined and added to the incoming representation. Then norm3 and a feed-forward network produce the second residual update. Finally, the resulting block output is sent to the compressor when memory is enabled.")
    page_break(doc)

    add_heading(doc, "4.5 Memory compressor", 2)
    add_para(doc, "The compressor contains a small set of learned memory queries. These queries attend to all positions in the current chunk output and produce a fixed number of memory tokens. The memory tokens are learned summaries; they are not selected words copied from the text. If a chunk has T positions and the model uses M memory tokens, the compressor changes a [B, T, D] representation into [B, M, D].")
    add_heading(doc, "4.6 Memory cross-attention", 2)
    add_para(doc, "The memory branch forms a query from the current chunk and forms keys and values from the concatenated recent memory summaries. It computes scaled dot-product attention over those summaries. In the current code this module is a single attention operation; it is separate from the multi-head local attention module.")
    add_heading(doc, "4.7 Gated fusion", 2)
    add_para(doc, "Gated fusion computes a gate from the local context and memory context. A sigmoid keeps the gate between zero and one. The output is gate times local context plus one minus gate times memory context. The gate is feature-wise and token-wise, so different positions and features can make different choices. The no-gate ablation uses a fixed average of the two contexts, while the local-only ablation removes the memory pathway.")
    add_heading(doc, "4.8 Output head", 2)
    add_para(doc, "After all chunks are concatenated, a final layer normalization is applied and a bias-free linear projection produces vocabulary logits. Softmax is applied outside the model when probabilities are required for sampling or inspection. Training uses the logits directly with cross-entropy loss.")
    page_break(doc)

    # Chapter 5
    add_heading(doc, "CHAPTER 5  IMPLEMENTATION METHODOLOGY", 1)
    add_heading(doc, "5.1 Software structure", 2)
    add_para(doc, "The main implementation is divided into model, data, training, experiment, and plotting components. model.py contains the model modules. data.py provides token-window datasets and lazy slicing. train_utils.py contains the training loop, validation, checkpoint callbacks, and curve output. run_experiments.py parses command-line arguments, builds selected models, runs comparisons, saves CSV files, and optionally runs the synthetic recall experiment.")
    add_heading(doc, "5.2 Tokenization and data windows", 2)
    add_para(doc, "The project uses the GPT-2 byte-pair encoding tokenizer from tiktoken. Raw text is converted to token IDs, and examples are formed as fixed context windows. For a context length T, the input contains T tokens and the target is shifted by one token. A token cache can store the token IDs in a NumPy file so repeated experiments avoid repeating tokenization. This cache is a data cache; it is different from model memory and checkpoints.")
    add_heading(doc, "5.3 Training objective", 2)
    add_para(doc, "For each batch, the model produces logits for every input position. Cross-entropy compares each logit distribution with the next-token target. The optimizer updates the model parameters through backpropagation. Validation runs use no gradient updates. The runner reports validation loss and computes perplexity as exp(validation loss).")
    add_heading(doc, "5.4 Efficiency features", 2)
    add_bullets(doc, [
        "Lazy slicing avoids materialising every training window at once.",
        "A token cache avoids repeated tokenizer work between runs.",
        "AMP reduces the size of many intermediate GPU tensors.",
        "Checkpoint files store model and optimizer state for resuming interrupted runs.",
        "Timestamped CSV outputs keep separate experiment runs auditable.",
        "Training curves are saved as PNG and CSV outputs when a run finishes."
    ])
    add_heading(doc, "5.5 Checkpointing", 2)
    add_para(doc, "The checkpoint option is designed for long Google Colab runs. The runner periodically saves weights, optimizer state, configuration, progress counters, and tracked losses. A later command can resume from the latest checkpoint or from an explicit checkpoint path. A checkpoint preserves the learned state, but a resume should still be interpreted carefully because exact mid-batch reproducibility also depends on random-number, scaler, and data-order state.")
    page_break(doc)

    add_heading(doc, "5.6 Function flow", 2)
    add_table(doc, ["Order", "Function or module", "Role"], [
        [1, "Tokenizer and data loader", "Convert text to token windows"],
        [2, "MosaicFormerModel.forward", "Embed and split input into chunks"],
        [3, "MosaicTransformerBlock.forward", "Run local attention, memory, fusion, FFN"],
        [4, "MemoryCompressor.forward", "Create fixed-size summary tokens"],
        [5, "MemoryCrossAttention.forward", "Read prior summaries"],
        [6, "GatedFusion.forward", "Blend local and memory context"],
        [7, "Output projection", "Produce next-token logits"],
        [8, "train_model", "Backpropagate and record metrics"],
        [9, "run_experiments.main", "Compare models and save results"]
    ])
    add_heading(doc, "5.7 Baseline and ablations", 2)
    add_para(doc, "The baseline is a GPT-style decoder with the same tokenizer, context length, embedding width, layer count, and approximately matched parameter count. The MosaicFormer variants include local-only, memory without gating, and full memory with gated fusion. These configurations help separate the contribution of memory from the contribution of the gate.")
    add_heading(doc, "5.8 Testing strategy", 2)
    add_para(doc, "The project includes checks for causal masking, memory shapes, and local-only parameter construction. These tests address common failure modes: a future-token leak can make validation results look artificially good; a shape mismatch can silently change the intended memory flow; and an ablation that still constructs memory parameters is not a valid ablation.")
    page_break(doc)

    # Chapter 6
    add_heading(doc, "CHAPTER 6  EXPERIMENTAL SETUP", 1)
    add_heading(doc, "6.1 Model configuration", 2)
    add_table(doc, ["Parameter", "Value"], [
        ["Vocabulary size", "50,257"], ["Context length", "256"], ["Embedding dimension", "128"], ["Attention heads", "4"],
        ["Transformer layers", "4"], ["Chunk size", "64"], ["Local window", "64"], ["Memory tokens", "8"],
        ["Comparison", "Parameter-matched GPT-style baseline"]
    ])
    add_heading(doc, "6.2 Software and hardware", 2)
    add_table(doc, ["Category", "Configuration"], [
        ["Language", "Python"], ["Framework", "PyTorch"], ["Tokenizer", "tiktoken GPT-2 BPE"],
        ["Data tools", "NumPy, Pandas"], ["Visualisation", "Matplotlib"], ["Accelerator", "CUDA GPU when available"],
        ["Environments", "Local Windows environment and Google Colab"]
    ])
    add_heading(doc, "6.3 Experimental modes", 2)
    add_table(doc, ["Mode", "Purpose"], [
        ["Smoke", "Confirm the full pipeline runs"], ["Fast", "Short comparison for iteration"], ["Large", "Use more batches and a larger corpus"],
        ["Recall", "Test a synthetic long-range memory task"], ["Checkpoint", "Train for long periods and resume later"],
        ["Ablation", "Compare local-only, no-gate, and full variants"]
    ])
    add_heading(doc, "6.4 Evaluation measures", 2)
    add_para(doc, "Validation loss measures next-token prediction error on held-out windows. Perplexity is exp(loss), so lower values are better. Train time measures wall-clock duration for the run and depends on device and settings. Peak GPU memory is a practical hardware measure. Needle recall reports whether the model produces the target token in a synthetic task after a distractor sequence.")
    page_break(doc)

    add_heading(doc, "6.5 Fairness of comparison", 2)
    add_para(doc, "The baseline and MosaicFormer use matched vocabulary, context, embedding width, and layer count. The full model has a small parameter difference because the memory modules add trainable projections. The runner reports parameter counts so this difference is visible. Future experiments should match training tokens, optimizer settings, learning-rate schedules, batch sizes, evaluation windows, and random seeds across all conditions.")
    add_heading(doc, "6.6 Reproducibility", 2)
    add_para(doc, "Each experiment can save a CSV under RESULT with a unique timestamp. The token cache can be reused for the same dataset. A checkpoint directory can be stored on Google Drive so a Colab session can stop and later resume. The command-line interface exposes values such as epochs, maximum training batches, evaluation frequency, model selection, AMP, token-cache path, and checkpoint frequency.")
    add_heading(doc, "6.7 Synthetic needle recall", 2)
    add_para(doc, "The recall run creates a controlled task in which a key or target is placed earlier in a sequence and the model must recover it after intervening tokens. It is useful for checking whether the memory pathway can learn a specific long-range dependency. It is not the same as general language modelling and should not be used alone to claim broad superiority.")
    add_heading(doc, "6.8 Data and ethical considerations", 2)
    add_para(doc, "The project uses small educational text and WikiText-103 experiments for research and learning. The model is a prototype and has not been evaluated for harmful generation, bias, privacy, or deployment safety. Any future public release should include a model card, license information, dataset attribution, and a clear statement of limitations.")
    page_break(doc)

    # Chapter 7
    add_heading(doc, "CHAPTER 7  RESULTS AND DISCUSSION", 1)
    add_heading(doc, "7.1 Preliminary WikiText-103 comparison", 2)
    add_para(doc, "The following table records completed short runs supplied from the project experiments. The 2,000-batch run is the most informative of the listed short comparisons because both models received substantially more training than the smoke run. These results should be read as preliminary because they are from one seed and limited training budgets.")
    add_table(doc, ["Run", "Baseline PPL", "MosaicFormer PPL", "Observation"], [
        ["Smoke", "≈ 59,718", "≈ 59,718", "Too little training for a meaningful separation"],
        ["Fast", "1,391.16", "1,391.70", "Essentially tied at this budget"],
        ["2,000 batches", "399.38", "378.34", "MosaicFormer lower in this run"],
        ["TinyStories short run", "80.20", "74.58", "Lower MosaicFormer PPL, with higher cost"]
    ])
    add_heading(doc, "7.2 Interpretation", 2)
    add_para(doc, "The strongest short-run comparison shows a lower validation perplexity for MosaicFormer. That supports the hypothesis that compressed memory can be useful. The result does not yet show that the architecture is more efficient: the memory compressor, cross-attention, and gate add work. In the earlier project logs, MosaicFormer also took longer and used more GPU memory in some comparisons. The intended efficiency benefit is therefore a research question for longer-context and larger-scale measurements, not a conclusion established by these runs.")
    add_heading(doc, "7.3 Recall results", 2)
    add_table(doc, ["Model", "Final recall accuracy"], [["Baseline GPT parameter matched", "1.0000"], ["MosaicFormer full", "1.0000"]])
    add_para(doc, "After 50 recall epochs, both models reached 100% accuracy in the supplied run. MosaicFormer learned the task, but the result does not show an advantage over the baseline. Earlier shorter runs showed a small gap that disappeared with more training. This is a useful example of why conclusions should be based on matched, sufficiently trained evaluations.")
    page_break(doc)

    add_heading(doc, "7.4 Training curves", 2)
    add_figure(doc, CURVE, "Figure 5. Training curves reconstructed from the supplied Colab log.")
    add_para(doc, "The curve should be interpreted together with the run settings. A line that is lower at one step can reflect a different checkpoint, batch cap, learning-rate state, or evaluation interval. The project therefore stores the settings alongside result files and supports plotting from the recorded training log.")
    add_heading(doc, "7.5 Ablation logic", 2)
    add_para(doc, "The local-only model tests whether the chunked local attention is sufficient. The memory-no-gate model tests whether memory helps when the fusion rule is fixed. The full model tests whether a learned gate can improve the combination. If the full model is better than both ablations across repeated matched runs, the evidence for the gate becomes stronger. If it is not, the gate may be unnecessary or may need a different parameterisation or training schedule.")
    add_heading(doc, "7.6 Practical outcome", 2)
    add_para(doc, "The project achieved its main prototype objective: it can train a baseline and MosaicFormer, evaluate them, save results, run a synthetic memory test, generate plots, and resume long runs from checkpoints. The experiments also exposed a practical lesson: adding a memory mechanism does not automatically make training cheaper. The architecture must be tested at the context lengths and model sizes where reduced detailed attention can compensate for the additional memory computations.")
    page_break(doc)

    # Chapter 8
    add_heading(doc, "CHAPTER 8  LIMITATIONS AND FUTURE WORK", 1)
    add_heading(doc, "8.1 Current limitations", 2)
    add_bullets(doc, [
        "The model is small and trained for limited budgets compared with modern LLM research.",
        "Most reported comparisons use one random seed.",
        "The current memory is recomputed within each forward pass and is not a persistent generation cache.",
        "Memory summaries are retained in the training graph, which can increase memory use.",
        "The experiments do not yet include a strong established efficient-attention baseline.",
        "Synthetic recall is a narrow diagnostic and does not measure broad language quality.",
        "The reported runs do not establish a general speed or memory advantage."
    ])
    add_heading(doc, "8.2 Planned improvements", 2)
    add_bullets(doc, [
        "Run multiple seeds and report mean and standard deviation.",
        "Match training tokens and wall-clock budgets across models.",
        "Evaluate several context lengths and memory budgets.",
        "Add persistent inference caching if deployment generation is a target.",
        "Measure throughput, peak memory, and quality separately.",
        "Compare with a standard local-attention or recurrent-memory baseline.",
        "Use learning-rate warmup, decay, gradient clipping, and tuned batch accumulation.",
        "Evaluate on more natural long-range tasks and held-out text domains."
    ])
    add_heading(doc, "8.3 Risks and mitigations", 2)
    add_table(doc, ["Risk", "Possible effect", "Mitigation"], [
        ["Data leakage", "Artificially low validation loss", "Causal-mask tests and clean splits"],
        ["Unequal training", "Biased model comparison", "Match tokens, batches, and schedules"],
        ["Colab interruption", "Lost progress", "Drive checkpoints and timestamped results"],
        ["Memory growth", "Out-of-memory failure", "Limit recent chunks and profile memory"],
        ["Overclaiming", "Misleading conclusion", "Report uncertainty and limitations"]
    ])
    page_break(doc)

    add_heading(doc, "8.4 DETAILED ALGORITHM", 1)
    add_para(doc, "The forward pass begins by embedding the input token IDs and adding positional information. The resulting sequence is split into chunks. For each chunk, each transformer layer reads the recent memory summaries associated with that layer. The layer computes local causal attention over the chunk. When summaries exist, it computes memory cross-attention over those summaries and fuses the two contexts. The residual feed-forward update produces the layer output, which is compressed into the next memory entry. After the final layer, chunk outputs are concatenated and projected into vocabulary logits.")
    add_para(doc, "This order makes the causal direction explicit. A chunk can read summaries created by earlier chunks, but it cannot read a summary that would require future input. The first chunk has no previous memory and therefore takes the local-only branch for its attention update, while still producing a summary for the next chunk.")
    page_break(doc)

    add_heading(doc, "8.5 COMPUTATIONAL COMPLEXITY", 1)
    add_para(doc, "Full attention over a sequence of length T forms a dense T by T score matrix. With chunking, local attention operates inside a chunk and can be limited by a local window. The memory branch attends over a bounded number of compressed summaries rather than every earlier token. This changes the shape of the expensive interaction, but it does not guarantee lower total runtime because the compressor, cross-attention, and gate add additional operations.")
    add_para(doc, "The practical research question is therefore conditional: at what context length, chunk size, memory budget, and model width does the reduction in detailed past-token attention compensate for the added memory pathway? The current project provides the controls needed to measure that question, but the supplied runs do not cover enough scale points to answer it.")
    page_break(doc)

    add_heading(doc, "8.6 MEMORY SHAPES AND DATA FLOW", 1)
    add_table(doc, ["Object", "Typical shape", "Meaning"], [
        ["Input IDs", "[B, T]", "Token indices for one context window"],
        ["Chunk states", "[B, C, D]", "Current chunk representation"],
        ["Memory summary", "[B, M, D]", "Compressed representation of one chunk"],
        ["Memory bank", "list of [B, M, D]", "Recent summaries for one layer"],
        ["Logits", "[B, T, V]", "Next-token scores over vocabulary"],
        ["Gate", "[B, C, D]", "Feature-wise local versus memory weight"]
    ])
    add_para(doc, "Shape checks are important because the memory pathway uses a different sequence length from the local pathway. The current chunk length is C, while the number of memory positions is M. Cross-attention is the operation that maps a query sequence of length C to values indexed by the memory sequence of length M.")
    page_break(doc)

    add_heading(doc, "8.7 DEBUGGING AND FAILURE MODES", 1)
    add_bullets(doc, [
        "If validation loss is unexpectedly low at the beginning, inspect the causal mask for future-token leakage.",
        "If the first chunk fails with a memory error, verify that an empty memory list is handled as None.",
        "If GPU memory grows across chunks, inspect whether the memory bank retains the autograd graph and whether the recent-memory limit is applied.",
        "If local-only and full models have the same parameter count, verify that memory modules are not being constructed in the ablation.",
        "If a run resumes at the wrong location, compare checkpoint epoch, step, token count, model configuration, and optimizer state.",
        "If a curve is empty after an interruption, use the saved log or checkpoint metadata and plot the completed portion separately."
    ])
    page_break(doc)

    add_heading(doc, "8.8 REPRODUCIBILITY CHECKLIST", 1)
    add_bullets(doc, [
        "Record the exact data path and dataset version.",
        "Keep one token cache for a fixed tokenizer and data file.",
        "Record context length, chunk size, memory tokens, and maximum recent chunks.",
        "Use the same optimizer and learning-rate settings for matched comparisons.",
        "Set and record random seeds for model initialisation and data order.",
        "Save a unique timestamped CSV for every run.",
        "Keep checkpoint directories separate for baseline and MosaicFormer models.",
        "Report the number of training tokens, not only the number of epochs."
    ])
    page_break(doc)

    add_heading(doc, "8.9 VIVA EXPLANATION IN SIMPLE WORDS", 1)
    add_para(doc, "A simple way to explain MosaicFormer is to compare it with reading a long book. Full attention asks every word to look back at every earlier word. MosaicFormer reads one small section at a time. It pays close attention to the current section, then writes a short set of notes. Later sections can read those notes. The gate acts like a judge that decides whether the current section or the earlier notes are more useful for a particular prediction.")
    add_para(doc, "The important qualification is that a short note can lose detail. Compression is useful only when the notes preserve the information needed later. That is why the project measures both normal next-token prediction and a controlled recall task.")
    page_break(doc)

    add_heading(doc, "8.10 PROJECT SCHEDULE", 1)
    add_table(doc, ["Stage", "Work completed or planned"], [
        ["Study", "Learned tokenization, embeddings, attention, residual blocks, and language-model loss"],
        ["Design", "Defined local attention, compressed memory, cross-attention, and gated fusion"],
        ["Implementation", "Built PyTorch modules and a baseline GPT comparison"],
        ["Validation", "Added causal, shape, ablation, result, and recall checks"],
        ["Scale-up", "Ran WikiText-103 and Colab checkpoint experiments"],
        ["Submission", "Prepared report, presentation, model card, and documentation"]
    ])
    page_break(doc)

    add_heading(doc, "8.11 TEAM WORKFLOW", 1)
    add_para(doc, "The project was developed as a team effort with Bharat Gusaiwal coordinating the architecture implementation and experiment workflow. Shri Kishan, Neeraj Rawani, and Choudhary Renuka Ramkishor contributed to literature review, testing support, documentation, result review, and presentation preparation. The final responsibility descriptions should be confirmed by all team members and the project guide before printing.")
    add_para(doc, "For the external demonstration, the team can divide the explanation into four parts: motivation and problem, architecture and memory flow, implementation and experiments, and results with limitations. A consistent explanation is more useful than presenting the model as a finished production LLM.")
    page_break(doc)

    add_heading(doc, "8.12 RESPONSIBLE RELEASE", 1)
    add_para(doc, "Before publishing the code or model, the team should preserve the source history, retain the copyright notice, include the selected license, identify all contributors, and document the data sources and limitations. Public wording should describe MosaicFormer as a research prototype and should report the baseline, training budget, dataset, and evaluation method alongside any improvement.")
    add_para(doc, "A release should avoid implying that a small from-scratch model is equivalent to a pretrained GPT-2 checkpoint or a production LLM. The most defensible claim is that the project implements and evaluates a compressed-memory decoder architecture under controlled small-model conditions.")
    page_break(doc)

    add_heading(doc, "8.13 RESEARCH ROADMAP", 1)
    add_para(doc, "The next research milestone is a matrix of experiments over context length, chunk size, memory tokens, and recent-memory depth. Each point should compare the same model width and training tokens against the baseline, with at least three random seeds. The report should then separate three outcomes: language-model quality, training throughput, and peak memory.")
    add_para(doc, "A second milestone is inference. The current implementation rebuilds its temporary memory during each forward pass. A deployment-oriented version would need an explicit cache policy for generated tokens, careful cache invalidation, and a benchmark that measures tokens per second and memory growth during generation.")
    page_break(doc)

    add_heading(doc, "8.14 PARAMETER MATCHING", 1)
    add_para(doc, "Parameter matching is used to make the baseline comparison more informative. The baseline and MosaicFormer share the vocabulary, context length, embedding width, and number of layers. The memory modules introduce additional projections, so the runner reports exact parameter counts and constructs a parameter-matched GPT configuration. A future study can improve this further by matching both parameter count and activation memory under a fixed hardware budget.")
    page_break(doc)

    add_heading(doc, "8.15 WHY THE GATE MATTERS", 1)
    add_para(doc, "A fixed average assumes that local detail and compressed memory are equally useful at every position and feature. The gate removes that assumption. When the current chunk contains the needed information, the model can favour the local branch. When a prediction depends on an earlier chunk, it can increase the contribution of memory. This flexibility costs extra parameters and must therefore be justified by repeated ablation results.")
    page_break(doc)

    add_heading(doc, "8.16 VALIDATION OF CAUSALITY", 1)
    add_para(doc, "Causality is the central correctness condition for an autoregressive language model. A token must not use its target token or any later token while producing its prediction. The local attention mask enforces the condition within the chunk. The chunk order and memory-bank update enforce it across chunks because a memory entry is appended only after its chunk has been processed.")
    page_break(doc)

    add_heading(doc, "8.17 FINAL SUBMISSION CHECKLIST", 1)
    add_bullets(doc, [
        "Obtain the guide’s corrections and signature before the external viva.",
        "Confirm the department name, guide name, university wording, and academic year on the front pages.",
        "Replace any placeholder lines in the certificate and declaration.",
        "Update the table of contents and figure/table page numbers after final Word pagination.",
        "Print the final report on A4 paper with the required black binding.",
        "Carry the presentation, source code, result CSVs, plots, and one checkpoint demonstration."
    ])
    page_break(doc)

    add_heading(doc, "CONCLUSION", 1)
    add_para(doc, "MosaicFormer is a complete student research prototype for investigating compressed memory in a small decoder-only language model. Its architecture processes text in chunks, uses local causal attention for nearby context, compresses completed chunks into learned memory tokens, retrieves recent memory through cross-attention, and combines local and memory context with a learned gate.")
    add_para(doc, "The implementation includes the practical tools needed for an experimental project: a parameter-matched baseline, ablations, lazy data handling, token caching, AMP, checkpointing, timestamped results, plots, and a synthetic recall evaluation. The preliminary WikiText-103 comparison is promising, and the full model learned the synthetic recall task, but the evidence is not sufficient to claim a general efficiency improvement. The next stage is a stronger experimental study with repeated seeds, matched budgets, longer contexts, and more careful efficiency measurements.")
    add_para(doc, "The main achievement of this minor project is therefore both technical and methodological: it turns an idea about memory compression into a working architecture that can be inspected, tested, measured, and improved.")
    page_break(doc)

    add_heading(doc, "REFERENCES", 1)
    refs = [
        "[1] A. Vaswani et al., “Attention Is All You Need,” Advances in Neural Information Processing Systems, 2017.",
        "[2] A. Radford et al., “Improving Language Understanding by Generative Pre-Training,” OpenAI technical report, 2018.",
        "[3] Z. Dai et al., “Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context,” ACL, 2019.",
        "[4] M. Rae et al., “Compressive Transformers for Long-Range Sequence Modelling,” ICLR, 2020.",
        "[5] I. Beltagy, M. E. Peters, and A. Cohan, “Longformer: The Long-Document Transformer,” arXiv:2004.05150, 2020.",
        "[6] T. Wolf et al., “Transformers: State-of-the-Art Natural Language Processing,” EMNLP: System Demonstrations, 2020.",
        "[7] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” NeurIPS, 2019.",
        "[8] OpenAI, “tiktoken: Fast BPE Tokeniser for use with OpenAI’s Models,” software repository, accessed 2026.",
        "[9] H. Maronikolakis et al., “WikiText-103,” Salesforce Research dataset release, accessed 2026.",
        "[10] MosaicFormer project source code, model.py, data.py, train_utils.py, and run_experiments.py, Bharat Gusaiwal and project team, 2026."
    ]
    for ref in refs:
        add_para(doc, ref, first=False)
    page_break(doc)

    add_heading(doc, "APPENDIX A  EXPERIMENT COMMAND EXAMPLES", 1)
    add_para(doc, "The following examples illustrate the project runner. Paths may need to be adjusted for the local or Google Colab environment.", first=False)
    commands = [
        "python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 1 --max_train_batches 200 --models matched,full --amp",
        "python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 5 --max_train_batches 2000 --eval_iter 50 --models matched,full --amp --token_cache DATA/wikitext103_tokens.npy",
        "python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 5 --max_train_batches 5000 --save_checkpoint --checkpoint_dir CHECKPOINT --checkpoint_freq 1000 --models matched,full --amp",
        "python run_experiments.py --data_path DATA/wikitext103_train.txt --epochs 5 --run_recall --recall_epochs 50 --models matched,full --amp"
    ]
    for cmd in commands:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Mm(10)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(cmd)
        r.font.name = "Courier New"
        r.font.size = Pt(9)
    page_break(doc)

    add_heading(doc, "APPENDIX B  PROJECT TEAM RESPONSIBILITIES", 1)
    add_table(doc, ["Team member", "Suggested responsibility record"], [
        ["Bharat Gusaiwal", "Project idea, architecture design, PyTorch implementation, experiment runner, analysis, report and presentation coordination"],
        ["Shri Kishan", "Literature review, experiment support, documentation and viva preparation"],
        ["Neeraj Rawani", "Data preparation, testing support, result organisation and demonstration support"],
        ["Choudhary Renuka Ramkishor", "Presentation support, result review, documentation and demonstration support"]
    ])
    add_para(doc, "The responsibility descriptions should be reviewed by the team and faculty guide before final submission so they reflect the actual contribution of each student.")

    doc.core_properties.title = "MosaicFormer Minor Project Report"
    doc.core_properties.author = "Bharat Gusaiwal, Shri Kishan, Neeraj Rawani, Choudhary Renuka Ramkishor"
    doc.core_properties.subject = "B.Tech. Minor Project"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
