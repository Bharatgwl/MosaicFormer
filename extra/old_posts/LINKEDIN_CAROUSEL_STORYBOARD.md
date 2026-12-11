# LinkedIn Carousel Storyboard: MosaicFormer

## Slide 1: Title

**MosaicFormer**

A student research prototype for compressed memory in small language models.

Visual: clean architecture diagram or model name with two paths: local context and memory.

## Slide 2: The Problem

Transformers are powerful, but full attention becomes expensive as context grows.

Simple idea:

Every token looking at every previous token can become costly.

Visual: many arrows between tokens, then a warning label: "expensive long context".

## Slide 3: The Idea

MosaicFormer splits context into two views:

- nearby text stays detailed
- older text becomes compressed memory

Visual: recent tokens as clear blocks, older tokens squeezed into small memory blocks.

## Slide 4: Local Attention

Local attention handles nearby words.

Why?

Nearby words usually matter most for grammar, phrase meaning, and next-token prediction.

Visual: one token looking only at a small nearby window.

## Slide 5: Compressed Memory

Compressed memory stores older context in a smaller form.

Simple explanation:

Instead of keeping every old word separately, the model keeps a compact summary.

Visual: long old sequence flowing into a few memory tokens.

## Slide 6: Gated Fusion

Gated fusion decides how much to trust:

- local attention
- compressed memory

Simple explanation:

It is like a control knob that blends recent details with older memory.

Visual: two paths entering a small gate/slider, then one output path.

## Slide 7: Fair Comparison

I compared MosaicFormer with a parameter-matched GPT baseline.

Both models are around 14M parameters.

Why this matters:

The result should not just come from one model being larger.

Visual: balance scale with "GPT baseline" and "MosaicFormer".

## Slide 8: Early Result

Early WikiText-103 comparable-step check:

```text
GPT baseline val loss: 4.4017
MosaicFormer val loss: around 4.34-4.35
```

MosaicFormer resumed up to 112k steps:

```text
Final 100-batch val loss: 4.3948
Perplexity: 81.03
```

Visual: simple line chart or side-by-side numbers.

## Slide 9: Honest Limitation

MosaicFormer is not proven state of the art.

Current limitation:

- it is slower than the GPT baseline
- results need multiple seeds
- memory tests need to be harder
- implementation needs optimization

Visual: checklist titled "Still To Prove".

## Slide 10: What I Learned

This project taught me:

- attention internals
- causal masking
- memory compression
- checkpoint training
- fair baselines
- honest research reporting

Visual: learning roadmap or notebook-to-experiment flow.

## Slide 11: Next Steps

Next, I plan to:

- generate training curves
- run harder recall tests
- repeat experiments
- optimize speed
- prepare a technical report

Visual: roadmap with 5 milestones.

## Slide 12: Closing

This started as a learning project.

Now it is becoming my first serious research-style experiment.

Visual: MosaicFormer diagram faded in background, with "early prototype, honest experiments".

## Design Notes

- Keep each slide simple: one idea per slide.
- Use dark text on light background for readability.
- Use your MosaicFormer architecture diagram as the main visual asset.
- Use charts only where they make the result easier to understand.
- Do not include full code, checkpoint links, or private repository links.
- Say "student research prototype", not "state of the art".
