# Semantic video search

## Run
    python -m pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

## Design
- CLIP ViT-B/32 (openai/clip-vit-base-patch32), pretrained.
- 1 frame per second: a simple baseline; events shorter than 1 s can be missed.
- Frames are padded to a square so CLIP's center crop keeps the frame edges.
- Score: cosine similarity between text and frame embeddings (not a probability).
- Stage 1 always returns FOUND. Event order is not modelled.

## Results
- Model revision: 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
- Device: CPU
- Frames processed: 120
- Index size: 3.32 MB (embeddings, thumbnails, metadata)
- Indexing time: 64.6 s
- Warm query latency: 84.3 ms mean over 5 queries

Visual check of the contact sheet: Q01-Q04 look correct. Q05 is uncertain.

## Weak or surprising result
Q05 returned V2 at 49 s. A single frame cannot show walking direction or that
the bus and bicycle are gone for good.

Test: "a pedestrian walking left after the bus is gone" and "a pedestrian walking
right before the bus arrives" both returned V2 at 49 s (scores 0.2514 and 0.2571;
the second is higher).

Explanation: frames are scored independently, so direction and event order are not
modelled; the match is probably driven by a visible pedestrian. Next test: compare
neighbouring frames to measure direction, and apply the "after" condition on timestamps.

## Agent log
- Instruction: build a CLIP baseline with separate index and search commands.
- Check I ran: two queries with opposite direction and order.
- Decision: keep the baseline for Stage 1 and record temporal reasoning as a known limitation.

## Credits
AI coding agent used: Claude. Footage: see CREDIT.txt.