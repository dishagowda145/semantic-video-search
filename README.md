# Semantic video search

## Run
    python -m pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

## Design
- CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), pretrained.
- 1 frame per second: a simple baseline; events shorter than 1 s can be missed.
- Frames are padded to a square so CLIP's center crop keeps the frame edges.
- Score: cosine similarity between text and frame embeddings (not a probability).
- Stage 1 always returns FOUND. Event order is not modelled.

## Results
- Model revision: `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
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

# Stage 2: small objects and interactions
Current `main.py` scores each frame by its best of 5 views (full + four 60% corner crops).
Test: `python -m unittest test_main`. Prediction written beforehand: PREDICTION.md.
Frozen baseline results: results/baseline. After the change: results/tiles.

| Cost (4 videos, 240 frames, CPU) | Baseline | Crops |
|---|---|---|
| Indexing time | 130.0 s | 412.5 s |
| Index size | 6.23 MB | 8.20 MB |
| Warm query latency | 105.1 ms | 111.6 ms |

Judgements below come from the top-1 contact sheets; fine details may not be visible there.

| Query | Baseline | Crops |
|---|---|---|
| Q01 waiting room | wrong (gym) | wrong (corridor) |
| Q02 bus | correct | correct |
| Q03 cyclist | looks correct | looks correct |
| Q04 pink bench | wrong (gym) | wrong (gym) |
| Q05 pedestrian after bus | uncertain | wrong (bus in foreground) |
| Q06 backpack on bench | wrong (gym) | right scene, backpack unverified |
| Q07 hydrant | unverified | unverified |
| Q08 dispensers | likely correct | likely correct |
| Q09 snack packets | likely correct | likely correct |
| Q10 red top | looks correct | looks correct |
| Q11 bending over bag | unverified | unverified |
| Q12 reaching for drinks | wrong (nobody at table) | wrong (nobody at table) |
| Q13 getting up, snack table | wrong (gym) | right scene, action unverified |

## Finding
Prediction failed: Q04 still returns the gym. Adding the two new videos broke Q01 and Q04,
which were correct on two videos, and crops did not recover them. Q06 and Q13 moved to
a more plausible scene, while Q05 got worse. Possible cause of the failures (untested):
large scene features such as the gym's red bleachers outweigh small details, and taking the
maximum over crops also gives distractors more chances to score high.

## Agent log (Stage 2)
- Instruction: add crop-based scoring to help with small objects.
- Check I ran: same 13 queries before and after, plus two unit tests.
- Decision: keep crops as an experiment with mixed results; report the regression.
