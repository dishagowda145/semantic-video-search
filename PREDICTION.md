# Stage 2 prediction (written before running the change)

Miss: Q04 (person on a pink/red bench near a window). Stage 1 returned V1 at 10 s.
With four videos the same code returns V3 (gym) at 4 s.

Hypothesis: the person and pink bench are very small after resizing to 224 px, so the
gym's large red bleachers and windows win on overall appearance.

Change: score each frame by the best of 5 views (full frame + 4 corner crops).

Prediction: Q04 returns to V1. Risk: crops of the red bleachers also score higher and
Q04 stays wrong. Cost: about 5x more image embeddings and indexing time.
