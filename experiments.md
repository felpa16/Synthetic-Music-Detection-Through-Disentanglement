# Experiments

One section per training run or per discussion: what was run or proposed, why,
what came out, and what was concluded. Newest last.

Three files, three jobs. `CLAUDE.md` is what the project *is* — architecture and
research design. `timeline.md` is the day-to-day journal, including the
environment problems and the bugs. **This file is the register of experiments
and the logbook of the reasoning between them**: which runs exist, what each one
tested and what it settled, and also the arguments, proposals and corrections
that led from one run to the next, including ideas not yet run and the case for
and against them.

Two families of runs, all on a single g5.2xlarge (A10G 22 GiB). Sections 1–9
are phase-1 representation learning on SHS100K with MERT running online, judged
by held-out content retrieval. Sections 10–13 are detection: density models
trained on human SHS100K only and scored against the MoM generators, judged by
AUROC. Section 14 is a discussion with no run: what the probes imply for the
flow, and two proposals for changing its input. Section 15 designs the codec
controls for the flow. Section 16 runs the dilution diagnostic. Section 17
splits its common factor over works, recordings and windows. Section 18 checks
that the factor is a pure scale and scores a band-ratio pattern that cancels it.
Section 19 is a discussion: a compactness encoder before the flow. Section 20
listens to the tails of τ and tests a Gaussian fitted without them. Section
21 discusses a convolutional autoencoder, then tests a content-conditional
scale. Section 22 discusses the positive pairs, which often do
not share content, and an evaluation task for disentanglement. Section 23 conditions the
Gaussian on chroma. Section 24 fixes the MERT-only detector's protocol on val50
and scores it once on songs no earlier choice has seen. Section 25 designs
an evaluation of disentanglement on its own terms, apart from detection.

---

## Summary

| run | varies | budget | result | verdict |
|---|---|---|---|---|
| `lc-w25` | 25 % of works, no queue | 87,372 | val work mAP **0.188** @ 67.5k | learns, then memorises |
| `lc-w50`, `lc-w100` | 50 %, 100 % of works | — | **never run** | superseded before launch |
| `q-w25` | + queue 1000 | 87,372 | **0.030** — chance | collapsed |
| `qa-w25` | + queue 1000 + augment | 87,372 | **0.029** — chance | collapsed |
| `ctrl-w25` | no queue, current code | stopped @ 7.5k | 0.1395 @ 7.5k, rising | control passed |
| `q16-w25` | queue 16, no momentum | stopped @ 30k | **0.032** — chance | collapsed |
| `mq-w25` | queue 1000 + momentum encoder | 87,372 set | val work mAP **0.191** @ 37.5k | collapse fixed; same ceiling, reached 2× sooner |
| `mqa-w25` | queue 1000 + momentum + **augment** | 87,372 set | val work mAP **0.217** @ 55k | best at w25; augmentation worth +13.8 % over `mq-w25` |
| `mqa-w100` | 100 % of works, queue 3600 + momentum + augment, mixes unfrozen | 87,372 | val work mAP **0.224** @ 85k | **best encoder**; 4× the works bought +3.2 % mAP |

Detection runs (human = test50 unless noted, 300 songs per source, 4 × 20 s
windows, song score = min over windows):

| run | detector | pooled MoM AUROC | flagged @ 5 % FPR | verdict |
|---|---|---|---|---|
| `flow-mqa-w100` | conditional flow on `mqa-w100` latents, α = 1 | 0.637 (s\|c 0.703, Gaussian 0.733) | 21 % | p(content) below chance; Gaussian beats flow |
| `mert-flow-frozen` | unconditional flow on pooled MERT, mix fixed | **0.833** (Gaussian 0.829) | 46 % | disentanglement removed: +0.20 |
| `mert-flow-unfrozen` | same, 25 layer weights trained | **0.856** (Gaussian 0.849) | 51 % | **best detector so far** |
| unfrozen re-run, `--track-metrics` | same, scored every epoch | 0.821 on **val50** | 34 % | flow ≈ Gaussian; ~80 % of late gains are the mix |
| `mert-flow-unfrozen`, codec counterfactual | same flow; songs re-encoded through each generator's mp3 and YouTube's opus | 0.856 reproduced; shift AUROC **0.47–0.51** | human 4.3–5.3 % after a generator's mp3 | **the flow does not read the codec**; any extra ~128k pass nudges generators slightly toward human |
| `mert-probe-mp3-64k/*` | supervised linear probe per generator, both classes through `mp3:64k` | diagonal **1.000**; transfer 0.909–0.999 (mean 0.968) | diagonal 100 % | features separate every generator; codec ruled out; dataset confound open |
| dilution diagnostic, `mert-flow-unfrozen` | Δ and the Gaussian's window AUROC per generator, **val50** | Δ = 8.1–12.8; observed 0.73–0.87 against 0.87–1.00 predicted | — | information present; swamped by one common magnitude factor, not by the number of dimensions; projections refuted |
| variance levels, `mert-flow-unfrozen` | human variance of log ‖w‖² split by work / recording / window, **val50** | works 0.36, recordings 0.40, windows 0.25; position ≈ 0 | — | no level dominates; a content conditioner can remove ≤ ~1/3 of the factor (≈ +0.05 window AUROC at best) |
| band pattern, `mert-flow-unfrozen` | τ-free score on 8 log band-norm ratios; pure-scale check, **val50** | pattern **0.572** window, 0.579 song min (Gaussian 0.797, 0.814); band correlations 0.92–0.94 for PCs 257–1,024 against 0.93 predicted | 14 % (Gaussian 30 %) | the factor is a pure scale outside the top 128 PCs; the generators' gap is mostly the same scale, so the ratio cancels it too: **lever refuted** |
| τ-trimmed Gaussian, `mert-flow-unfrozen` | Gaussian refitted without the training windows or recordings of large τ², **val50** | 0.815–**0.824** song min (untrimmed 0.814); best: drop recordings with τ² > 1.25, +0.011 [+0.007, +0.015] | 26–31 % (untrimmed 30 %) | nearly a pure scale (ρ ≥ 0.994); small real gain, likely from the top 128 PCs' relative weight; a fixed likelihood threshold only moves along the ROC curve |
| content-conditional scale, `mert-flow-unfrozen` | Gaussian with a scale predicted from LDA work directions of pooled MERT (k-NN over training works), **val50** | density 0.807–0.809, ratio 0.646–0.665 (unconditional 0.814) | density 29–31 %, ratio 23–24 % (30 %) | the conditioner predicts human τ (r² 0.45–0.56) and the generators' too (39–99 % of their excess): MERT-derived 'content' is style; **lever refuted in this form** |
| chroma-conditioned Gaussian, `mert-flow-unfrozen` | joint Gaussian of z and window chroma descriptors (pitch-class stats, key-relative, 2D-FTM): conditional mean, α = 1, predicted scale, **val50** | mean 0.814 (−0.001), joint 0.787–0.812, scale up to 0.817 (+0.002 [−0.001, +0.006]); none 0.815 | 26–37 % (31 %) | chroma explains 0.5–2.4 % of z; predicts human τ like the work oracle (song r² 0.45–0.48) and excuses generators only 19–47 %, but the density form cancels a predicted scale to first order: **conditional density refuted with chroma**; ratio form untested |
| **consolidated protocol**, `mert-flow-unfrozen` | chosen on val50 dev among flow / Gaussian / τ-trimmed Gaussians × min / mean: **flow, song = mean**, threshold at val50 20 % FPR. Scored once on **unseen** songs: 1,414 test50 songs (the seen 300 left out) against MoM songs 301–1,300, 1,000 per generator | **0.877 [0.854, 0.896]**; never-tuned generators (udio, yue) **0.881 [0.860, 0.902]**; +0.024 [+0.019, +0.031] over flow \| min | 57 % at test50's own 5 %; at the frozen threshold, human FPR **15.5 %** (nominal 20 %), TPR **75 %** | **final detector**; the mean aggregate is the only choice that carried; flow > Gaussian resolved (+0.012); val50 thresholds over-protect on test50 |

Reference chance levels: val50 holds **1,703** pairs and test50 **1,823**, so
pair R@1 at chance is 1/1703 = 0.00059, and the work-level metrics are ≈ 2 %
(roughly 34 same-work candidates per query). A random-ranking encoder scores
**0.0240** on work mAP — derived and cross-checked against the collapsed runs
in "What a random encoder scores" below. So 0.188 is ~7.8× chance, 0.217 is
~9.0×, and 0.030 is ~1.2×, i.e. nothing.

---

## How to read the retrieval metrics

Every verdict in this file rests on three numbers computed by
`content_retrieval` in `src/metrics.py:13-51`. They are a **search test**, not a
classifier score.

**The setup.** Validation runs on `val50`: 50 works the model has never seen,
giving 1,703 aligned cover pairs. Each pair contributes one window from
recording A and one from recording B. All 1,703 B-windows go into a single pile
— that pile is what gets searched.

**One query.** Take A-window *i*. Encode it, pool its 8 content tokens into one
L2-normalised vector, and do the same for every B-window. Rank all 1,703
B-windows by cosine similarity to the query. Now mark which of them are covers
of the query's own work: with ~36 pairs per work there are ~34 of them. A good
encoder puts those 34 at the top of the 1,703.

**The three numbers**, all read off that one ranked list:

| metric | question | chance | observed |
|---|---|---|---|
| `content_recall@1` | is the top hit the query's *own* aligned partner window? | 0.0006 | ~0.010 |
| `content_work_recall@1` | is the top hit *any* cover of the same work? | ~0.02 | 0.22 – 0.30 |
| `content_work_map` | mean average precision of ranking all same-work covers first | ~0.02 | 0.10 – 0.19 |

**Why mAP and not just top-1.** Average precision uses the whole ranking, so it
notices improvements that never reach position 1. With 10 candidates of which 3
are covers, `C C C . . . . . . .` scores 1.000, `C . C . C . . . . .` scores
0.756, `. . . C . . C . C .` scores 0.290 and `. . . . . . . C C C` scores
0.216. A top-1 check would score the second and third of those identically to
the fourth. `content_work_map` is therefore the selection metric
(`--select-metric val/content_work_map`), and the only one of the three that
responds to progress below the top slot.

**Two details that change the interpretation.**

1. `metrics.py:39` drops every B-window cut from the query's **own recording**
   before ranking. Retrieving the same audio file again is not cover retrieval,
   so the model gets no credit for it. Only a *different performance* of the
   work counts, which is the invariance the project actually needs.
2. `content_recall@1` asks for the exact aligned window and sits near 1 % in
   every run. It is a different and much harder task than the work-level pair,
   and it has not moved yet in any experiment. Read it as "not solved", not as
   "broken".

Bootstrap intervals resample **works**, not queries (`bootstrap_over_works`,
`metrics.py:54-74`): the ~36 queries of one work share recordings and are not
independent, so resampling queries would understate the error bars. Two runs
scored with the same seed see identical windows, which is what lets
`learning_curve.py` bootstrap the *paired* per-query difference — a far tighter
test than comparing two independent intervals.

### What a random encoder scores

The floor every number above is judged against. Suppose the encoder carries no
information at all, so the similarities are arbitrary and the R relevant
candidates land at uniformly random ranks among N.

**The crude answer is the prevalence**, R/N = 34/1703 = **0.0200**. That is
where the "≈ 2 %" above comes from, and it slightly *understates* mAP.

**The exact expectation is a fifth higher.** AP averages precision at each
relevant item's rank, and precision at rank 1 is 1.0 however large N is, so the
rare query whose relevant item lands at the very top contributes a full 1.0 and
that does not average away:

```
E[AP] = H_N/N  +  (R-1)/(N-1) * (1 - H_N/N)
```

with `H_N = ln N + γ ≈ 8.02` at N = 1703:

| term | value | what it is |
|---|---|---|
| `H_N/N` | 0.0047 | the lucky-top-rank contribution |
| `(R-1)/(N-1)` | 0.0194 | prevalence, for the other R−1 relevant items |
| **E[AP]** | **0.0240** | random-ranking mAP on val50 |

It is a band rather than a point for two reasons: R varies per query because
works contribute different numbers of pairs (34 is a mean), and `metrics.py:39`
masks same-recording candidates, shrinking N by a query-dependent amount.
**0.020 – 0.025 brackets it.**

**This is confirmed by measurement, not just derived.** `q-w25` (0.030),
`qa-w25` (0.029) and `q16-w25` (0.032) were encoders whose content vectors had
collapsed, i.e. a content-free ranking, and they landed within ~20–35 % of
0.0240. That is an empirical chance baseline, and it is why those runs were
read as "nothing" rather than "a weak signal".

Against the exact floor of 0.0240:

| run | work mAP | × chance |
|---|---|---|
| collapsed (`q-w25`, `qa-w25`, `q16-w25`) | 0.029 – 0.032 | 1.2 – 1.3× |
| `lc-w25` | 0.1883 | 7.8× |
| `mq-w25` | 0.1908 | 7.9× |
| `mqa-w25` | 0.2171 | 9.0× |

Note this corrects the Summary's "0.188 is ~9× chance", which was computed
against the crude 0.0200. Against 0.0240 `lc-w25` is 7.8× and it is `mqa-w25`
that sits at ~9×. No conclusion in this file depends on the difference — every
verdict rests on ~8–9× versus ~1.2× — but quote 0.0240 rather than 0.02 if the
multiples go into the thesis.

---

## 0. What came before

Phase-1 runs #1 and #2 (`timeline.md`, 2026-08-28/29) existed to pick the two
softmax vectors that mix MERT's 25 hidden states, one per branch, so that
phase 2 could cache the mixed streams instead of re-running MERT. Run #2 met the
freeze criterion and produced `phase1_layer_weights.pt`, which **every run
below loads and freezes**. Those runs also produced the finding that drives the
reconstruction side of the project: 94.7 % of the standardised variance in MERT
features at 75 fps is frame-to-frame detail inside a window, which is why the
reconstruction target is temporally pooled (`recon_pool`).

---

## 1. The question: do we need the whole dataset?

**Asked 2026-09-18.** 49,809 train tracks were downloaded out of a possible
~81 k, and completing the scrape is a ~6-day job. Is it worth it?

The data audit reframed the question. The binding resource is not tracks but
**compositions** — "works" — because works are what supply contrastive labels
and what `p(style | content)` is conditioned on:

| | tracks | works |
|---|---|---|
| train, de-contaminated, in the CSV | 96,195 | 1,639 |
| train, downloaded | 49,809 | 931 (later 970) |
| phase-1 aligned set, i.e. what had actually been trained on | 4,010 | **105** |

So training had seen 105 of the 931 works already on disk. The question became:
**does the representation keep improving as the number of compositions grows, or
has it saturated?**

### The design

Three runs differing only in how many training works they see — 25 %, 50 %,
100 % of the downloaded train works — as nested, size-stratified subsets, with
everything else held fixed:

* **40 kept pairs per work**, so "more data" means more compositions rather than
  more pairs drawn from the same huge clique. Uncapped, the largest work (1,926
  versions) would own 37 % of all 4.96 M candidate pairs.
* **One step budget for all three**, 87,372 steps ≈ 10 passes over the full pair
  set. Smaller subsets simply run more epochs.
* **`val50` / `test50`**: 50 fixed works each, re-partitioned from the official
  held-out splits so that training keeps all of its own works. Model selection
  on val50 only; test50 scored once per run.
* **Frozen phase-1 layer mixes, seed 0, batch 4 pairs + 4 tracks.**

Each run keeps the checkpoint with the best **val50 same-work mAP** — early
stopping on held-out content retrieval — and runs are compared by a *paired*
bootstrap over test works on identical seeded windows.

Supporting work: `align_covers.py --kept-per-song`, `subset_manifest.py`,
`designate_eval_works.py`, `evaluate_encoder.py`, `learning_curve.py`,
`src/metrics.py`, and `docs/learning_curve_runbook.md`.

---

## 2. `lc-w25` — the first point on the curve

**What.** 241 works, 8,744 pairs, 13,273 tracks; 87,372 steps = 40 epochs;
no queue (it did not exist yet); frozen mixes.

**Why.** The 25 % point of the learning curve, run first because it is the one
most likely to show overfitting and therefore the one that validates the
protocol.

### Findings

**It learns, and the measurement is real.**

| step | val work mAP | val work R@1 | val pair R@1 |
|---|---|---|---|
| 2,500 | 0.112 | 0.142 | 0.008 |
| 22,500 | 0.174 | 0.235 | 0.008 |
| **67,500** | **0.188** ← peak | 0.262 | 0.013 |
| 87,372 | 0.185 | 0.255 | 0.010 |

Against ~2 % chance that is ~9× — real content invariance across unseen
compositions, and modest. **The last 23 % of the budget bought nothing**; the
metric is flat from ~step 60,000.

**It overfits, starting at pass 7.**

| step | train/contrastive | val/contrastive | gap |
|---|---|---|---|
| 2,500 | 1.087 | 0.930 | −0.157 |
| 15,000 | 0.724 | **0.758** ← val minimum | +0.034 |
| 87,372 | 0.329 | 0.947 | +0.618 |

**Only the contrastive term overfits.** `val/recon` falls monotonically all run
(1.926 → 1.818). That confirms the protocol's own prediction: reconstruction is
per-recording and w25 still holds 13 k recordings, so works are not its scarce
resource.

**Reconstruction is capped by the objective, not the model.** Against val50:
dataset mean 2.0230, model 1.8565, per-window mean 1.7897 — the model is *worse*
than a single constant vector per window, reaching 71.4 % of the gap. The
missing number: **a per-window constant explains only 11.5 % of the pooled
target's variance at `recon_pool = 16`**, so 88.5 % of what the decoder is
scored on is temporal detail a 16×256 latent set cannot carry. Decoder output
std 0.2901, and 0.2901² = 0.084 against 0.082 variance explained — MSE-optimal
shrinkage, not steganography and not a capacity limit.

**The frozen layer mixes are 99.7 % the same vector.** Content cos-to-uniform
0.9866 (max/min 1.69), style 0.9942 (1.40), `cos(content, style) = 0.9972`.

### Conclusions

1. Works are the binding constraint — the widening gap is the evidence.
2. Selecting on `val/content_work_map` was load-bearing: `val/total` would have
   picked ~step 32,500 and discarded real gains, because at temperature 0.1 the
   loss tracks calibration while mAP tracks ranking.
3. Two distinct problems with two distinct causes: a **plateau** from a
   saturated 4-way contrastive task (3 negatives), and a **train/val gap** from
   work memorisation over 241 works.
4. **Cache one stream, not two** — answering a question open since 2026-09-01.
5. Keep K = 40: the budget is fixed, so more pairs mean *fewer passes*, and
   passes are what drive memorisation.

---

## 3. `lc-w50` and `lc-w100` — designed, never run

**Why not.** The two fixes for `lc-w25`'s problems — a negative queue and
style-only augmentation — change the very quantity the curve measures, in
opposite directions. Augmentation synthesises extra performances of a work the
model already has, which is the same resource the curve varies, so it should
*flatten* the curve. A queue lets the model exploit diversity a saturated one
ignores, so it should *steepen* it. Which dominates is not predictable, and the
download decision depends on the slope **under the configuration that ships**.

**The restructure.** Two stages, each varying one thing:

| stage | varies | holds fixed |
|---|---|---|
| **A** | the configuration | data (`train_w25`) |
| **B** | the data (w50, w100) | the configuration A picks |

Stage B is still pending. Everything from here on is stage A.

---

## 4. `q-w25` and `qa-w25` — the first stage-A arms

**What.** Both at `train_w25`, 87,372 steps, `--negative-queue 1000`; `qa-w25`
adds `--augment`.

**Why.** `q-w25` tests whether more negatives fix the plateau: at 4 pairs with
`n_candidates = 1` each anchor sees only 3 negatives, so the task saturates once
works separate coarsely. A queue enlarges the denominator without enlarging the
batch, which matters because the batch is capped by MERT's activation memory.
`qa-w25` adds augmentation, which attacks memorisation by synthesising extra
performances of a known work.

### Findings — both collapsed

| run | peak val work mAP | val/contrastive first → last | test50 work mAP |
|---|---|---|---|
| `q-w25` | 0.0301 @ 15k | **1.368 → 1.368** | 0.0272 |
| `qa-w25` | 0.0293 @ 7.5k | **1.368 → 2.250** | 0.0269 |

`test50/content_recall@1` is 0.0005 against 1/1823 = 0.00055 — chance to three
decimals. `q-w25`'s `val/contrastive` never moved across 87,372 steps, and
1.368 is exactly `ln 4 = 1.386` pulled slightly below by same-work masking. The
content encoder learned nothing transferable.

`qa-w25` is *worse than chance* at 2.250, which is itself diagnostic: with
augmented anchors against clean queued vectors there is a second content-free
cue, and validation augments nothing, so a model leaning on it actively
mis-ranks.

### Conclusion

A result, not a measurement: the configuration is broken. Augmentation was left
**untested** by these two runs, because it was only ever run on top of a broken
queue — `mqa-w25` (section 7) is the run that finally tested it, and it turned
out to be the largest single win in the series.

---

## 5. `ctrl-w25` and `q16-w25` — the confirmation arms

**What.** Short arms, stopped early, both at `train_w25` and launched with the
*full* 87,372-step budget so the learning-rate schedule matches `lc-w25`'s
(the cosine decays to `total_steps`, so a short budget would put step 2,500 at a
different point on the curve — 0.72 of base LR instead of 0.999).

**Why.** Two candidate explanations needed separating. `ctrl-w25`
(`--negative-queue 0`) asks whether the code *around* the queue is sound, which
`lc-w25` cannot answer because it predates the `recon_index` parameter, the
hoisted `song_ids` and the augmentation plumbing. `q16-w25` (`--negative-queue
16`) was meant to test staleness by cutting drift from 250 steps to 4.

### Findings

**`ctrl-w25` reproduces `lc-w25`.** 0.1095 / 0.1271 / 0.1395 at steps 2.5k /
5k / 7.5k, against `lc-w25`'s 0.1122 / 0.1223 — slightly ahead, and still
climbing. **The refactor is clean; the queue is the sole cause.**

**`q16-w25` collapsed too**, with only 4 steps of drift: val work mAP flat at
~0.03 and `val/contrastive` pinned at **1.3679 to four decimals for 30,000
steps** — a frozen, constant output.

**The decisive detail.** Every one of `q16-w25`'s training losses is exactly
`ln` of an integer — 19.0, 11.0, 8.0, 6.1 candidates. A softmax that scores
every candidate identically gives exactly `ln N`, so the apparent "good" batches
were only ones where same-work masking shrank the denominator. **Total
representational collapse**, which is also a zero-gradient fixed point of
InfoNCE: when the positive and the negatives are the same vector, the pull and
the push cancel exactly, so nothing escapes it.

Its first 280 steps show it did learn briefly — contrastive fell from 2.99
toward 2.50 with dips to 1.77 — before collapsing by step 2,500.

### Two invalid tests, recorded so they are not repeated

* **The `--overfit-batches` probe was broken.** It took `pairs[:N]`, and
  manifests list a work's pairs contiguously, so all 8 pairs came from one work,
  every in-batch negative was masked, and the contrastive term read exactly
  0.0000 — for the no-queue arm too. It measured nothing. It now strides across
  the manifest instead of slicing the head.
* **`q16-w25` did not test what it was meant to.** It cut staleness *age*
  (250 → 4 steps) but barely moved the staleness *fraction*: 16 of 19 negatives
  (84 %) versus 1000 of 1003 (99.7 %). Both are overwhelmingly stale, so the arm
  never discriminated the hypothesis — it only showed that collapse does not
  need a long queue.

### Conclusion — the mechanism

The positive came from the **online** encoder while the queued negatives came
from **past** encoders. "Was this vector made by the encoder as it is now, or as
it was a few steps ago" separates the positive from every queued negative
without any reference to music, and with 84–99.7 % of the denominator stale that
is where nearly all the gradient points. The model takes that route, content
structure never develops, and it settles into collapse.

This is precisely what MoCo's momentum encoder prevents — not by making entries
fresher, but by taking the positive **and** the queued negatives from one
slowly-moving key encoder so that age carries no information.

---

## 6. `mq-w25` — the queue with a momentum encoder

**What.** `train_w25`, 87,372 steps, `--negative-queue 1000` with
`MomentumContentEncoder` at `--queue-momentum 0.999`: an EMA copy of the content
encoder and bottleneck, no gradients and not in the optimizer, which encodes the
B-side keys. Those keys serve as the contrastive positive *and* are what goes
into the queue.

**Why.** To test the mechanism above. If age was the shortcut, removing the
distribution gap should restore learning.

### Findings so far (step 2,500)

| run @ 2,500 | val work mAP | val contrastive | val recon |
|---|---|---|---|
| `lc-w25` | 0.1122 | 0.9305 | 1.9259 |
| `ctrl-w25` | 0.1095 | 1.0279 | — |
| `q16-w25` (collapsed) | 0.0301 | 1.3679 | — |
| **`mq-w25`** | **0.1014** | **0.9651** | **1.8562** |

**The collapse is fixed**, and the mechanism is confirmed.

**It does not yet show the queue helping.** At 2,500 steps `mq-w25` is at parity
with the no-queue control, marginally behind on mAP — one validation point with
no interval, so noise. That is expected: the queue was never meant to help
early, it was meant to prevent the *late* saturation that flattened `lc-w25`
from step ~60,000. The two checkpoints that decide it are **step 15,000**, where
`lc-w25`'s `val/contrastive` bottomed at 0.758 before rising, and **step
60,000+**, where `lc-w25` plateaued at 0.188.

**A side effect worth tracking.** `recon` is notably better (1.8562 vs 1.9259 at
the same step). Under the MoCo design the B-side content tokens no longer
receive contrastive gradient — only the anchor does — which plausibly leaves
them freer to serve reconstruction. The standard remedy, if that signal is
wanted back, is a symmetrised loss computed both ways.

### Findings at the best checkpoint (step 37,500)

`best_metrics.json` selects step 37,500. Compared with `lc-w25` at the **same
step**, and with `lc-w25`'s best over its *entire* 87,372 steps:

| metric | `lc-w25` @ 37.5k | `lc-w25` best ever | `mq-w25` @ 37.5k |
|---|---|---|---|
| `val/content_work_map` | 0.1683 | 0.1883 @ 67.5k | **0.1908** |
| `val/content_work_recall@1` | 0.2237 | 0.2619 @ 67.5k | **0.2971** |
| `val/contrastive` | 0.8496 | 0.7579 @ 15k | 0.8195 |
| `val/recon` | 1.8345 | 1.8184 @ 80k | **1.7909** |
| `val/swap` | 1.8402 | 1.8225 @ 80k | **1.7986** |
| `val/total` | 3.1676 | 3.1168 @ 15k | **3.0820** |

**The queue buys compute, and it buys the top of the ranking.** `mq-w25` passes
`lc-w25`'s lifetime-best mAP at 43 % of the budget, and `lc-w25` never reached
0.1908 at any of its 35 validation points. The margin is far larger on work
R@1 (+13.4 % over `lc-w25`'s lifetime best, +32.8 % step-matched) than on mAP
(+1.3 % lifetime, +13.4 % step-matched). That asymmetry is the predicted
signature: enlarging the denominator trains the *hardest* discriminations, and
those decide the top of the list, which R@1 measures and mAP only partly sees.

**The best-vs-best mAP gap is not evidence.** 0.1908 vs 0.1883 is +0.0025 and
certainly inside the bootstrap interval over 50 works. Only the step-matched
gaps and the R@1 margin are large enough to be worth testing. The test is the
paired bootstrap, which is not yet run.

**Two changes, not one.** `mq-w25` is queue *and* momentum encoder, and the
momentum encoder removes the contrastive gradient from the B-side. The better
`recon` and `swap` are suspicious in exactly that way, so they are not evidence
about the queue. `ctrl-w25` at full budget is the arm that separates them;
`lc-w25` is a different codebase and cannot do that job.

**`val/contrastive` is comparable across these runs, and the train/val gap is
not.** `evaluate()` (`scripts/train.py:232-242`) passes only nine positional
arguments to `compute_losses`, so validation always runs with `queue=None` and
`keys=None`: the same in-batch task, scored on the online encoder, in every
run. The *training* contrastive loss is a ~241-way task under a queue and a
4-way task without one, so `lc-w25`'s headline overfitting signal — train 0.329
against val 0.947 — has no counterpart in `mq-w25` and must not be compared
across the two. For any queued run the only honest overfitting signal is the
shape of the `val/content_work_map` curve.

### Status

Verified before launch that the momentum parameters carry no gradient, are
absent from the optimizer, move slowly (1.0e-3 over 120 steps) and fill the
queue with unit-norm keys. **The collapse was never reproduced in a toy** —
three attempts all trained fine with a queue — so the fix is the textbook remedy
and matches every number from the real runs, but it was confirmed by the real
run rather than by an isolated reproduction.

**Open on this run: did it reach step 87,372?** The best checkpoint is step
37,500, and the two readings differ sharply. If the run is still going, 37,500
is simply the best so far. If it ran to term and still peaks at 37,500, then
`mq-w25` peaks *earlier* than `lc-w25` (67,500) and then declines, where
`lc-w25` only went flat — i.e. the queue made overfitting arrive sooner, which
is the expected consequence of a more informative gradient fitting the training
set faster. `tail -3 val_metrics.jsonl` settles it and nothing else in this
section depends on the answer.

---

## 7. `mqa-w25` — the same queue, plus augmentation

**What.** `train_w25`, 87,372 steps, `--negative-queue 1000` with the momentum
encoder, **and `--augment`**. Identical to `mq-w25` in every other respect:
same split, same budget, same seed 0, same frozen phase-1 mixes, same
`--batch-pairs 4 --batch-tracks 4`.

**Why.** Augmentation was implemented at the same time as the queue and then
never validly tested — its only previous outing was `qa-w25`, which ran on the
broken queue and collapsed to chance, so it measured nothing. It is also the
*targeted* remedy for `lc-w25`'s diagnosis: style-only augmentation synthesises
extra performances of works already in the training set (`src/data/augment.py`),
which is precisely the axis work memorisation exploits. Dropout and weight decay
are generic capacity limits; this one attacks the specific shortcut.

### Findings — the best configuration so far, and the first clean A/B

| run | best step | work mAP | work R@1 | val contrastive |
|---|---|---|---|---|
| `lc-w25` | 67,500 | 0.1883 | 0.2619 | 0.9168 |
| `mq-w25` | 37,500 | 0.1908 | 0.2971 | 0.8195 |
| **`mqa-w25`** | **55,000** | **0.2171** | **0.3300** | **0.7870** |

**This is the only single-variable comparison in the whole series.** `mq-w25`
and `mqa-w25` differ in `--augment` and nothing else — not the code, not the
split, not the seed, not the budget. Every other pair of runs in this file
differs in at least two things. So the effect is attributable:

| | `mq-w25` | `mqa-w25` | Δ |
|---|---|---|---|
| work mAP | 0.1908 | 0.2171 | **+13.8 %** |
| work R@1 | 0.2971 | 0.3300 | **+11.1 %** |
| val contrastive | 0.8195 | 0.7870 | **−4.0 %** |

Against the random-ranking floor of 0.0240 that is **9.0× chance**, up from
7.9×, and it is the first result in the project above 0.2.

**The loss and the metric improve together, which is new.** `mqa-w25` reaches
`val/contrastive` 0.7870 at step 55,000 — better than `lc-w25` managed anywhere
after step 15,000, and only 0.03 off `lc-w25`'s lifetime minimum of 0.7579,
which `lc-w25` hit at step 15,000 while scoring just 0.1521 on mAP. Step-matched
at 55,000: `lc-w25` had contrastive 0.9081 and mAP 0.1881, so `mqa-w25` is
13.3 % better on the loss *and* 15.4 % better on the metric at the same point.
Every earlier run had the two diverging — the loss worsening while the metric
crept up — which is the signature of capacity going into work identity. Their
moving together is what you would expect if augmentation is genuinely
suppressing that, and is the strongest indirect evidence in the file that
memorisation was the binding constraint.

**It also peaks later.** 55,000 against `mq-w25`'s 37,500, i.e. the extra
performances per work delay whatever ends the useful part of training, rather
than merely raising its height.

### What this does *not* establish

**The queue is still unvalidated.** `ctrl-w25` — no queue, otherwise current
code — was stopped at 7,500 steps and has never been run to the full budget. So
`mqa-w25` confirms that *augmentation on top of the momentum queue* beats *the
momentum queue alone*, and says nothing about whether the queue itself is
earning its place. It is entirely possible that augmentation is doing all the
work and `ctrl-w25 + --augment` would match or beat `mqa-w25` with less
machinery, no staleness and no B-side gradient asymmetry. Until `ctrl-w25`
finishes at 87,372 steps, "`mqa` is the winner" means "the best of the arms that
have actually been run to term", not "the best configuration".

**No interval.** n = 1 per arm. The `mqa` − `mq` gap (+0.026 mAP) is ten times
the `mq` − `lc` gap (+0.0025) and therefore much more likely real, but neither
has been through the paired bootstrap over test works. `evaluate_encoder.py`
then `learning_curve.py` on identical seeded windows is the test, and it needs
no retraining.

**Augmentation has not been checked for the cost it is supposed to avoid.**
`CLAUDE.md` requires that an augmented window never become a reconstruction
target (`recon_index`), because fitting the decoder and the style branch to
lowpassed, saturated, reverberant audio would teach `p(style | content)` that
such signal is ordinary human style — the distribution the detector scores
against. `val/recon` at 1.7972 against `mq-w25`'s 1.7909 is flat, which is
consistent with the exclusion working, but it is weak evidence and the
style-side consequences are untested.

### Consequence for the plan

`mqa-w25` is the configuration to carry into stage B on current evidence, which
makes `mqa-w100` the next full run. Two decisions it forces, both recorded in
the open items below: the queue size must be restated as a *coverage* target
(~3,600 keys at w100 for the ~98 % that 1,000 keys give at w25, or the
contrastive task silently gets easier as works grow), and if the mixes are
unfrozen for that run then the w25 → w100 step varies two things at once unless
the converged vectors turn out to match `phase1_layer_weights.pt`.

---

## 8. Where this leaves the original question

*Written before `mqa-w100`; section 9 has since measured the w100 point.*

**Still unanswered.** Not one point of the works curve beyond 25 % has been
measured. Stage A has now produced a leader, but not a complete answer: its
no-queue control was never run to term, so the leading configuration contains
one component that has never been shown to contribute.

Stage A, rebuilt after the collapse:

| arm | status | best work mAP |
|---|---|---|
| `ctrl-w25` — no queue | **stopped at 7,500 steps; needs the full budget** | 0.1395 @ 7.5k, still climbing |
| `mq-w25` — momentum queue | run | 0.1908 @ 37.5k |
| `mqa-w25` — momentum queue + augment | run — **the leader** | **0.2171 @ 55k** |
| `ctrl-w25 + --augment` — augment, no queue | not launched | — |

`mqa-w25` wins among the arms that finished, and `mqa` vs `mq` isolates
augmentation cleanly (section 7). But the queue's own contribution is still
unmeasured, because `ctrl-w25` stopped at 8.6 % of the budget. Two runs would
close stage A properly: `ctrl-w25` at 87,372 steps, and — if augmentation turns
out to be carrying the result — `ctrl-w25 + --augment`, which would be the same
accuracy with no queue, no staleness and no B-side gradient asymmetry. Launching
`mqa-w100` before that risks carrying a component into the whole curve on no
evidence.

Stage B (`w50`, `w100` at the winner) then measures the slope in works. Three
points give a slope per doubling, which extrapolates to 1,639 works (the whole
de-contaminated train split) and to ~10 k (SHS100K-v2 scale). For context,
Da-TACOS holds ~1,000 works and SHS100K-v2 ~10 k, so ~970 is small for a
contrastive problem and a flat w50 → w100 step would be evidence about *this
configuration's* appetite rather than proof that data has stopped mattering.

**The conclusion must be stated conditionally**: "at the configuration we ship,
works saturate at N", never "works saturate at N".

### Open, and known

* `recon_pool = 16` leaves the reconstruction objective ~9/10 irreducible; the
  sweep that prices a larger value needs no retraining to *measure*.
* Both layer mixes sit within ~1 % cosine of uniform and are 99.7 % identical,
  so the two-stream premise is unsupported and unfreezing them is untested.
* `dropout = 0.0` — the cheapest untried regulariser, and less urgent now that
  augmentation has shown a +13.8 % gain against the same shortcut.
* **The queue's own contribution is unmeasured.** `mqa-w25` leads, but its
  no-queue control stopped at 7,500 of 87,372 steps, so nothing separates "the
  queue helps" from "augmentation helps and the queue is along for the ride".
  `ctrl-w25` at full budget, then `ctrl-w25 + --augment`, settle it.
* `--n-candidates` — more in-batch negatives with no queue and no staleness, the
  plan B if the momentum queue does not earn its place. At `P=4, K=4` each
  anchor gets 12 negatives instead of 3 for 24 windows per step, and pairs
  consumed per step is unchanged, so passes and optimizer updates stay fixed —
  unlike `--batch-pairs`, which at a fixed step budget doubles the passes and so
  works *against* the memorisation it is meant to help.
* **A fixed queue size is a confound in stage B.** The queue holds the last
  1,000 keys = the last 250 steps = 1,000 pairs. How many distinct *works* that
  spans depends on the split: at 8,744 pairs over 241 works it covers ~238
  works (98.8 %), but at 34,949 pairs over 965 works the same 1,000 keys cover
  only ~628 (65.1 %). So `--negative-queue 1000` held fixed makes the
  contrastive task's work coverage *fall* as the work count rises, which varies
  the task difficulty along the very axis the learning curve measures. Holding
  coverage at ~98 % needs ~900 keys at w25 and **~3,600 at w100**. Decide before
  stage B whether to hold the queue size or the coverage constant, and record
  which.

---

## 9. `mqa-w100` — the works curve at the leading configuration

**What.** `train_w100`, i.e. every downloaded train work (34,949 kept pairs over
965 works), 87,372 steps = 10 passes, `--negative-queue 3600` with the momentum
encoder, `--augment`, and `--unfreeze-layer-weights`: both layer mixes start at
uniform and train with the model instead of loading `phase1_layer_weights.pt`.
Launched as `scripts/launch_run.sh mqa-w100 train_w100 --negative-queue 3600
--augment --unfreeze-layer-weights`.

**Why.** Stage B of section 3: the w100 point of the works curve under the
configuration stage A picked (`mqa-w25`). The queue was raised to 3,600 so it
spans ~98 % of the works, as 1,000 keys did at w25 (section 8). Unfreezing the
mixes was a time saving: it replaces a separate convergence run with one launch.

### Findings

Best checkpoint at step 85,000 of 87,372:

| metric | `mqa-w25` | `mqa-w100` | Δ |
|---|---|---|---|
| val work mAP | 0.2171 | **0.2240** | +3.2 % |
| val work R@1 | 0.3300 | 0.3153 | −4.4 % |
| val pair R@1 | — | 0.0123 | |
| val contrastive | 0.7870 | 0.6043 | −23.2 % |
| val recon | 1.7972 | 1.7773 | −1.1 % |
| val swap | — | 1.7807 | |
| val total | 3.0562 | 2.8436 | −7.0 % |

0.2240 is 9.3× the random-ranking floor of 0.0240.

**The works curve is close to flat.** Four times the compositions (241 → 965)
bought +3.2 % on the selection metric and lost 4.4 % on top-1. The slope
extrapolates to another 1–2 % for the full 1,639 works, so completing the
download is not worth it for the encoder.

**"Best at step 85,000" is the schedule, not unused headroom.** The cosine
decay reaches its 10 % floor at the end of the budget, and runs post their best
validation number there because the LR annealed. `val/contrastive` over the last
five validations (0.6191, 0.6239, 0.6353, 0.6043, 0.6615) is a flat, noisy
plateau from step 77,500, not a descent. No reason to extend the budget.

**The train/val contrastive gap means nothing here.** Training is a ~3,604-way
task under the queue (chance ln 3604 = 8.19; observed ~5.0) and validation a
4-way in-batch task (chance 1.386; observed ~0.6). The −4.3 "gap" subtracts two
different problems (section 6).

### Confounds and open items

* **The w25 → w100 step varies four things, not one**: works, mix freezing
  (frozen → unfrozen), queue size (1,000 → 3,600) and passes (26 → 10). The
  curve is "at this configuration", per section 8, and the passes difference
  alone could explain w25 peaking at 63 % of its budget and w100 at 97 %.
* **No paired bootstrap.** +3.2 % may not clear the interval over 50 works, in
  which case the curve is statistically flat, not merely shallow.
* **The converged mixes were never compared** with `phase1_layer_weights.pt`
  (the cosine check that would dismiss the unfreezing confound).

**Consequence.** Move on to the flow with `mqa-w100/best.pt` as the encoder.

---

## 10. `flow-mqa-w100` — the first detection result

**What.** `scripts/train_flow.py` on the frozen `mqa-w100/best.pt` encoder: the
conditional neural spline flow log p(style | content) plus the small
unconditional log p(content) flow (`FlowDetector`, 237.4 M parameters: 174.0 M
style flow, 63.5 M content flow), with the diagonal conditional Gaussian as
baseline. Trained on `train_w100` tracks (every downloaded recording, ~50 k;
the flow needs no cover pairs), validated on val50, 10 epochs, 8 tracks per
batch, whitening fitted on 4,096 windows, seed 0. Scored with
`scripts/evaluate_mom.py` (2026-10-09): test50 human against 300 songs of each
MoM generator, 4 × 20 s windows per song, song score = min over windows,
score = log p(style | content) + 1 · log p(content).

### Findings

| AUROC | score (α = 1) | s \| c | content | Gaussian | flagged @ 5 % |
|---|---|---|---|---|---|
| udio | 0.577 | 0.645 | 0.402 | 0.572 | 5 % |
| riffusion | 0.470 | 0.575 | 0.341 | 0.698 | 2 % |
| diffrhythm | 0.836 | 0.868 | 0.430 | **0.894** | 50 % |
| yue | 0.665 | 0.724 | 0.430 | 0.768 | 26 % |
| **all** | **0.637** | 0.703 | **0.401** | **0.733** | 21 % |

* **log p(content) is below chance on every generator** (0.34–0.43): synthetic
  content scores as *more* typical than human content. Adding it at α = 1
  drags the score from 0.703 to 0.637.
* **The diagonal Gaussian beats the 174 M-parameter conditional flow** (0.733
  vs 0.703), so the flow's extra capacity is not earning anything.
* Only DiffRhythm is detected well. Udio and Riffusion sit near chance on the
  headline score.

Why the disentangled pipeline does this is a separate investigation, not
covered in this file. Section 11 is the ablation that removes it.

---

## 11. Removing disentanglement — the MERT-only flow

**The question.** Does the content/style representation stage add anything to
detection? The ablation removes all of it: no encoders, bottlenecks, decoder or
content/style objectives. Each window's 25 MERT hidden states are mean-pooled
over time, mixed by **one** softmax vector of 25 weights, standardized, and
modelled by one unconditional neural spline flow, log p(human music)
(`src/models/mert_flow.py`, `scripts/train_mert_flow.py`). A full-covariance
Gaussian on the same features is the closed-form baseline.

**One mix, not two.** The content/style pair of mixes exists only because the
main pipeline has two branches with different objectives. A second mix here
would itself be part of the disentanglement under test.

### Design

* **Cache** (`scripts/cache_pooled_mert.py`). Time pooling commutes with the
  layer mix (both linear), so all 25 pooled layers are cached once and any
  weight vector is applied exactly afterwards. 4 windows of 20 s per track,
  each centred in one of 4 equal slices (the placement `evaluate_mom.py`
  scores), (25, 1024) fp16 per row: ~203 k training windows from ~51 k train
  tracks (~10 GB), plus a val50 cache. The training-set moments of all 25
  layers jointly (`layer_stats.pt`, 2.6 GB) are fitted once.
* **Flow.** 10 steps of ActNorm → LU linear → RQS coupling (8 bins, 512 × 512
  conditioner) over 1024 dims, ≈76 M parameters (the training log prints the
  exact count). 10 epochs, batch 256 (794 steps/epoch), AdamW at 2e-4 with
  1,000 warmup steps and cosine decay to 2e-5.
* **`--frozen-25`**: the 25 weights stay at `mqa-w100`'s content mix, applied
  to the raw hidden states exactly as the encoders consumed them. The input is
  identical to the main pipeline's; only the encoders and the flow differ.
* **`--unfrozen-25`**: the weights train with the flow (lr 1e-3), from the same
  start. Maximum likelihood over a learnable, non-invertible feature map
  rewards low entropy (a smaller scale is worth d · log s nats; collinear
  dimensions −½ log det R), so the arm runs constrained: fixed per-layer
  normalization, standardization by the mix's exact std, a log-det redundancy
  penalty (weight 1.0) that cancels the Gaussian-level reward for redundancy, a
  KL-to-uniform term (0.01), and a collapse watch on the effective rank.
* **Evaluation**: `evaluate_mom.py` with the settings of section 10, so the
  three rows below score the same songs.

### Findings

| AUROC (flow / Gaussian) | `flow-mqa-w100` score | `mert-flow-frozen` | `mert-flow-unfrozen` |
|---|---|---|---|
| udio | 0.577 | 0.755 / 0.758 | **0.765** / 0.759 |
| riffusion | 0.470 | 0.813 / 0.798 | **0.867** / 0.857 |
| diffrhythm | 0.836 | 0.837 / 0.843 | **0.853** / 0.854 |
| yue | 0.665 | 0.927 / 0.916 | **0.938** / 0.927 |
| **all** | **0.637** | **0.833** / 0.829 | **0.856** / 0.849 |
| flagged @ 5 % FPR | 21 % | 46 % | 51 % |

**1. Removing disentanglement is worth +0.22 pooled AUROC** (0.637 → 0.856),
and the share of synthetic songs flagged at 5 % human FPR goes from 21 % to
51 %. Every generator improves on the headline score, most where the
disentangled pipeline was at chance: Riffusion 0.470 → 0.867, Udio 0.577 →
0.765. Even against the disentangled pipeline's best view (its Gaussian, 0.733)
the gain is +0.12. The one exception is DiffRhythm, where the disentangled
Gaussian (0.894) beats the MERT-only flow (0.853).

**2. The representation stage removes detection signal.** The frozen arm reads
the same layer mix the encoders read. So the pooled MERT vector the encoders
start from separates human from synthetic far better than the 16 × 256 latents
they produce, or than the factorized flow on those latents can use. Diagnosing
why is a separate investigation.

**3. The layer mix matters more than the density model.** Unfrozen beats frozen
by +0.023 pooled (Riffusion +0.055). The flow beats its closed-form Gaussian by
only +0.006 (unfrozen) and +0.004 (frozen), and loses to it on DiffRhythm in
both arms and on Udio in the frozen arm.

**4. The frozen arm logs `redundancy` = `kl_uniform` = 0 by construction.**
Both penalties only exist to stop trainable weights from collapsing. With the
weights fixed they would be constants without gradient, so
`train_mert_flow.py` sets them to zero in that arm. A zero there is not a bug.

**Caveat.** One run per arm, no bootstrap. Differences below ~0.015 (the
flow–Gaussian gaps, frozen vs unfrozen per generator) are within the noise of
300 songs per source. The +0.22 is far outside it.

---

## 12. Why the MERT-only flow plateaus

**What.** The unfrozen arm re-run with per-epoch tracking:
`train_mert_flow.py --track-metrics` measures, before training and after every
epoch, the flow's NLL (nats/dim, eval mode) on the val50 cache and on a
same-size fixed subset of the training cache. It also scores 300 human val50
songs against 300 songs per MoM generator (min over 4 windows), from an
evaluation cache built once (`scripts/track_mom.py`). This must be the unfrozen
arm: the Gaussian's NLL moves between epochs, which in the frozen arm it
cannot.

These AUROCs use val50 as the human side, so they are **not comparable** with
the test50 numbers of section 11 (0.821 here vs 0.856 there). They exist to
watch training, never to choose an epoch: that would select on the generators.

### The history

| epoch | train NLL | val NLL | val − train | val NLL, Gaussian | AUROC flow | AUROC Gaussian | flagged @ 5 % |
|---|---|---|---|---|---|---|---|
| 0 | 1.620 | 1.641 | 0.021 | 0.388 | 0.721 | 0.795 | 19 % |
| 1 | 0.393 | 0.413 | 0.019 | 0.401 | 0.799 | 0.796 | 28 % |
| 2 | 0.359 | 0.385 | 0.026 | 0.428 | 0.803 | 0.801 | 28 % |
| 3 | 0.319 | 0.353 | 0.035 | 0.447 | 0.807 | 0.805 | 31 % |
| 4 | 0.291 | 0.334 | 0.043 | 0.458 | 0.814 | 0.809 | 35 % |
| 5 | 0.264 | 0.316 | 0.052 | 0.464 | 0.815 | 0.811 | 34 % |
| 6 | 0.240 | 0.299 | 0.060 | 0.466 | 0.816 | 0.812 | 34 % |
| 7 | 0.217 | 0.285 | 0.068 | 0.467 | 0.819 | 0.813 | 33 % |
| 8 | 0.200 | 0.274 | 0.074 | 0.466 | 0.820 | 0.813 | 33 % |
| 9 | 0.188 | 0.266 | 0.079 | 0.465 | 0.820 | 0.813 | 34 % |
| 10 | 0.182 | 0.264 | 0.082 | 0.465 | 0.821 | 0.814 | 34 % |

Per generator at epoch 10 (flow / Gaussian): Udio 0.723 / 0.716, Riffusion
0.834 / 0.822, DiffRhythm 0.818 / 0.820, YuE 0.910 / 0.897.

The first reading of this run was: almost all learning happens in epoch 1,
then both losses fall slowly, val stays above train without diverging, so the
flow is not overfitting but represents the data easily and saturates early.
The numbers support a different reading.

### Two things that have to be clear first

**What the Gaussian baseline is, and why its AUROC moves.** It is fitted in
closed form, mean and covariance of the training set, with no gradient
training: N(0, (1 − s) R + s I) on the standardized features, where R is their
correlation matrix and s = 0.01 a small shrinkage toward the identity. That is
N(μ, Σ) up to a fixed affine map, which leaves rankings unchanged. But it is
fitted to the *mixed features*, and in the unfrozen arm the mix changes every
step. At every save the Gaussian is refitted to the current mix's exact
training-set moments (computed from the stored 25-layer covariance, not a new
pass over the data). Each epoch's Gaussian is therefore static, but it is a
Gaussian on different input. In the frozen arm its NLL and AUROC would be
identical every epoch. That is what makes it a measuring stick: **any change in
the Gaussian's AUROC is caused by the layer mix alone.**

**What "time-mean pooling" throws away.** MERT does not output one vector per
window. Its CNN frontend turns the audio into 75 frames per second, and each of
its 25 hidden states is a sequence of 1,500 vectors of 1024 dims for a 20 s
window. There is no summary token: MERT was pre-trained to predict per-frame
acoustic targets, so each output vector describes its own moment, informed by
context through attention. `pool_layers` averages the 1,500 vectors. Because
each frame is contextualized, some window-level information survives in the
average, whatever MERT writes into every frame alike. But the mean is
order-invariant (shuffle the frames and the vector is the same), and it removes
the within-window variation, which is **94.7 % of the standardized variance**
of MERT features (section 0). How the sound changes over the 20 s (dynamics,
transitions, stability) is largely discarded before any density model sees it.

### Three readings of the history

1. **The epoch-1 jump is the flow learning the covariance.** At init the flow
   is close to the identity, so epoch 0 scores roughly a diagonal Gaussian on
   the standardized features (0.721). By epoch 1 it matches the closed-form
   full-covariance Gaussian in NLL (0.413 vs 0.401 on val) and in AUROC
   (0.799 vs 0.796). Most of the detectable signal is second-order, and the
   Gaussian gets it in closed form.
2. **After epoch 1 the flow buys likelihood, not detection.** By epoch 10 it
   beats the Gaussian by 0.20 nats/dim on val, about 206 nats per window, and
   by 0.008 AUROC. Over the same epochs the Gaussian's own AUROC rose 0.796 →
   0.814, which can only be the mix. So **~80 % of the flow's post-epoch-1 gain
   (+0.018 of +0.023) is the representation improving**; the density model
   adds about 0.005.
3. **The train/val gap is not converging; it quadruples** (0.019 → 0.082).
   Val is still improving, so this is not overfitting in the early-stopping
   sense, but each epoch only ~60–65 % of the training improvement transfers to
   unseen works. A model at its capacity limit would show train ≈ val, both
   flat.

Two more facts. **Udio sits at 0.71–0.72 from epoch 1 on for both models**, and
the Gaussian's Udio AUROC moves 0.714 → 0.716 across all of training: neither
the density model, nor training length, nor the mix touches it. And **the
flattening at the end is the schedule**: cosine decay from 2e-4 to 2e-5 over
exactly these 10 epochs.

### Why a lower NLL does not buy AUROC, and what does

Reading 2 in full. **After epoch 1 the flow's falling NLL adds almost nothing
to detection. The AUROC gained over the same epochs comes mostly from the 25
layer weights moving.** The epoch-1 qualifier matters. The NLL fall during
epoch 1 (1.641 → 0.413) did buy AUROC (0.721 → 0.799), but that was the flow
learning the covariance (reading 1), which the closed-form Gaussian already had
at epoch 0 (0.795). What buys no AUROC is likelihood beyond second order.

**The accounting.** The history table splits every AUROC change into two
parts:
* *Within an epoch*, the flow and the Gaussian score the same features, so
  flow − Gaussian AUROC is what the density model adds.
* *Across epochs*, the Gaussian has no trained parameters. It is refitted in
  closed form to each epoch's mix, so its AUROC change is what the mix adds.

Counting from epoch 1, where the flow has caught up with the Gaussian:

```
flow AUROC gain  =  Gaussian AUROC gain  +  change in (flow − Gaussian AUROC)
                    (the mix)               (the density model)
```

| epoch | flow val NLL | flow's lead over the Gaussian, val NLL (nats/dim) | flow AUROC gain | from the mix | from the density model |
|---|---|---|---|---|---|
| 1 | 0.413 | −0.012 | — | — | — |
| 2 | 0.385 | 0.043 | +0.004 | +0.005 | −0.001 |
| 3 | 0.353 | 0.094 | +0.008 | +0.009 | −0.001 |
| 4 | 0.334 | 0.124 | +0.015 | +0.013 | +0.002 |
| 5 | 0.316 | 0.148 | +0.016 | +0.015 | +0.001 |
| 6 | 0.299 | 0.167 | +0.017 | +0.016 | +0.001 |
| 7 | 0.285 | 0.182 | +0.020 | +0.017 | +0.003 |
| 8 | 0.274 | 0.192 | +0.021 | +0.017 | +0.004 |
| 9 | 0.266 | 0.199 | +0.021 | +0.017 | +0.004 |
| 10 | 0.264 | 0.201 | +0.022 | +0.018 | +0.004 |

The lead is the Gaussian's val NLL minus the flow's. Every column is computed
from the rounded history table, so each cell carries ±0.001, and the totals
differ from reading 2's figures (+0.023, +0.005) by that much.

* **The mix accounts for +0.018 of the +0.022 (~80 %), the density model for
  +0.004.**
* **Over the same epochs the flow's lead grows by 0.213 nats/dim, about 218
  nats per window.** That is what buys the +0.004.
* **Through epoch 3 the density model's share is negative**, although the flow
  is already 0.094 nats/dim ahead. It never exceeds +0.004, and the lead keeps
  growing to the last epoch.

**The Gaussian is a counterexample on its own.** From epoch 1 to 10 its val NLL
rises 0.401 → 0.465 while its AUROC rises 0.796 → 0.814: one model, worse
likelihood, better detection. The flow's NLL and AUROC improve together only
because both move with training time. The Gaussian takes the flow out of the
picture, and the two come apart.

Why its NLL rises. On the training set, a Gaussian on standardized features has
NLL ½(log 2π + 1) + ½ log det R / F per dimension, up to the shrinkage: a
constant minus the redundancy term. To first order, a rising Gaussian NLL says
the mix made the standardized features less collinear (`train/redundancy` in
TensorBoard should show the matching fall). The loss is indifferent to that by
construction, because the redundancy penalty cancels exactly this term.

**test50 shows the same split** (section 11):

| test50 AUROC | Gaussian | flow | flow − Gaussian |
|---|---|---|---|
| `mert-flow-frozen` (mix at `mqa-w100`) | 0.829 | 0.833 | +0.004 |
| `mert-flow-unfrozen` (mix trained) | 0.849 | 0.856 | +0.007 |
| unfrozen − frozen | +0.020 | +0.023 | |

* The frozen flow trains for the same 10 epochs and lowers its NLL with no mix
  to help it. It ends +0.004 above a model fitted in closed form.
* The rows differ in more than the weights. The frozen arm feeds the raw mixes,
  as `mqa-w100`'s encoders consumed them, while the unfrozen arm normalizes each
  layer first. On test50, "the mix" therefore means trained weights plus
  per-layer normalization. The val50 run is the clean measurement: per-layer
  normalization is on at every epoch, and only the weights move.

**Why the extra likelihood is invisible to AUROC.**

1. *NLL and AUROC measure different things.* NLL averages over human windows.
   AUROC depends only on how human scores are ordered against synthetic ones.
   If an update raises log p by δ(x), the NLL falls by the human mean of δ, but
   AUROC moves only through the systematic difference between the human and the
   synthetic gain, measured against the spread of the scores. An update that
   raises both classes alike lowers the NLL and leaves AUROC where it was.
2. *The sizes say the gain was almost entirely shared.* The flow gained ~218
   nats per human window over the Gaussian. Human scores spread by tens of nats
   (√(d/2) ≈ 23 for a Gaussian in 1,024 dims; the measured spread is in
   `scores.jsonl`). Had synthetic windows gained even 5 % less, ~11 nats, the
   classes would have moved about half a standard deviation further apart. With
   equal-variance normal scores at AUROC 0.80, that is worth roughly +0.08. The
   density model gained +0.004, which in the same reading is a shortfall well
   under 1 % of the gain. This is an order-of-magnitude argument. The direct
   measurement is the `flow − gaussian` score proposed under "Other
   explanations": its class means give the shortfall, and its AUROC gives the
   density model's own detection power.
3. *Why shared.* The generators were trained on human music and reproduce its
   common statistics first. The likelihood rewards modelling exactly those
   statistics, because they cover most of the data. Detection needs the few
   directions where a generator departs from human music, and the likelihood
   dilutes them with the human variability of all 1,024 dimensions (section 13,
   "A textbook case").
4. *Part of the gain does not even reach unseen human works.* The train/val gap
   grows 0.019 → 0.082 (reading 3). About 0.06 nats/dim of the training NLL's
   fall is specific to training windows, so it can help neither class.

One measurement detail. In this arm, NLLs at different epochs are densities on
different feature spaces, because the standardization's Jacobian is
deliberately not counted (`src/models/mert_flow.py:25-35`). The raw fall in the
flow's val NLL, 0.149 nats/dim, mixes two things: the flow fitting better and
the features changing. The Gaussian isolates the second, which made the
features harder to fit (+0.064). The flow's lead over the Gaussian within an
epoch is the like-for-like measure of its own progress, which is why the table
uses it.

**Why the mix helps, and why that is a side effect.** The weights train on the
flow's loss: NLL, plus the redundancy penalty, plus 0.01 · KL to uniform. The
penalty cancels the Gaussian-level part of the likelihood, so the weights can
only gain likelihood from structure beyond second order
(`src/models/mert_flow.py:28-31`). Yet the mix's whole AUROC gain shows up in
the Gaussian, a second-order model. So the weights move to help the flow model
non-Gaussian structure. Where that move puts synthetic windows relative to the
human covariance is a by-product, and here it happened to help. Nothing in the
objective rewards it, so nothing guarantees it on another seed, with more
epochs, or from another initialization.

The mix also leaves Udio alone: the Gaussian's Udio AUROC moves 0.714 → 0.716,
so the gain is in the other three generators. Splitting it per generator needs
the per-epoch `metrics/auroc/{g}/gaussian` values in `history.jsonl`, which are
not copied here.

**What follows.**
* A lower NLL is not a selection signal for detection, and H1–H3 below should
  be read that way. A bigger flow, more data or longer training will lower the
  NLL mostly with structure both classes share.
* The unfrozen arm's +0.023 on test50 should not be credited to training a
  flow: a closed-form Gaussian on the trained mix gets +0.020 of it.
* The lever that moved AUROC is the representation, and it moved only as a side
  effect. This is why the features (H4, "the features set the ceiling") come
  first in the plan.

**Caveats.**
* *One run, no bootstrap.* The per-epoch AUROCs score the same songs every
  epoch, so differences between epochs and between the two models are paired.
  They are much less noisy than the ±0.011–0.015 of a single AUROC, and the
  mix's gain rises over ten consecutive epochs. The density model's +0.004 is
  the number least distinguishable from zero. `track_mom.py` keeps only summary
  metrics and `mert_flow_last.pt` is overwritten every epoch, so a paired
  bootstrap needs a re-run that saves per-song scores each epoch.
* *The weight trajectory is not recorded here.* `diagnostics.jsonl` holds
  `weights/content/cos_init`, `argmax` and `max_min_ratio` at every diagnostic
  step, and the checkpoint holds the final weights. Copying them in would show
  how far the weights moved and toward which layers. This subsection infers the
  mix's role only from its effect on the Gaussian.

### The four hypotheses proposed, assessed

The unifying point: hypotheses 1–3 are all ways of lowering the NLL, and the
subsection above shows that lower NLL has stopped buying AUROC.

**H1 — the flow has too few parameters. Least likely.** ≈76 M parameters
against ~203 k training windows. The widening gap says it has spare capacity
and spends it on training-specific structure. And the capacity it already has
above the Gaussian (~150× the Gaussian's 525 k) buys 0.008 AUROC.
*Test:* one run with a much smaller flow (conditioner 256 × 256, 6 steps).
*Prediction:* val NLL about the same, AUROC within ±0.005.

**H2 — not enough, or not representative enough, data. True for the loss,
probably weak for detection.** A widening gap is the classic sign of a
data-limited model, so more tracks would lower val NLL, but reading 2 says that
barely moves AUROC. On representativeness: the human side of this AUROC is
val50, from the same SHS100K distribution as training, so missing coverage of
"all human music" cannot pull this number down. It would show up as false
positives on human music outside SHS100K, which nothing measures yet. More
representative data could even *lower* this AUROC, if part of today's
separation is "polished studio sound vs. YouTube covers".
*Test:* a data-scaling curve from the existing cache, 25/50/100 % of the train
tracks, frozen arm (needs a small `--train-fraction` flag). If AUROC still rises
between 50 % and 100 %, more data is worth getting.

**H3 — training stopped before the plateau. True for the loss, small for
AUROC.** The flattening is the cosine schedule, so a longer run will keep
lowering val NLL. But AUROC has gained ~0.001 per epoch since epoch 5, mostly
from the mix.
*Test:* `--epochs 30` on both arms. The frozen arm isolates the flow itself.
For the unfrozen arm, check `weights/content/cos_init` in `diagnostics.jsonl` to
see whether the mix was still moving at epoch 10.
*Prediction:* frozen gains ≤ 0.005.

**H4 — 20 s windows miss song-level structure. The most promising of the four,
and it should be broadened.** It is the only hypothesis that changes *what* is
modelled rather than how well, and the data says that is what moves AUROC: the
mix moved test50 AUROC by 0.023, the density model by ≤ 0.008. Two separate
parts:

* *Within the window*: time-mean pooling discards the dynamics (above). Mean +
  std pooling over time, or a few sub-window means, would keep some of it. It
  needs a new MERT pass, since the cache holds means only.
* *Across windows*: song-level coherence. Both the training cache and the
  metrics cache already hold 4 windows per song, so per-song features (the
  average of the 4 window vectors, their spread) can be built and scored with no
  MERT pass. **Confound:** windows overlap in short songs (a 60 s song has
  windows at 5, 15, 25 and 35 s), which inflates their similarity, and
  DiffRhythm's songs all have one fixed duration. Song length must not become
  the detector: restrict to songs of at least 100 s, where 4 windows of 20 s
  don't overlap.

### Other explanations

* **The features set the ceiling. The main candidate; H4 is one way to attack
  it.** A 525 k-parameter closed-form Gaussian and a ≈76 M-parameter flow land
  at the same AUROC, and the only thing that clearly moved it was the layer
  mix. The supervised probes of section 13 are the diagnostic that tests it.
* **The flow spends its capacity on structure human and synthetic windows
  share.** Reading 2 is this effect (cf. the Nalisnick et al. caveat in
  `CLAUDE.md`). *Check:* score with `flow − gaussian`, i.e. only what the flow
  adds beyond second order. Both terms are already in `scores.jsonl`.
* **Low-scoring human songs and the min over windows.** At AUROC 0.82 only 34 %
  of synthetic songs are flagged at 5 % human FPR, so the human low tail is
  long. The min over 4 windows penalizes any human song with one odd window,
  and SHS100K holds many live recordings (crowd noise, talking, applause).
  *Checks:* mean aggregation, and listening to the 15 lowest-scoring human songs
  and the 15 highest-scoring synthetic songs.
* **The noise floor.** 300 human songs from 50 works gives a standard error of
  ~0.011–0.015 on the pooled AUROC and ~0.017 per generator. The flow–Gaussian
  difference is inside it. Compare runs with a paired bootstrap.
* **Selection leakage.** Aggregation, score form and song-level features: any
  choice made by looking at MoM AUROC is tuned on the generators. Fix the
  protocol before exploring, e.g. decide on Riffusion and DiffRhythm, report
  Udio and YuE untouched.
* **Codec.** All MoM audio is mp3; all SHS100K audio is YouTube opus/m4a. Part
  of the current separation may be codec rather than generation. Loudness
  *level* is not a cue, although `decode_window` does no loudness normalization
  and MERT's preprocessor has `do_normalize=false`: MERT's first convolution
  has no bias and is followed by a per-channel GroupNorm, which normalizes a
  global gain away (section 13). This matters most for anything supervised
  (section 13), but the flow can flag an unfamiliar codec too.

### Plan, by cost

Most to least likely to improve detection: the features (including H4) > how
window scores are combined and the human low tail > H3 > H2 > H1.

1. **No training.** The existing `mom_eval` folders use test50, which is scored
   once per run, so explore on val50 instead: one `evaluate_mom.py
   --human-split val50 --out-dir .../mom_eval_val50` pass, then `--plot-only
   --aggregate mean --figure ood_mean.png` re-plots for free. Listen to the
   tails; try `flow − gaussian`.
2. **Minutes, no flow training.** Use the closed-form Gaussian as a stand-in
   for the flow (it tracks it within ~0.01): song-level features from the
   existing caches (H4, across windows), and the supervised probe (section 13).
3. **GPU hours, little or no code.** `--epochs 30` on both arms (H3), the small
   flow (H1), the data-scaling curve (H2).
4. **A new MERT pass, only if step 2 shows signal.** Re-cache with mean + std
   over time, more windows per song or longer windows, and train the flow on the
   winner.

**Status:** none of this has been run yet.

---

## 13. The supervised probes

**Why.** Section 12 left two branches: either the pooled features do not carry
enough human-vs-synthetic information (then work on the features: pooling,
windows, layers), or they do and the likelihood score fails to use it (then
work on the score). Supervised probes test the first branch directly and the
second only indirectly: a probe and a density model do different jobs (see
"What a high diagonal does and does not say about the flow"). They are a
diagnostic and never a detector, since the detector must not see synthetic
music.

### A lower bound, not a ceiling

A linear probe measures how much information a linear boundary can read off
the features, so it bounds that information from below.

* **A high AUROC shows the information is there**, once the codec controls
  below have ruled out the codec.
* **A low AUROC does not show the information is absent.** Two reasons:
  1. *The boundary may be nonlinear.* One hyperplane has to put human music on
     one side and the synthetic class on the other. If generators differ from
     human music in different directions (one too clean, another too noisy),
     no single hyperplane separates them all, although each is separable on
     its own. The flow has no such limit: it flags whatever falls outside the
     human distribution, in any direction. A probe with a hidden layer would
     tighten the bound (not implemented).
  2. *A low score on a held-out generator may be a transfer failure, not a
     missing signal.* A probe trained on generators A, B and C learns the cues
     that separate *those* from human music. If D differs from human music in
     some other way, the probe scores D poorly even if the information that
     separates D is in the features: the probe never had a reason to use it.
     The flow does not need cues shared across generators, only that each
     generator falls outside the human distribution. A held-out generator
     therefore tests something stricter than what the detector needs.

The first version of this section read a held-out AUROC near the flow's as
"the information is not in these features". Reason 2 makes that reading
wrong, and it is why the design below replaced leave-one-generator-out with one
probe per generator.

### What a high diagonal does and does not say about the flow

The probe and the flow do different jobs:
* *The probe* is told which windows are synthetic. It searches for the one
  direction along which the generator differs from human music.
* *The flow* is never told. It scores how typical a window is under the human
  distribution, over all 1,024 dimensions at once.

A high diagonal shows that the two distributions differ in the pooled features.
It does not show that a score built without synthetic examples can find the
difference.

**A textbook case.** Take whitened human features N(0, I) in d dimensions, and a
generator that is the same distribution shifted by a vector of length Δ (the
Mahalanobis distance between the class means).

* *The best linear probe* projects onto the shift and reaches AUROC Φ(Δ/√2).
* *A perfect density model* computes the exact human log-likelihood, −½‖x‖².
  - A synthetic window scores Δ²/2 lower on average.
  - But human scores themselves spread with standard deviation √(d/2), because
    every dimension adds its own noise.
  - The resulting AUROC is about Φ(Δ²/(2√(d + Δ²))).

| Δ | probe | perfect density model (d = 1,024) |
|---|---|---|
| 2.0 | 0.921 | 0.525 |
| 2.9 | 0.980 | 0.552 |
| 4.0 | 0.998 | 0.598 |
| 6.0 | 1.000 | 0.710 |
| 8.3 | 1.000 | 0.851 |

A simulation gives 0.549 at Δ = 2.9. Same features, same information, a perfect
model on each side, yet 0.98 against 0.55. The gap is the cost of not knowing
where to look. The likelihood adds up the human variability of all 1,024
dimensions, while the generator's deviation lives in a few. To score 0.85 (about
what the flow gets), a pure shift would have to be so large that the probe is
perfect.

**Reading the textbook case** (added 2026-10-25, in answer to the user's
questions: what Φ is, why N(0, I) when the real features are not, and how
1,023 of 1,024 dimensions can carry no deviation).
* *Φ* is the standard normal CDF. AUROC is the probability that a random human
  window scores as more human than a random synthetic one. If both scores are
  Gaussian, so is their difference, and
  AUROC = Φ(gap between the score means / √(sum of the two score variances)).
  That is the only reason Φ appears.
  - *Probe:* the score is the coordinate along the shift. Human N(0, 1),
    generator N(Δ, 1): gap Δ, variance 2.
  - *Density:* the score is ‖z‖². Human: d terms of mean 1 and variance 2, so
    mean d, variance 2d. Generator: mean d + Δ², variance 2d + 4Δ². Gap Δ²,
    variance 4(d + Δ²). The signal grows with Δ², the noise with √d.
* *"Whitened"* means rotated onto the human principal components and divided
  by each component's standard deviation: z = Λ^(−½) Uᵀ (x − μ), where
  Σ = U Λ Uᵀ is the human covariance. Then Cov(z) = I, and Euclidean distance
  in z is Mahalanobis distance in x, so Δ is in human standard deviations
  along the shift.
* *What N(0, I) assumes, and what it does not.*
  - *Mean 0 and covariance I assume nothing.* Whitening gets any distribution
    there. The Gaussian baseline does it implicitly: its log p is
    const − ½‖z‖², exactly the toy's score. E‖z‖² = d holds for any
    distribution.
  - *The Gaussian shape is an assumption.* Whitened features are uncorrelated,
    not independent or Gaussian. The shape sets only the human spread, 2d.
    Human windows that are unusual in many directions at once spread wider,
    which makes dilution worse. Checkable: the variance of ‖z‖² over human val
    windows against 2,048.
  - *"The generator is the human cloud, shifted" is the strongest assumption.*
    Real generators also differ in spread and shape.
  - *Why a toy this crude is enough.* Its job is a counterexample: a perfect
    density model and a saturated probe can coexist, so "probe ≫ flow" does
    not mean the flow is broken. And the flow scores within 0.01 AUROC of the
    Gaussian (section 11), whose score is the toy's. The toy does not give the
    real Δ; the dilution diagnostic below measures that.
* *Directions, not coordinates.* N(0, I) looks the same in every rotated basis.
  Rotate so the first axis points along the shift: there the generator is
  N(Δ, 1), and along the other d − 1 axes it is N(0, 1), identical to human
  music. A pure shift is always exactly one direction. That says nothing about
  the MERT coordinates: a shift spread over all of them makes every coordinate
  informative. *Simulated:* Δ = 8.4 spread evenly over d = 1,024 (every
  coordinate shifted by 0.26 human std), 20,000 draws per class:
  - any single coordinate: 0.577;
  - the probe, all coordinates with equal weight: 1.000;
  - coordinate 1 minus coordinate 2, a direction orthogonal to the shift:
    0.502;
  - the density, ‖z‖²: 0.857, the same as with the whole shift on one
    coordinate, because ‖z‖² does not depend on how the axes are oriented.

  Every feature carries signal, and 1,023 of the 1,024 directions carry none.
  The density cannot tell which direction is the one, so it pays for the other
  1,023. The probe is told.

**It also runs the other way.**
* *More spread:* a generator with the same mean as human music but more spread
  (noisier, more erratic) lands in the human tails. A density model flags it,
  while no linear probe can separate two distributions with equal means.
* *Less spread:* a generator with less spread sits in the dense core and can
  score as *more* human than human music. That is the pathology `log p(content)`
  showed (section 10).

So neither AUROC bounds the other.

**What the comparison can say.**
* *Probe ≫ flow:* the information is in the pooled features, so pooling has not
  erased it. What fails is reaching it without labels. There are two levers:
  - a score less diluted by the dimensions where human music just varies, e.g.
    likelihood ratios against a background model, typicality tests, or scoring
    subsets of components (choices to be made on a dev generator, not on the
    reported ones);
  - features with fewer such nuisance dimensions.

  Section 14 ("The two levers in detail") explains both. It does not promise that any human-only score will reach the probe's number.
* *Probe ≈ flow, both modest:* even a labelled linear readout does no better, so
  more information in the features (temporal statistics, more windows) is the
  likelier lever, with the lower-bound caveat.
* *Flow ≫ probe:* the generator differs in spread or shape rather than location,
  which a linear probe cannot see.

**Measuring the dilution** (it needs only the caches; implemented as
`scripts/dilution_diagnostic.py`, see section 14, "Diagnosing it").
* *Predict the Gaussian's AUROC:* compute Δ between the generator's and human
  mean pooled features under the human covariance, and plug it into the formula
  above. That predicts the Gaussian baseline's AUROC if the generator were a pure
  mean shift.
  - Observed ≈ predicted: dilution explains the whole gap.
  - Observed higher: the generator also differs in spread, which the density
    sees and the probe does not.
  - Observed lower: the generator is more concentrated than human music.
* *Locate the shift:* splitting Δ² over the human principal components shows
  whether the shift sits in high-variance directions, which are hard for any
  density score, or in low-variance ones, where the Mahalanobis term already
  amplifies it.

### Design

* **Model** (`src/models/mert_probe.py`). The MERT-only flow's input: the 25
  pooled hidden states of a window, each layer standardized by fixed human
  training statistics, mixed by 25 trainable softmax weights (start uniform, or
  from `--mix-checkpoint`), then one linear layer → logit.
* **Synthetic training data** (`scripts/cache_pooled_mom.py`). Same windows and
  pooling as every other cache. Per generator, songs are taken in
  `evaluate_mom.py`'s deterministic order, the first 300 are skipped (those are
  the evaluation songs at the default `--per-source 300`, seed 0), and the next
  2,000 are cached. All four generators go in one cache.
* **One probe per generator** (`scripts/train_mert_probe.py`). By default, four
  probes, each human vs. one generator. Human = the SHS100K train cache;
  synthetic = that generator, split by song into 90 % training and 10 %
  validation (a generator's split is the same in every probe). Batches are half
  human, half synthetic. Each probe's best epoch is chosen on val50 human
  against its own generator's validation songs only, and test50 is refused as
  `--val-cache`. The other generators' validation songs are logged every epoch
  as `transfer/auroc/{g}`, to watch transfer while the probe fits, never to
  choose an epoch. A comma-separated entry trains one probe on a set:
  `riffusion,diffrhythm,yue` is the old leave-Udio-out probe, all four the
  joint probe.
* **Evaluation: a 4 × 4 matrix** (`scripts/evaluate_mert_probe.py`). Rows are
  probes, columns the generator scored: test50 human against 300 songs per
  generator, sampled and windowed as `evaluate_mom.py` does, so every cell sits
  next to the flow's number on the same songs. Min and mean aggregation,
  bootstrap intervals that resample human songs by work, and the share flagged
  at 5 % FPR.
  * **The diagonal is separability:** can human music be told apart from
    generator G at all, on G songs the probe never saw? This decides features
    vs. score, because it is what the flow needs.
  * **The off-diagonal is transfer:** do G's cues also separate H?

### The codec shortcut and its controls

**The problem.** Every MoM file is mp3, each generator with its own settings.
Every SHS100K file is YouTube opus or AAC. A human-vs-G probe can score near
1.0 by recognizing G's mp3, if that signature survives into pooled MERT
features. A high diagonal would then say nothing about generation.
Leave-one-generator-out does not protect against this either, since the
held-out generator is mp3 too.

**What reaches MERT.**
* *Bandwidth:* audio is resampled to 24 kHz first, so nothing above 12 kHz
  survives. The lowpass cutoffs that tell encoders apart at 16–20 kHz are gone.
  Quantization noise, pre-echo and band-limited holes below 12 kHz remain.
* *Level:* the overall level does not matter. MERT's first convolution has no
  bias (`conv_bias: false`), and a per-channel GroupNorm follows it
  (`feat_extract_norm: "group"`), so a global gain is normalized away.
* *Dynamics:* compression, limiting and clipping change the waveform's shape and
  do reach MERT. That is production style, which the detector is meant to see.
  A generator's fixed mastering chain could still act as its fingerprint.

**Three controls.**

1. **Measure the formats** (`scripts/codec_report.py`). ffprobe on 50 songs per
   source reads codec, sample rate, channels, bitrate and duration, plus the
   share of the most common bitrate and duration. This shows how fixed each
   generator's format is, and the script prints the settings controls 2 and 3
   need.
2. **One common codec for both classes** (`--codec`, `src/data/codec.py`).
   * *What it does:* every window of both classes is re-encoded through the same
     chain (e.g. `mp3:64k`) before MERT, in training and in evaluation. The
     caches involved: `cache_pooled_mert.py --codec` for a human train subset
     (`--max-tracks 8000` is plenty for a probe) and for val50,
     `cache_pooled_mom.py --codec`, and the evaluation cache.
     `train_mert_probe.py` refuses caches whose chains differ.
   * *Why it helps:* the last codec is then identical on both sides, so its
     settings carry no label. If the diagonal survives, the probe found
     something other than the bitrate.
   * *Setting:* the chain should sit below the lowest bitrate of any source, so
     that its artifacts dominate.
   * *Residual risk:* traces of the earlier codec survive under the new one
     (double compression). Control 3 measures them.
3. **The codec counterfactual** (`evaluate_mert_probe.py --codec-check SPEC`).
   * *What it does:* asks the trained probe directly. The same test50 songs are
     scored twice, as they are and re-encoded with SPEC before the evaluation
     chain. The music is identical; only the codec history differs.
   * *SPEC = generator G's own settings* asks: does human music in G's mp3
     look like G to probe G?
   * *SPEC = YouTube's (e.g. `opus:160k`)* asks the reverse: do G's songs in
     YouTube's codec look human?
   * *Reported per probe and source:*
     * the shift AUROC between the as-is and re-encoded versions (0.5 = the
       probe ignores the codec);
     * the share of re-encoded songs flagged at the as-is 5 % human threshold.
       For human songs, that share is the false-positive rate the codec alone
       induces.

**Reading the controls together.**

| original audio | common codec | counterfactual | reading |
|---|---|---|---|
| diagonal high | diagonal stays high | shift ≈ 0.5 | the probe separates something other than the codec |
| diagonal high | diagonal falls | shift ≫ 0.5 for the original-audio probe | the original diagonal was largely the codec |
| diagonal high | diagonal falls | shift ≈ 0.5 | the common codec masks real cues too; try a higher bitrate |
| diagonal low | — | — | a linear readout cannot separate them; not proof the information is absent |

**Reading the diagonal against the flow**, once the controls pass (flow, test50,
unfrozen arm: Udio 0.765, Riffusion 0.867, DiffRhythm 0.853, YuE 0.938):

| result | reading |
|---|---|
| diagonal (common codec) well above the flow | the information is in the pooled features but a human-only score does not reach it. Look at how it is diluted (above) before concluding a better score exists |
| diagonal ≈ the flow | even with labels, a linear readout does no better → the features (pooling, windows) are the likelier limit, subject to the lower-bound caveat |
| diagonal below the flow | the generator differs in spread or shape, which the density sees and a linear probe cannot |
| off-diagonal ≪ diagonal | each generator is separated by its own cues. That is fatal for a supervised detector, not for the density detector, as long as the diagonal is high |

**Two more caveats.**
* *The flow is exposed too.* It never trains on synthetic music, but a
  human-only density can still find mp3 atypical, so part of its 0.856 may be
  the codec. The same `--codec` evaluation caches could measure it. Designed in
  section 15 (`scripts/evaluate_mert_flow.py`). Measured 2026-10-24: the
  flow's counterfactual is clean (section 15, findings).
* *Prompt groups.* If MoM holds several songs generated from one prompt or
  lyric, a split by song puts near-duplicates on both sides and inflates the
  diagonal. Split by prompt group if the metadata allows. Not implemented.

**Run order.**

```bash
python scripts/codec_report.py --data-root $DATA --bucket $BUCKET
# original audio
python scripts/cache_pooled_mom.py --out-dir $CACHE/mom --bucket $BUCKET
python scripts/train_mert_probe.py --train-cache $CACHE/train --val-cache $CACHE/val50 --mom-cache $CACHE/mom
python scripts/evaluate_mert_probe.py --checkpoints checkpoints/mert-probe/*/best.pt \
    --data-root $DATA --bucket $BUCKET --codec-check <each generator's settings> opus:160k
# common codec (pick the chain from codec_report.py)
python scripts/cache_pooled_mert.py --split train --max-tracks 8000 --codec mp3:64k \
    --out-dir $CACHE/train-mp3-64k --data-root $DATA
python scripts/cache_pooled_mert.py --split val50 --codec mp3:64k --out-dir $CACHE/val50-mp3-64k --data-root $DATA
python scripts/cache_pooled_mom.py --codec mp3:64k --out-dir $CACHE/mom-mp3-64k --bucket $BUCKET
python scripts/train_mert_probe.py --train-cache $CACHE/train-mp3-64k \
    --val-cache $CACHE/val50-mp3-64k --mom-cache $CACHE/mom-mp3-64k
python scripts/evaluate_mert_probe.py --checkpoints checkpoints/mert-probe-mp3-64k-44100-2/*/best.pt \
    --data-root $DATA --bucket $BUCKET --codec-check <each generator's settings>
```

**Status:** leave-one-out code written 2026-10-17 and replaced the same day by
the per-generator matrix and the codec controls. Common-codec arm run
2026-10-18 (findings below). The original-audio arm has not been run.

### Findings (2026-10-18, common codec `mp3:64k:44100:2`)

Run per `docs/probe_runbook.md`, with every window of both classes, in training
and in evaluation, through `mp3:64k:44100:2`. test50 human: 300 songs from 50
works, against 300 songs per generator. No evaluation song was in a training
cache.

**The matrix** (AUROC, song score = min over windows, * = trained on):

| probe ↓ / scored → | udio | riffusion | diffrhythm | yue |
|---|---|---|---|---|
| udio | **0.999*** | 0.968 | 0.981 | 0.960 |
| riffusion | 0.909 | **1.000*** | 0.979 | 0.993 |
| diffrhythm | 0.936 | 0.993 | **1.000*** | 0.954 |
| yue | 0.951 | 0.999 | 0.991 | **1.000*** |
| *flow, original audio* | *0.765* | *0.867* | *0.853* | *0.938* |

* *Mean aggregation:* the same picture (transfer mean 0.973, against 0.968
  with min).
* *Flagged at 5 % human FPR (min):* 100 % on the diagonal, 65–100 % off it.
  The lowest is Riffusion's probe on Udio.
* *Intervals:* the diagonal's are [1.00, 1.00]. The widest transfer interval is
  Riffusion → Udio, [0.88, 0.94].

**The codec counterfactual.** Each spec was applied before the common chain.
Cells are the shift AUROC between the as-is and re-encoded versions, min
aggregation.

| prepended | human column, all four probes | generator columns |
|---|---|---|
| `mp3:320k:48000:2` | 0.50; flagged 5–6 % | 0.50; flagged unchanged |
| `mp3:128k:44100:2` | 0.47–0.55; flagged 3–7 % | 0.28–0.51, i.e. toward *human*; flagged mostly unchanged, Riffusion's probe on Udio 65 → 51 % |
| `mp3:128k:48000:2` | 0.54–0.55; flagged 6–8 % | 0.49–0.54; flagged within 5 points |
| `opus:137k:48000:2` (YouTube's) | 0.50–0.52; flagged 4–6 % | 0.49–0.52; flagged unchanged |

Every human cell is clean under every generator spec, so the reading does not
depend on which spec belongs to which generator.

**Readings.**

1. **The codec is not what the probes use.**
   * Human music given a generator's mp3 history is not flagged: shift ≤ 0.55,
     flagged ≤ 8 % against 5 %.
   * Generator songs given YouTube's opus history do not look more human
     (0.49–0.52).
   * With both classes under one codec, the diagonal is 1.000.

   This is the first row of the controls table.
2. **One linear direction separates each generator from human music almost
   perfectly, and it is largely shared.**
   * Transfer is 0.909–0.999 (mean 0.968): what separates one generator from
     SHS100K separates the others too.
   * Udio is the hardest target from the other three probes (0.909–0.951), as
     it is for the flow (0.765).
   * The transfer cells cannot benefit from near-duplicate songs within a
     generator, and they already exceed 0.9. So the 1.000 diagonal is not an
     artifact of splitting by song.
3. **The flow's ceiling is not missing information in the features.**
   * As argued above, this does not mean a human-only score can reach 1.000. It
     means the bottleneck is reaching the information without labels.
   * The probe saturates, so it cannot say how large the shift is. The dilution
     diagnostic has to compute that directly before saying how much of the
     flow's gap is dilution.
4. **One unexplained sensitivity.**
   * An extra `mp3:128k:44100:2` pass moves *generator* songs toward human under
     every probe, most under Riffusion's probe (0.28 on Riffusion's own songs).
     Human songs do not move.
   * The 48 kHz pass at the same bitrate and the opus pass do neither.
   * It barely changes what gets flagged, so it does not threaten reading 1.
     But the probes respond to some property of synthetic songs' codec
     history, and the transfer cells are fragile to that re-encode.
     Mechanism unknown.

**What this does not settle: generation or dataset.** The codec is ruled out,
but SHS100K and MoM differ in more than how the audio was made.
* SHS100K is YouTube covers, many of them live or amateur recordings, spread
  over decades.
* The MoM generators produce recent, polished, studio-like songs from their own
  prompt distribution.

A direction that separates one dataset from the other would also transfer
across generators. To attribute the separation to generation, score the same
probes on human music matched to MoM in production (recent studio releases).
If they flag it, the probes measure domain rather than synthesis. The flow is
exposed to the same confound: part of its 0.856 may be domain.

**Next.**
* *The dilution diagnostic:* per generator, Δ under the human covariance, the
  Gaussian's predicted vs. observed AUROC, and Δ² split over the principal
  components. Caches only.
* *A production-matched human set,* scored by the probes and the flow.
* *The flow on `mp3:64k` audio:* this measures its codec exposure and gives a
  like-for-like comparison with this matrix. Designed in section 15.

Section 14 orders these together with the tests of the two proposals that
followed from this result.

---

## 14. Swamped, not missing: what the probes imply, and two proposals

A discussion, not a run (2026-10-20). It records:
* why section 13's result points at the *shape* of the representation rather
  than at how much information it holds;
* how to check that;
* what the two levers named in section 13 mean: a less diluted score, and
  features with fewer nuisance dimensions;
* the two proposals for changing the flow's input: better disentanglement, and
  a convolutional autoencoder on the unpooled MERT sequence.

Nothing here has been run.

### The question

Section 13 found that one linear direction separates every MoM generator from
human music almost perfectly in the pooled MERT features. The human-only flow
on the same features reaches 0.765–0.938.

**Two conclusions are tempting, and neither follows.**
* *"The features have the information, so fix the flow."* Section 13 already
  says why not: a probe is told where to look and a density model is not. A
  supervised readout succeeding says nothing directly about a human-only score
  succeeding.
* *"So the features are not good enough and must be made richer."* The features
  do have to change (below). But the evidence says how, and "richer" is not it.

**A correction to the earlier framing.** Sections 12 and 13 split the problem
into "features or score". That split is too coarse. It hides the case that
fits the evidence: the information is present but outweighed. That case is
fixed by removing variation, from the features or from the score. Adding
information does not fix it, and neither does a better density model on the
same features.

### Why the information is swamped, not missing

Two diagnoses fit a flow stuck near 0.85:
* **Missing.** The pooled features do not hold enough human-vs-synthetic
  information.
  - Prediction: even a supervised readout is modest.
  - The lever: add information, via less pooling, temporal statistics, more
    context, or another backbone.
* **Swamped.** The information is there but small next to the variation among
  human songs that has nothing to do with the task: which composition, genre,
  arrangement, singer, live or studio, recording quality, decade.
  - A density model trained on human music has to spread its probability over
    all of that variation. A synthetic window is flagged only if it falls
    outside it.
  - The lever: remove the irrelevant variation, from the features or from the
    score.

The evidence for swamped:

1. **The probes rule out missing.**
   * With both classes through one codec, the diagonal is 0.999–1.000 and the
     transfer cells 0.909–0.999 (section 13).
   * A linear readout separates every generator on exactly the features the
     flow sees.
   * Missing predicts probe ≈ flow. We observe probe ≫ flow.
2. **A better density model on the same features does not help.**
   * The flow lands within 0.01 of a closed-form full-covariance Gaussian
     (0.856 vs 0.849, section 11).
   * By epoch 10 it led the Gaussian by 0.20 nats/dim of likelihood but only
     0.008 AUROC (section 12).
   * The one thing that clearly moved AUROC was the layer mix, i.e. the input
     (0.023 on test50).
   * So on this input the human-only score is already about as good as a
     density model gets. The input has to change.
3. **The numbers have the shape dilution predicts.**
   * In the textbook case of section 13 (whitened human N(0, I) in d
     dimensions, generator shifted by Δ):
     - a probe reaches Φ(Δ/√2);
     - a perfect density model reaches about Φ(Δ²/(2√(d + Δ²))).
   * Solving the second formula for the flow's observed AUROCs at d = 1,024:

| generator | flow AUROC | equivalent shift Δ | probe AUROC that Δ implies |
|---|---|---|---|
| udio | 0.765 | 6.9 | 1.000 |
| riffusion | 0.867 | 8.6 | 1.000 |
| diffrhythm | 0.853 | 8.3 | 1.000 |
| yue | 0.938 | 10.2 | 1.000 |

   * A pure shift of 7–10 whitened units would produce both observed numbers
     at once: a saturated probe and a flow at 0.77–0.94.
   * This is consistency, not proof. Other configurations fit too, e.g.
     generators that differ in spread. The dilution diagnostic below measures
     Δ directly instead of inferring it.

**What the toy model says about the fix.** Three steps:
1. Take the Δ that the table above infers from a flow AUROC at d = 1,024 (8.4
   for the pooled 0.856, 6.9 for Udio).
2. Score only d of the 1,024 directions, and assume every dropped direction is
   nuisance. The direction that holds the shift is kept, so Δ does not change.
3. Recompute the formula for smaller d. The gap between the class means of
   ‖z‖² stays Δ² ≈ 70 in every column. Only the human spread, √(2d), shrinks.

| dimensions d the density covers | 1,024 | 512 | 256 | 128 | 64 |
|---|---|---|---|---|---|
| Δ = 8.4 (pooled flow, 0.856) | 0.856 | 0.927 | 0.974 | 0.994 | 0.999 |
| Δ = 6.9 (Udio, 0.765) | 0.765 | 0.842 | 0.913 | 0.963 | 0.988 |

* Every column holds the same information.
* Removing dimensions that carry human variation but no signal raises the
  detector.
* Adding dimensions lowers it, unless they bring signal faster than variation:
  Δ² must grow faster than √d.
* d counts directions, not MERT coordinates. It is the one direction that holds
  the shift, plus d − 1 directions along which generators are distributed as
  human music is (section 13, "Reading the textbook case"). Every coordinate
  can carry part of the shift.
* The table is an oracle bound under the toy's assumptions, not a forecast.
  Without labels, nobody knows which directions are nuisance. In the real
  features they need not form a subspace that a projection can remove.
* *Refuted by the data (section 16).* Observed AUROC is flat in the number of
  components kept. Human score noise is 9–14× what the toy assumes, and it is
  shared across directions rather than independent, so removing directions
  does not remove it.

**What the probes bought.**
* They decided between the two diagnoses, which call for opposite work. A
  diagonal near 0.85 would have meant missing.
* They ruled out the codec as what separates the classes.
* They showed the separating direction is largely shared across generators.
  That is good news for unseen generators, if the direction is synthesis
  (below).

**What "swamped" does not claim.**
* *That a human-only score can reach the probe's 1.000.* The probe is told where
  to look; no human-only score is.
* *That the separation is synthesis.* Section 13's open confound applies to the
  probes and the flow alike: SHS100K and MoM differ as datasets. If the shared
  direction is "YouTube covers vs. polished studio output", making it easier to
  see makes the confound easier to see too.

### Diagnosing it

All three use existing outputs; none trains a model.

1. **The dilution diagnostic** (caches only; specified in section 13). Per
   generator:
   * *Δ, and the Gaussian AUROC it predicts against the one observed.* Δ is the
     distance between the generator's mean and the human mean, under the human
     covariance (the shrunk covariance of the Gaussian baseline).
     - Observed ≈ predicted: dilution explains the gap, and swamped is
       confirmed.
     - Observed above: the generator also differs in spread, which helps the
       density.
     - Observed below: the generator sits in the human core, more concentrated
       than human music. Part of the problem is then the likelihood score
       itself, not dilution; consider typicality or two-sided scores.
   * *Δ² split over the human principal components*, sorted by human variance.
     - Concentrated in a few high-variance components: projecting onto them
       (PCA) should raise the density AUROC, and any compression that keeps the
       largest variation also keeps the signal.
     - Concentrated in low-variance components: anything trained to reconstruct
       will drop it. The Mahalanobis term already amplifies it.
     - Spread thinly over hundreds of components: no projection helps.
       Removing the irrelevant variation then needs outside knowledge of what
       is irrelevant; covers say what content is (proposal 1).
   * *Selection.* Choosing components by their share of Δ² uses synthetic
     labels. That is fine for diagnosis. For a detector, fix the choice on a
     dev generator and report the others untouched (section 12, "Selection
     leakage").
   * *Implemented 2026-10-25, not yet run:* `scripts/dilution_diagnostic.py`.
     It needs a flow checkpoint and an evaluation cache, and runs no MERT.
     Writing it changed the specification in three places:
     - **Window level, not song level.** The toy predicts the AUROC of single
       windows. The first table of "Why the information is swamped" inferred Δ
       from the flow's song-level AUROCs, with min over 4 windows. So the
       script compares predicted and observed at window level, and prints the
       song-level numbers only as a reference.
     - **The toy's d = 1,024 is corrected for shrinkage.** The Gaussian's
       covariance is (1 − s) R + s I. Along a principal component with
       λ_R ≪ s, the whitened training variance is r = λ_R / λ_C < 1, so that
       component adds less than one unit of noise. The noise that dilutes is
       d_eff = Σ r², not F. If many components sit under the floor, the toy
       overstated dilution, and the Δ values in that table are too large. The
       script prints d_eff, and the plain toy formula next to the corrected
       one.
     - **Unbiased Δ.** A plug-in ‖mean‖² is biased upward by about
       F / (effective sample size). The four windows of a song are
       correlated, so the script uses a U-statistic over pairs of distinct
       songs (distinct works on the human side). The bootstrap resamples
       works and songs, and re-estimates Δ in every resample.

     It also prints the moments of ‖w‖². For a generator,
     mean − Σr ≈ Δ² + spread, so "observed above / below predicted" can be
     traced to the generator's spread, or to held-out human music sitting
     off the training distribution. Concentration over components is
     cross-fitted, because ranking components by a noisy estimate of their
     own share overstates concentration.
2. **The work share of the human score variance.** It tests the premise of
   proposal 1; see below.
3. **A production-matched human set** (section 13). It tests whether the
   separation is synthesis at all. It matters before either proposal: both
   would sharpen a dataset direction as readily as a synthesis one.

### Fixing it: three places to remove variation

Cheapest first:
* **In the score, on the same features.** Likelihood ratios against a
  background model, typicality tests, a density over a subset of components.
  These need no new features, but each choice is tuned on the generators
  unless it is made on a dev generator.
* **In the features, by conditioning: better disentanglement** (proposal 1).
  Modelling p(style | content) takes content variation out of the score.
* **In the features, by a different compression: the convolutional
  autoencoder** (proposal 2). A learned summary of the whole sequence replaces
  the time mean.

### The two levers in detail: what "diluted" means

Added the same day, in answer to a question. Section 13's "probe ≫ flow" reading
names two levers in one line each:
* "a score less diluted by the dimensions where human music just varies, e.g.
  likelihood ratios against a background model, typicality tests, or scoring
  subsets of components";
* "features with fewer such nuisance dimensions".

This subsection and the next two say what each phrase means. They use section
13's textbook case throughout (whitened human N(0, I) in d = 1,024 dimensions).
Numbers marked *simulated* come from 20,000 draws per class in that toy, not
from our data.

**What the likelihood adds up.** Take the Gaussian baseline, rotate the
standardized features onto the human principal components, and divide each by
its standard deviation. Call the coordinates z₁ … z_d. Then

```text
log p(x) = const − ½ (z₁² + z₂² + … + z_d²)
```

One term per direction of human variation, all with the same weight. The flow
is not a sum of independent terms, but it scores within 0.01 AUROC of this
Gaussian (section 11), so the picture applies to it.
* *Human windows.* Every term is noise of the same size: each zᵢ² averages 1,
  with variance 2. The sum spreads by √(d/2) ≈ 23 nats.
* *Synthetic windows.* A window that departs from human music in a few
  directions changes only those few terms.

So the score is a few terms that carry the signal plus many that carry only
noise. **"Diluted" means the signal terms are added to the noise of every other
direction.** With a shift of Δ = 2.9 along one direction:
* that one term alone separates at 0.98;
* summed with 1,023 terms of pure noise, it separates at 0.55 (section 13).

**What "the dimensions where human music just varies" are.** Directions along
which human windows differ for reasons unrelated to being human: which
composition, key, tempo, genre, language, singer, live or studio, recording era.
Along such a direction the generators are distributed as human music is. Its
term therefore:
* adds noise to every score and signal to none;
* produces the false positives. A human song in a rare genre, or a live
  recording with crowd noise, is unusual along many of these directions at
  once, and the sum reads "unusual" as "synthetic". The human low tail, which
  sets the AUROC, fills with songs that are rare in irrelevant ways.

**Two effects, and the second is easy to miss.**
1. *Count.* After whitening, every direction adds the same unit of noise,
   whatever its raw variance. What hurts is the number of directions that
   carry no signal.
2. *Scale.* A deviation is measured in units of the human spread along its
   direction, as the model sees that spread. Along a direction where human
   music varies a lot, a synthetic deviation is small in whitened units, however
   clear it would be against a narrower reference. An exact joint density
   already measures each deviation against the spread left after everything
   else in the window is known. A Gaussian on entangled features does not, when
   that dependence is nonlinear.

**Why the probe does not suffer.** The probe scores w · x, with w along the
shift (for two Gaussian classes, Fisher's Σ⁻¹(μ_G − μ_H)). Every direction
orthogonal to the shift, in the whitened metric, gets weight zero, so the
nuisance never enters its score. It can do that because it was told where the
generator is. The density model gives every direction weight one, because it
was not.

**The reference point: the ideal score.**
* *What it is.* The optimal test between human music and generator G
  (Neyman–Pearson) is the likelihood ratio log p_H(x) − log p_G(x). For two
  Gaussians that differ by a shift, it is exactly the probe's linear score.
* *What we compute instead.* A human-only detector has no p_G. Plain
  log p_H(x) is that ratio with p_G assumed flat. Under a flat p_G, every
  direction along which human music is concentrated counts as evidence,
  nuisance included.
* *What the remedies do.* Each of the three score-side remedies below replaces
  "assume nothing about generators" with an assumption. Each assumption is a
  bet about where generators deviate. That is why each involves a choice, and
  why the choice must be made on a dev generator and not on the reported ones
  (section 12, "Selection leakage").

### Lever 1: a less diluted score, on the same features

**Likelihood ratio against a background model.** Score

```text
score(x) = log p_human(x) − log p_background(x)
```

where p_background is a second model, also trained without synthetic music. It
should capture the nuisance variation but not the fine structure that sets
human music apart.
* *What cancels.* Along directions both models describe alike, the two terms
  are equal and cancel. What survives is where the human model knows something
  the background does not.
* *Why it approaches the ideal.* The background stands in for the missing p_G.
  It is a good stand-in wherever generators resemble human music. The premise
  is the one section 12 used to explain why the flow's gain was shared:
  generators were trained on human music and reproduce its coarse statistics
  first.
* *Where it comes from.* Ren et al. (2019, "Likelihood ratios for
  out-of-distribution detection") train the background on inputs perturbed to
  destroy their semantics while keeping population-level statistics. Serrà et
  al. (2020, "Input complexity and out-of-distribution detection with
  likelihood-based generative models") use a generic compressor as the
  background. Both target the failure seen here: a likelihood dominated by
  statistics that in-distribution and OOD data share.
* *Backgrounds available here:*
  - **The Gaussian, as background to the flow.** `flow − gaussian` keeps only
    what the flow models beyond second order. Both terms are already in
    `scores.jsonl`, and section 12 ("Other explanations") proposed it.
    Section 12's accounting predicts it is weak, since the flow's extra
    likelihood was shared by both classes, but it costs nothing.
  - **The content model, as background to the joint.**
    log p(style | content) = log p(style, content) − log p(content). This is
    the project's own score. Section 10 compared the two: going from the joint
    (α = 1) to the conditional raised AUROC from 0.637 to 0.703. Proposal 1 is
    this lever with a better background.
  - **The unconditional style model, as background to the conditional.**
    log p(style | content) − log p(style), the sanity check `CLAUDE.md`
    proposes. It cancels "this style is common" and keeps "this style is
    common *for this content*".
  - **A coarse model of the same features**, e.g. a Gaussian on the top-k
    principal components. For a Gaussian the components are independent, so
    this ratio equals the density of the remaining components alone. It is the
    subset score below.
* *How it fails.* The ratio is only as good as the match between the two models
  on the nuisance.
  - Where the background misses nuisance variation that the human model has,
    the ratio puts that nuisance back.
  - Where the background also holds the signal, the ratio cancels the signal.
  - A background fitted to human music *from another source* makes the ratio
    reward "looks like SHS100K". That is the dataset confound of section 13.

**Typicality tests.** A density model's score is one-sided: low log p means
synthetic. In high dimensions that rule fails in one direction.
* *Where samples live.* Samples from a high-dimensional distribution are not
  near its mode. For N(0, I) in d dimensions, ‖z‖² concentrates around
  d ± √(2d): a thin shell away from the centre. A typical human window has a
  log p near the human average, not near the maximum.
* *The failure.* Take a generator with less variation than human music (too
  clean, too regular, an average of its training data). It sits inside the
  shell, closer to the mode, and gets a *higher* log p than real human windows.
  A one-sided score ranks it as more human than human. Section 10 saw this:
  log p(content) was below chance (0.34–0.43). It is the Nalisnick et al.
  (2019) pathology that `CLAUDE.md` cites.
* *The test.* Nalisnick et al. (2019, "Detecting out-of-distribution inputs to
  deep generative models using typicality") flag a window whose log p is far
  from the human average in *either* direction: score = −|log p(x) − m|, with
  m the median human score. In the toy (*simulated*):

| generator | one-sided log p | two-sided typicality |
|---|---|---|
| mean shift, Δ = 8.4 | 0.857 | 0.762 |
| 3 % less spread in every direction | 0.167 | 0.712 |
| 5 % less spread in every direction | 0.052 | 0.895 |

  - *The cost.* Two-sidedness loses power against a generator that falls only
    in the low tail (0.857 → 0.762), because half the false-positive budget
    now goes to the high tail.
  - *The gain.* It rescues a generator that is too concentrated, which the
    one-sided score ranks worse than chance.
  - *What it does not do.* On its own it does not reduce dilution. It changes
    which way the test faces, not what is summed.
  - *The second row is the dilution argument run backwards.* A 3 % change in
    spread is invisible along any one direction. But the sum adds 1,024 small
    deviations coherently, while its noise grows only as √d. The full sum is
    the right statistic for a deviation that is everywhere, and the wrong one
    for a deviation that is somewhere.
* *Several statistics instead of one.* This extension does attack dilution.
  - *How.* Split the sum into partial sums, e.g. ‖z‖² within bands of principal
    components, or one Gaussian log p per MERT layer (the cache holds all 25
    pooled layers). Fit the human distribution of these few statistics. Score
    each window by how atypical its vector of statistics is (Morningstar et al.
    2021, "Density of states estimation for out-of-distribution detection",
    DoSE).
  - *Why it helps.* A deviation concentrated in one band is diluted only by
    that band's noise.
  - *The toy* (*simulated*): Δ = 8.4, either placed inside one of 8 bands of
    128 directions or spread evenly over all of them.

| score | shift inside one band | same shift spread evenly |
|---|---|---|
| full log p, all 1,024 directions | 0.858 | 0.858 |
| the right band only (an oracle) | 0.995 | — |
| 8 bands: sum of squared standardized band statistics | 0.959 | 0.684 |
| 8 bands: the most atypical band | 0.976 | 0.748 |

  - *Reading.* Grouping recovers most of the oracle when the shift is
    concentrated, and loses to the plain sum when it is not. Which case we are
    in is what the dilution diagnostic measures.

**Scoring subsets of components.** Score only some directions and drop the
rest. d falls, and if the deviation lies inside the kept set, Δ does not. This
is the toy table under "Why the information is swamped" read as a score: going
from 1,024 to 128 directions takes the pooled flow's 0.856 to 0.994. Choices
that need no synthetic labels:
* *The top-k principal components* (a density on the PCA projection). The bet:
  generators deviate where human music varies most.
* *The minor components*: the Mahalanobis distance in the directions left after
  the top k, the classic PCA-residual or reconstruction-error score. The bet:
  the large human variation is composition, genre and arrangement, and a
  generation artifact is subtle and low-variance. In the toy, a shift placed in
  the last 128 of 1,024 directions scores 0.995 this way and 0.858 with all of
  them (*simulated*).
* *One MERT layer, or a band of layers*, each with its own Gaussian. The
  25-layer cache allows it, and the layer mix already showed that which layers
  feed the score matters.
* *How it fails.* A shift outside the kept set is lost entirely, not diluted.
  Choosing the subset that holds the shift uses synthetic labels. The dilution
  diagnostic's Δ² split over principal components says which kind of subset
  could work. Fix k, or the band, on a dev generator and report the others
  untouched.

**The three are one idea.** Each replaces the equal weights of log p with a
different weighting:
* a subset sets the weights to 1 or 0;
* a likelihood ratio subtracts the terms the background shares. For Gaussians,
  a ratio against the marginal on some components *is* the score of the
  remaining components;
* a multi-statistic typicality test keeps every term, but judges groups of
  terms against their own human spread instead of pooling them.

None can beat the probe, whose weights come from labels. Each gains exactly as
much as its implicit guess about where generators deviate is right. For this
thesis, a guess grounded in something other than MoM labels (e.g. "content
variation is not the signal", which covers make learnable) is worth more than
one fitted to where MoM's four generators happen to deviate. The goal is unseen
generators.

### Lever 2: features with fewer nuisance dimensions

**What a nuisance dimension is.** A direction, or a nonlinear factor, of human
variation along which generators are distributed as human music is. It does
harm in both ways described above:
* *count:* it adds a unit of noise to every likelihood;
* *scale:* if it runs through the same coordinates as the signal, it widens the
  human spread there and shrinks Δ.

**Why remove it in the features rather than in the score.** Lever 1 can only
remove nuisance that a subset of coordinates or a tractable background model
captures. Much of the nuisance here is neither. Composition is not a linear
subspace of MERT space, and the variation it causes runs through the same
coordinates as the style that carries the signal. A representation can be
trained to remove it, with human-only supervision about what is nuisance.
* *Conditioning* (proposal 1). p(style | content) does not delete the content
  directions. It replaces their total human variance by the variance *within*
  one composition.
  - *Count:* content's own variation is no longer scored.
  - *Scale:* a style deviation that shares coordinates with content variation
    is measured against the narrower within-composition spread, so it is larger
    in whitened units. An exact joint density would already do this. A
    Gaussian or flow on entangled pooled features does it only as far as the
    dependence between style and content is simple enough for it to capture.
  - *Supervision:* covers say which variation is content.
* *A different compression* (proposal 2). The time mean is one fixed choice of
  what to keep. A learned summary could keep fewer nuisance dimensions and more
  signal per dimension. The toy's criterion applies to whatever it produces:
  what matters is Δ² against √d, not how much the representation holds.
  Reconstruction keeps what has the most variance, and that is mostly nuisance
  (composition, arrangement). The masked-prediction objective has to make the
  difference (proposal 2, "What remains open").

**The caveat both levers share.** Removing a dimension is a bet that no
generator deviates along it.
* A generator that gets the style right and the content wrong is invisible to
  p(style | content) by construction. That is why `CLAUDE.md` keeps
  α · log p(content).
* Whether a dimension is a nuisance is an empirical question for each
  generator, and an unseen generator may answer it differently.
* "The signal is in style given content" is a bet the project's hypothesis
  makes on purpose. "The signal is in the minor components" would be a bet
  learned from four generators.

### Proposal 1: better disentanglement, then P(style | content)

How to improve disentanglement is a separate investigation and is not covered
here (cf. section 10). This subsection records only the premise and how to
test it.

**The idea.** Improve the content/style split until the conditional flow of
`CLAUDE.md` is worth returning to. The bet: for a human-only detector, the human
and synthetic distributions of style *given* content are further apart than the
human and synthetic distributions of whole windows.

**The premise, stated precisely.** As a statement about distributions,
conditioning cannot create a difference the joint does not have. By the chain
rule:

```text
KL(p_H(s, c) ‖ p_A(s, c)) = KL(p_H(c) ‖ p_A(c)) + E_{c ~ p_H} [ KL(p_H(s | c) ‖ p_A(s | c)) ]
```

The joint divergence is the content divergence plus the conditional one, so it
is never smaller than the conditional one. What conditioning changes is the
*score's noise*:

```text
log p(s | c) = log p(s, c) − log p(c)
```

* The conditional score is the joint score minus how typical the content is.
* In the swamped picture this is exactly the kind of fix that helps. Suppose
  much of the human variation the joint score has to absorb is content.
  Subtracting log p(c) removes it from both classes and leaves the style
  deviation in place.

The premise is therefore two claims:
1. **A large share of the human score variation is content:** which
   composition, its harmony, its form.
2. **The synthetic deviation is mostly not in content, or not in a form a
   low-likelihood score can use.** If synthetic content is atypical (formulaic
   progressions, generic forms), conditioning throws signal away. The α weight
   in `score = log p(s | c) + α log p(c)` exists for that case.

**What we already know (claim 2).** Section 10 measured log p(content) alone.
* *The result:* it was below chance on every generator (0.34–0.43).
  - Synthetic content does differ, but toward the *typical*, which a
    low-likelihood score reads as more human.
  - For a one-sided score, the content term was therefore worse than noise: it
    masked synthetic songs. Dropping it raised the score from 0.637 to 0.703.
* *What it suggests:* a joint model can hide synthetic songs behind their
  typical content. Conditioning removes that cover.
* *Caveat:* those latents were weak. The encoder's own diagonal Gaussian beat
  its flow, and the MERT-only flow beat it by 0.2. This is one observation on a
  poor representation.

**Testing claim 1 now, without better disentanglement.**
* *The data:* test50 human songs come in groups of covers, about 6 sampled songs
  per work on average. Covers share content and differ in style.
* *The method:* take the per-song human scores the MERT-only flow and its
  Gaussian already wrote to `scores.jsonl`, and group them by work. Compute the
  share of their variance that lies between works: the intraclass correlation,
  ICC(1), from a one-way ANOVA.
* *Readings:*
  - A high share means much of the human spread is "which composition", and an
    ideal conditional score removes it.
  - A share near zero means content is not what makes human songs score low.
    Better disentanglement would then not pay off for detection on these
    features.
* *A rough translation into AUROC.* Suppose a share ρ of the score variance
  disappears from both classes and the class means do not move. The separation,
  in standard deviations, then grows by 1/√(1 − ρ). Starting from the flow's
  0.856, that gives ρ = 0.1 → 0.869, 0.2 → 0.883, 0.3 → 0.898, 0.5 → 0.934.
  This is an upper estimate: conditioning also removes whatever part of the
  deviation is content.
* *Caveats:*
  - Covers of one work also tend to share genre, era and sometimes
    arrangement, which are style. Read the share as an upper bound on the
    content part.
  - With 50 works and about 6 songs each, the estimate is noisy. Bootstrap by
    work.
  - It uses human scores only, so it selects nothing on the generators. val50
    scores would follow the protocol better, if a val50 evaluation exists.

**A stronger test, still without learned disentanglement** (optional; it needs
a feature pass, but no MERT).
* *The test:* a conditional Gaussian of the pooled MERT features given a fixed
  content descriptor, such as window statistics of the beat-synchronous chroma
  the alignment code already computes.
* *How:* closed form. Regress the features on the descriptor and score the
  residual under the residual covariance.
* *Readings:*
  - If conditioning on even a crude descriptor raises the human-only AUROC, the
    premise holds.
  - If not, that is weak evidence against: chroma is a coarse content
    descriptor and carries some timbre.

**What the premise test does not answer:** whether a learned encoder can reach
a content representation good enough to collect the gain. That is the other
investigation.

### Proposal 2: a convolutional autoencoder on the unpooled sequence

**History.** Proposed during the probe design (section 13).
* *The motivation:* a reconstruction objective keeps the high-variance
  directions and can throw away low-variance information the detector needs. A
  second objective would give that information a reason to survive.
* *The first version* paired reconstruction with genre classification. Genre
  was dropped:
  - Genre is among the highest-variance information in MERT, and the time mean
    already holds it, so a genre head reinforces what is already there.
  - A classifier learns to ignore whatever does not help its task, and
    generation artifacts do not predict genre: a Udio rock song is still rock.
    It would push the encoder to discard them.
  - SHS100K has no genre labels.
* *Masked temporal prediction replaced it.*

**The idea.** Trained on human music only:
* *Input:* the unpooled MERT sequence of a 20 s window, 1,500 frames × 1,024
  (the layer mix). The flow currently reads the time mean of this.
* *Encoder:* 1-D convolutions with temporal downsampling to a compact latent.
* *Objectives:* reconstruction of the sequence, plus masked temporal prediction.
  Blocks of frames are hidden and predicted from their context.
* *Then:* the flow trains on the latents in place of the pooled features.

**Why it could work** (the proposer's argument).
* *The time mean is an arbitrary, fixed compression.*
  - It is order-invariant: shuffle the frames and the vector is the same.
  - It discards the within-window variation, 94.7 % of the standardized
    variance of MERT features (section 0).
  - So how the sound evolves over the 20 s never reaches the flow: dynamics,
    transitions, stability of timbre, expressive timing.
  - A learned compression can keep a summary of it at a comparable size.
* *Masked prediction gives structured, low-variance information a reason to
  survive compression.* Reconstruction alone does not: the latent has to carry
  whatever lets the model continue the music.
* *This is where the project's hypothesis says the difference lives.* The style
  `CLAUDE.md` expects generators to sample badly is largely temporal:
  expressive timing, dynamics, articulation. The pooled mean already shows a
  synthetic deviation; the dynamics may hold a larger one.

**A correction to the first assessment.**
* *What it argued:* "An encoder trained on MERT features can only keep or drop
  what MERT already has. The information is already there, so any gain must
  come from dropping irrelevant variation."
* *Why that is wrong here:* the argument holds for an encoder of the *pooled*
  features. This encoder reads the sequence, which holds strictly more than the
  mean. It can give the flow information that its current input lacks.
* *The right bound:* what the encoder can keep is bounded by the full sequence,
  not by the mean.

**What remains open.**
* *Adding information is not the bottleneck by itself.*
  - The mean already separates at 1.000.
  - Under the swamped reading, the autoencoder helps only if the temporal
    information carries a synthetic deviation that is large next to the human
    variation in that same information (Δ² growing faster than √d).
  - Human music varies enormously in its dynamics too.
* *Neither objective knows what is irrelevant.*
  - Reconstruction keeps the largest variation.
  - Masked prediction keeps what context predicts. In music that is largely
    the content (melody, harmony and rhythm continue predictably) and the
    window's stationary sound.
  - Both can fill the latent with the variation that already swamps the
    signal.
  - The counter-bet: structure, not variance, decides what a predictor keeps,
    so its latent may weight things differently from a variance-ordered
    compression.
* *Its prediction error would be a different detector.* Used as the anomaly
  score instead of as features, it measures surprise in the dynamics. Two
  risks:
  - Synthetic music may be *more* predictable (smoother, more repetitive) and
    so score as more human. That is section 10's log p(content) pathology, so
    the score may need to be two-sided.
  - The per-window properties the probes found are what context predicts best,
    so the error subtracts them.
* *Cost.* No cache holds the sequence: the pooled caches keep means only, and
  the full sequence is about 3 MB per window. Two options:
  - run MERT online, as in phase 1;
  - cache a fixed layer mix block-pooled in time, e.g. the unfrozen MERT-only
    flow's mix. At 16 frames (about 0.2 s) per block, a window becomes
    94 × 1,024, about 190 kB, so the flow's ~200 k training windows take about
    40 GB. Dynamics slower than about 5 Hz survive.

**Testing the premise before building it.**
* *The question:* do within-window dynamics raise a *human-only* score? Fixed
  temporal summaries answer it first (section 12, H4, "within the window").
* *The test:*
  - Re-cache with the mean and the standard deviation over time. Optionally add
    the mean absolute frame-to-frame change, or a few sub-window means.
  - Compare the human-only Gaussian on the mean alone against mean plus
    summaries, on the same windows and songs.
* *Readings:*
  - AUROC rises: temporal information is a lever for the density model, and a
    learned compression may find more of it. Build the autoencoder.
  - AUROC flat or lower: the fixed summaries added more human variation than
    signal. That is weak evidence against the autoencoder. A learned summary
    can still find what fixed statistics miss (the lower-bound argument of
    section 13 again), so the learned version would need a stronger reason.
  - A supervised probe on the summaries alone says whether the dynamics carry
    any signal at all, separately from whether a density model can use it.
* *Cost:* one new MERT pass. Mean plus standard deviation is cheap to store.

### How the two proposals relate

They bet on different things, and they do not exclude each other.
* *Disentanglement* removes variation: content is the irrelevant part, and
  conditioning takes it out of the score.
* *The autoencoder* changes what information reaches the flow and how it is
  compressed. It adds the dynamics the mean discards and lets its objectives
  choose what to keep.

An autoencoder latent could later feed a conditional flow.

### Plan, by cost

| step | cost | tests | outcome → next |
|---|---|---|---|
| 1. work share of the human score variance | minutes; existing `scores.jsonl` and the manifest | proposal 1's premise | high → proposal 1 has room; ≈ 0 → it does not pay off on these features |
| 2. dilution diagnostic | caches only | swamped vs. the alternatives; where the shift sits | see "Diagnosing it" |
| 3. production-matched human set | choosing the data, then scoring | synthesis vs. dataset | the probes flag it → both proposals aim at the wrong signal |
| 4. mean + std cache, Gaussian comparison | one MERT pass | proposal 2's premise | AUROC rises → build the autoencoder |
| 5. (optional) chroma-conditioned Gaussian | a chroma pass, no MERT | proposal 1's premise, more directly | AUROC rises → the premise holds even with a crude c |

**Status:** discussion only. Nothing has been run.

---

## 15. The flow under a common codec — the counterfactual is clean (2026-10-24)

**Why.** Section 13 cleared the probes of the codec, but that says nothing
about the flow, because the two read the features differently.
* *The probe* looks along one direction, learned from labels. The controls
  showed that this direction does not respond to the codec history.
* *The flow* scores how typical a window is under human music, over all 1,024
  dimensions. It is fitted to SHS100K, which is all YouTube opus or AAC. Every
  MoM file is mp3, each generator with its own settings. Anything that MoM's
  audio chain does systematically differently (quantization noise, pre-echo,
  band-limited holes below 12 kHz, a fixed mastering chain) makes a synthetic
  window less typical, whether or not any label ever pointed at it.

Flagging what is unlike human training audio is exactly the flow's job, so it
cannot tell a codec artifact from a generation artifact. Part of its 0.856 may
be the codec. Section 14's reading (swamped, not missing) assumes the flow's
separation is about the music, so it rests on this too.

### Design

*Terms* (the user's question, 2026-10-24).
* A **chain** is the sequence of lossy passes applied to a window before MERT
  (`src/data/codec.py`). It is written as stages
  `codec:bitrate:sample_rate:channels`, joined by `+` and applied left to
  right. Each stage encodes to a real file with ffmpeg and decodes it back.
* A chain is added *on top of* the codec history the file already has, which
  cannot be removed: human files are YouTube opus or AAC, MoM files their
  generator's mp3.
* *Original audio* is the empty chain.
* The *training chain* is the one the flow's training audio went through. It
  is empty for the existing flows.
* The *common chain* (`mp3:64k:44100:2`) goes on both classes, so the last
  codec is the same on both sides.
* A counterfactual spec is prepended to the condition's chain. Under original
  audio the chain is the spec alone. Under the common chain it is
  `spec+mp3:64k:44100:2`.

`scripts/evaluate_mert_flow.py`. Songs are sampled, cut and pooled as in
`evaluate_mom.py` (test50 against 300 songs per generator, 4 × 20 s windows,
seed 0). Each audio condition is one cached MERT pass, in the same caches
`evaluate_mert_probe.py` builds, so conditions the probes already scored cost no
MERT pass. For the flow and its Gaussian, min and mean over windows, it reports
AUROC per generator and pooled with bootstrap intervals by work, and the share
flagged at 5 % human FPR. Every condition scores the same songs.

Three measurements, cheapest first:

1. **A common codec at evaluation.**
   * *What:* both classes' windows go through `mp3:64k:44100:2` before MERT, so
     the last codec is the same on both sides. The script also scores the
     flow's training chain (original audio for the existing flows), which
     should match `evaluate_mom.py` on the same checkpoint (section 11's
     numbers, unless section 12's re-run overwrote the unfrozen checkpoint).
     It reports the paired change
     between the two, with a paired bootstrap (the same resampled songs on both
     sides), which is much tighter than two separate intervals.
   * *Cost:* 6,000 MERT windows for the `mp3:64k` cache. The probes built
     the same cache, `eval-test50-mp3-64k-44100-2`, but it was never copied to
     S3 and was lost when the box stopped (found 2026-10-24). Only the three
     training caches (`train-`, `val50-`, `mom-mp3-64k`) were saved.
   * *Limit:* the existing flows were trained on original audio, so under the
     common chain both classes are scored off the flow's training
     distribution. A drop then mixes three things: codec bias removed, music
     the chain destroys, and the flow's unfamiliarity with `mp3:64k` audio.
2. **The codec counterfactual.**
   * *What:* the same songs again, with one more codec in their history. Each
     generator's own format is prepended to human songs, and YouTube's format to
     generator songs. The music is identical; only the codec history differs.
     Reported per source, both explained in "The shift AUROC in detail" below:
     * *The shift AUROC:* P(as-is score > re-encoded score), the ordinary
       AUROC between the two versions of the same songs. 0.5: the re-encoding
       does not move the flow. Toward 1, it makes songs look synthetic.
       Toward 0, human.
     * *The share flagged at the as-is 5 % human threshold:* for human songs,
       the false-positive rate the codec alone induces.
   * *Not section 13's counterfactual* (the user's question, 2026-10-24).
     Those findings were the probes', and a counterfactual answers for one
     scorer only. A re-encoding moves a song's features by some δ. The probe
     sees only δ's component along its one direction. The flow sees all of δ,
     roughly weighted by the inverse human spread in each direction. A codec
     trace orthogonal to the probe's direction leaves the probe at 0.5 and can
     still move the flow. Section 13 also prepended every spec *before* the
     common chain. The original-audio version, the one that bears on the
     0.856, was never run for any scorer. The section 13 caches hold
     features, not probe scores, so the flow's counterfactual under the common
     chain is a re-score with no MERT pass.
   * *Under original audio* this asks the headline directly. Does human music
     in Udio's mp3 look synthetic to the flow? Do Udio's songs in YouTube's
     opus look human?
   * *Under the common chain* it measures what survives the chain: traces of
     the earlier codec under the new one.
   * *Cost:* 6,000 MERT windows per cache. Section 13's `spec + mp3:64k`
     caches were lost with the box (see measurement 1), so nothing is reused.
     With the four specs, the original-audio half is 30,000 windows (the
     as-is cache and four checks) and the `mp3:64k` half another 30,000. Run
     the original-audio half first (`--codec none`): it is the half that bears
     on the 0.856. A later run with `--codec mp3:64k` reuses its caches.
3. **Codec-matched training.**
   * *What:* a flow trained on human audio through `mp3:64k`, scored through
     `mp3:64k`. Human training audio, human test audio and synthetic test
     audio then share the last codec, and the flow is scored on its own
     training distribution. This removes the third confound of measurement 1.
   * *The control:* a flow trained on the same tracks as original audio. The
     probes' caches already hold 8,000 train tracks and val50 through the chain.
     `cache_pooled_mert.py` with the same `--max-tracks` and `--seed` but no
     `--codec` selects the same tracks.
   * *Arm:* frozen, for both. The mix is then identical, and only the codec of
     the human audio differs. A trained mix could adapt to the codec, which
     would be a second difference.
   * *Code:* `train_mert_flow.py` now records the train cache's chain in the
     checkpoint, refuses a val cache with another chain, scores
     `--track-metrics` songs through it and adds it to the default run name.
     `evaluate_mert_flow.py` scores every flow under its own chain, and
     `evaluate_mom.py` warns when given a flow trained through a chain.
   * *Limit:* 8,000 tracks (32,000 windows) against ~50 k tracks (~203 k
     windows) for the headline flows. Compare within the pair. The level is
     not comparable to 0.856.

### The shift AUROC in detail (a discussion, not a run)

Written up from the user's questions of 2026-10-24: how an AUROC can be taken
between two versions of the same songs when the flow classifies human vs.
synthetic, which version should be the positive class, and why not simply
measure how far the detection AUROC falls.

**The setup.** Take one source, e.g. the 300 test50 human songs. The flow
scores each song twice: as it is (aᵢ), and with a spec applied first, e.g.
Udio's mp3 settings (rᵢ). That gives two sets of 300 scores.

**Where the ROC curve comes from.** The flow never outputs "human" or
"synthetic". It outputs a number, the log-likelihood (for a song, the min over
its windows). A classifier exists only once a threshold t is chosen: below t
means "synthetic". An ROC curve sweeps t over all values, and each t gives one
point (FPR, TPR). The labels never enter the flow. They only decide which
songs count as positives when the rates are tallied, so the same scores can be
tallied against any two groups of songs:

| | detection AUROC | shift AUROC |
|---|---|---|
| positives | synthetic songs | re-encoded versions |
| negatives | human songs | as-is versions |
| TPR(t) | share of synthetic songs below t | share of re-encoded versions below t |
| FPR(t) | share of human songs below t | share of as-is versions below t |
| question | is "synthetic" a good test for "was this generated?" | is "synthetic" a good test for "was this re-encoded?" |

No second classifier is involved. The shift AUROC asks how well the flow's own
"synthetic" call would do as a detector of re-encoding. For the codec check,
the answer should be "no better than chance".

**Why 0.5 means the re-encoding does not move the flow.** The music in the two
sets is identical; only the codec history differs.
* A flow whose score depends only on the music gives both sets the same
  distribution. The two shares then match at every t, the curve lies on the
  diagonal, and the area is 0.5.
* If the flow penalizes Udio's mp3 artifacts, re-encoded versions fall below t
  more often than as-is ones. The curve rises above the diagonal, and the area
  goes toward 1.
* If re-encoding raises scores (generator songs given YouTube's opus, if the
  flow rewards YouTube's codec), the curve falls below the diagonal, and the
  area goes toward 0.

**The area without the curve.** The area under an ROC curve equals the
probability that a random negative scores higher than a random positive (the
Mann–Whitney identity): here P(a > r) over all (as-is, re-encoded) pairs.
`em.auroc` computes every AUROC in the project this way, detection included.
A three-song example, where re-encoding lowers every score by 1:

| | song 1 | song 2 | song 3 |
|---|---|---|---|
| as-is | −10 | −12 | −14 |
| re-encoded | −11 | −13 | −15 |

Of the 9 pairs, the as-is score is higher in 3 + 2 + 1 = 6, so the shift AUROC
is 0.67. Every song dropped, yet the value is only 0.67, because the drop (1)
is small against the spread between songs (4). That is the scale that matters
to the detector, whose threshold is set against the spread of human songs. Had
every score dropped by 5, the two sets would not overlap and the value would
be 1.0. For scale, with Gaussian scores:

| re-encoding lowers every score by | shift AUROC | human songs flagged at the 5 % threshold |
|---|---|---|
| half the human spread | 0.64 | 13 % |
| one full spread | 0.76 | 26 % |

**The flagged share is one point of the same curve.** At the as-is 5 % human
threshold, FPR is 5 % by construction, and TPR is the share of re-encoded
versions below the threshold: the flagged share the script reports. "Flagged
5 %" puts that point on the diagonal; "flagged 26 %" puts it well above. The
flagged share also catches what the area can miss. A re-encoding that moves
some songs up and others down by similar amounts leaves the area near 0.5, but
it widens the distribution and pushes songs across the threshold.

**Which version is the positive class?** The user's question: the flow was
trained on as-is human audio (YouTube's codec) and never on mp3, so a flow
that reads the codec should score the as-is versions higher. Shouldn't as-is
be the positive class?
* *The value is the same either way.* Take as-is as positive and "score above
  t" as the positive call. The AUROC is then P(as-is score > re-encoded
  score), the same number. Each point (FPR, TPR) becomes (1 − TPR, 1 − FPR), a
  reflection of the curve across the anti-diagonal, which preserves the area.
  The code is agnostic: `emp.codec_shift` calls `em.auroc(as_is, re_encoded)`,
  P(first > second), exactly as detection calls `em.auroc(human, synthetic)`.
* *What would change the number:* swapping the groups but keeping "score below
  t" as the positive call. That gives 1 − AUROC, a value that reads backward.
  Neither framing does this.
* *The user's reasoning about the direction is right.* For human songs, a flow
  that reads the codec finds the YouTube-coded versions familiar (not the same
  songs, since test50 is held out, but the same codec family) and the mp3
  traces unfamiliar. The value rises above 0.5 in either framing. For
  generator songs given YouTube's opus, the expected direction is the
  opposite: re-encoding moves them toward the training codec, so a
  codec-reading flow scores them higher and the value falls below 0.5, again in
  either framing.
* *Why the explanation above takes re-encoded as positive:* a presentation
  choice, not a statistical one. It keeps one meaning of "positive call"
  across the project, "score below the threshold = flagged as synthetic", so
  the detection and shift curves read the same way: both say how often the
  synthetic call fires on the group under test. It also makes the reported
  flagged share literally the curve's TPR at 5 % FPR. In the as-is-positive
  framing, the same point is (1 − flagged, 95 %).

**Why not measure how far the detection AUROC falls?** The user's
alternative: give human songs a generator's format, and report how far the
detection AUROC (re-encoded human vs. that generator) drops from the as-is
one. It uses the same scores and the same caches, and it answers a different
question.
* *The drop depends on the generator as much as on the codec.* The user's
  follow-up asked why. The answer is in what enters each formula.
  * The human shift AUROC compares human songs with themselves, as-is against
    re-encoded. No generator song enters it, so it depends only on the flow,
    the spec and the human songs. The spec may be G's format, but where G's
    music sits never enters. The generator-side check (G's songs given
    YouTube's opus) uses G's songs, but again only against themselves, so it
    does not depend on how far G sits from human music either.
  * The detection AUROC counts the (human, G) pairs in which the human song
    scores higher, so G's songs enter both terms of the drop. Lowering every
    human score by s flips exactly the pairs whose gap was smaller than s. How
    many such pairs exist depends on how many of G's songs sit just below
    human songs.

  The three-song example above, against two generators. Human scores: −10,
  −12, −14 as-is and −11, −13, −15 re-encoded, so the shift AUROC is 0.67.

  | generator | its scores | detection AUROC, as-is | after | drop |
  |---|---|---|---|---|
  | X, far from human | −30, −32, −34 | 1.00 (9/9) | 1.00 (9/9) | 0 |
  | Y, overlapping | −10.5, −12.5, −14.5 | 0.67 (6/9) | 0.33 (3/9) | 0.33 |

  The flow, the codec, the human songs and the shift AUROC are all the same.
  Only the generator differs. In general, the same codec effect drops the
  AUROC a lot when the two classes overlap, and hardly at all when they are
  far apart. Gaussian scores, every human score lowered by half the human
  spread (shift AUROC 0.64 and 13 % flagged in every row):

  | detection AUROC, as-is | after | drop |
  |---|---|---|
  | 0.60 | 0.46 | 0.14 |
  | 0.856 (the headline) | 0.76 | 0.10 |
  | 0.99 | 0.976 | 0.014 |
  | ≈ 1.000 (section 13's probe diagonal) | ≈ 1.000 | < 0.001 |

  So the drop cannot be compared across generators, and a well-separated
  generator hides a real codec effect. A probe at 1.000 that leaned partly on
  the codec would show no drop; its shift AUROC would still show it.
* *The shift AUROC is a property of the flow and the codec, not of any
  generator.* That is what matters for the project's goal. A codec effect that
  costs nothing against YuE today can decide the outcome against an unseen
  generator whose music sits closer to human. The flagged share is in the same
  spirit: the false-positive rate the codec alone induces, a number about human
  music only.
* *It does not need to know which spec belongs to which generator.* The drop
  compares human songs in G's format against G only, so each spec must be
  paired with its generator. The shift AUROC scores each source against itself.
  Section 13 relied on this: every human cell was clean under every generator
  spec, so the reading did not depend on the pairing.
* *It is the statistic section 13 used,* so the flow's counterfactual reads
  directly against the probes'.
* *What the drop does better.* It answers the headline question in its own
  units: how much of G's AUROC the codec mismatch buys. Human songs in G's
  format against G's songs is close to a codec-matched comparison for G, at no
  extra MERT cost. It is not fully matched: the human songs still carry
  YouTube's codec underneath, and G's songs do not.

The two are complementary. The shift AUROC says whether, and how strongly, the
flow responds to the codec. The drop says what that response costs in AUROC
against one generator. `evaluate_mert_flow.py` reports only the first. The
drop is a few lines over scores it already computes, given the spec →
generator pairing.

### Reading

Read the counterfactual under original audio first.

| counterfactual under original audio | AUROC under the common chain | reading |
|---|---|---|
| clean: human shift ≈ 0.5, human flagged ≈ 5 %, generator songs unmoved by YouTube's format | ≈ original | the flow does not read the codec; the headline stands |
| clean | lower | the chain destroys music, or the flow is off its training distribution; not codec bias. The matched pair (3) separates the two |
| not clean: human songs in a generator's format flagged well above 5 %, or generator songs in opus scoring as human | lower | the headline includes codec bias. The codec-free number is the common-chain AUROC, or better the matched pair's, provided their own counterfactual is clean |
| not clean | ≈ original | the codec moves scores but not the ranking much; report the common-chain number anyway |

* *Noise.* 300 songs per side: ~0.011–0.015 standard error on the pooled
  AUROC, ~0.017 per generator (section 12). Changes between conditions on the
  same songs are paired, so their intervals are narrower.
* *Section 13's unexplained sensitivity.* An extra `mp3:128k:44100:2` pass moved
  generator songs toward human under every probe. Check whether the flow
  shows it too. (It does, weakly, and under every ~128k pass: findings,
  reading 2.)
* *If the separation shrinks,* section 14's numbers (the equivalent Δ, the
  dilution diagnostic, the work share) should be computed on the codec-free
  scores.

### Run order

Commands and variables as in `docs/probe_runbook.md` ("The flow under the same
codec"):

```bash
# 1 + 2: the existing flows, original audio vs. the common chain, with the counterfactual
python -u scripts/evaluate_mert_flow.py \
    --checkpoints checkpoints/mert-flow-{unfrozen,frozen}/mert_flow_last.pt \
    --codec $CODEC --codec-check $CHECKS --eval-dir $CACHE --data-root $DATA --bucket $BUCKET
# 3: the codec-matched pair, frozen arm, the same 8,000 tracks
python -u scripts/cache_pooled_mert.py --split $SPLIT --max-tracks 8000 \
    --out-dir $CACHE/train-raw --data-root $DATA        # skip if it exists
for c in raw $TAG; do
  [ $c = raw ] && val=$CACHE/val50 || val=$CACHE/val50-$TAG
  python -u scripts/train_mert_flow.py --frozen-25 --mix-checkpoint checkpoints/mqa-w100/best.pt \
      --train-cache $CACHE/train-$c --val-cache $val --checkpoint-dir checkpoints/mert-flow-frozen-8k-$c
done
python -u scripts/evaluate_mert_flow.py \
    --checkpoints checkpoints/mert-flow-frozen-8k-{raw,$TAG}/mert_flow_last.pt \
    --codec $CODEC --codec-check $CHECKS --eval-dir $CACHE --data-root $DATA --bucket $BUCKET
```

**Status:** code written 2026-10-24. Stage 1 of part 1 run the same day on
`mert-flow-unfrozen`: original audio and the counterfactual (findings below).
The common chain (stage 2) and the codec-matched pair (measurement 3) have
not been run.

### Findings (2026-10-24): the counterfactual under original audio

**Run.**
* *Command:* `evaluate_mert_flow.py --codec none --codec-check $CHECKS` on
  `mert-flow-unfrozen` (epoch 10).
* *Songs:* test50 (300 songs, 50 works) against 300 songs per generator. No
  song failed under any re-encoding.
* *Results:* `data/results/nf-codec-check/eval_codec_test50.json`.
* *Specs:* section 13's four. Which mp3 spec belongs to which generator is
  recorded in `codec_report.log` on the box. The reading does not depend on it,
  because the human column is clean under all three.

**The training-chain row reproduces section 11 exactly.**

| view, song score | udio | riffusion | diffrhythm | yue | all [95 % CI] | flagged @ 5 % |
|---|---|---|---|---|---|---|
| flow, min | 0.765 | 0.867 | 0.853 | 0.938 | 0.856 [0.83, 0.88] | 51 % |
| flow, mean | 0.815 | 0.875 | 0.876 | 0.945 | 0.878 [0.85, 0.91] | 55 % |
| Gaussian, min | 0.759 | 0.857 | 0.854 | 0.927 | 0.849 [0.81, 0.88] | 52 % |
| Gaussian, mean | 0.803 | 0.862 | 0.870 | 0.936 | 0.868 [0.83, 0.90] | 53 % |

* *The min rows match section 11 to the third decimal,* flow and Gaussian. So
  the checkpoint is section 11's (section 12's re-run did not overwrite it),
  and the evaluation cache agrees with `evaluate_mom.py`.
* *Mean over windows beats min:* +0.022 pooled, +0.050 on Udio. Every detection
  number so far used min. This is not adopted: choosing the aggregate here
  would select on test50 and on these MoM songs. Deciding it needs val50 and a
  separate MoM sample.

**The counterfactual.** Flow, song score = min. Each cell is the shift AUROC,
then the share flagged as-is → re-encoded.

| prepended | human | udio | riffusion | diffrhythm | yue |
|---|---|---|---|---|---|
| `mp3:320k:48000:2` | 0.508; 5.0 → 5.3 % | 0.498; 31 → 31 % | 0.498; 51 → 50 % | 0.498; 50 → 50 % | 0.498; 71 → 71 % |
| `mp3:128k:44100:2` | 0.497; 5.0 → 4.3 % | 0.486; 31 → 29 % | 0.491; 51 → 50 % | 0.498; 50 → 50 % | 0.489; 71 → 71 % |
| `mp3:128k:48000:2` | 0.494; 5.0 → 4.3 % | 0.485; 31 → 28 % | 0.489; 51 → 50 % | 0.498; 50 → 50 % | 0.490; 71 → 70 % |
| `opus:137k:48000:2` (YouTube's) | 0.495; 5.0 → 5.0 % | 0.491; 31 → 29 % | 0.490; 51 → 50 % | 0.479; 50 → 47 % | 0.472; 71 → 67 % |

Mean aggregation and the Gaussian give the same picture: 0.48–0.51 in every
cell.

**How large these moves are.**
* *They are not sampling noise.* Two identical copies of the same songs give
  exactly 0.5, because every pair (i, j) with i ahead is matched by (j, i). A
  deviation therefore measures how the songs changed, not which songs were
  drawn. Its noise is far below the ±0.024 of an unpaired AUROC with 300 songs
  per side. That figure was the yardstick in `docs/probe_runbook.md` step 9;
  corrected there.
* *A scale.* Suppose every song moves by the same δ and song scores are
  roughly Gaussian with spread σ. Then shift AUROC = Φ(−δ / (σ√2)), so
  δ/σ = −√2 Φ⁻¹(shift). Positive δ means toward human.
  * *Human songs given a generator's mp3:* |δ| ≤ 0.03 σ. Under both 128k specs
    the move is toward human, not synthetic.
  * *Generator songs:* the largest move is YuE under opus, 0.10 σ toward
    human. Udio moves 0.05 σ under the 128k mp3s.
* *Against the separation.* In the same units (equal-variance binormal), the
  detection gap is d = √2 Φ⁻¹(AUROC): 1.02 σ for Udio, 2.17 σ for YuE. No move
  exceeds ~5 % of its generator's gap. A move of that size would lower that
  generator's AUROC by about 0.01: DiffRhythm 0.853 → ~0.840 under opus, Udio
  0.765 → ~0.754 under the 128k mp3s.

**Readings.**
1. **The flow does not read the codec.** This is the first row of the reading
   table: the 0.856 measures the audio, not its codec.
   * Human music given each generator's mp3 history is not flagged: 4.3–5.3 %
     against 5 %.
   * Generator songs given YouTube's opus history move toward human by
     0.03–0.10 σ. The flagged share drops by at most 4 points (YuE 71 → 67 %).
   * That move is not specific to YouTube's codec. The two 128k mp3s, which
     are generator formats, move generator songs about as much (Udio 0.485
     against 0.491 under opus). A flow that had learned YouTube's codec as a
     sign of human music would respond to opus in particular.
2. **An extra lossy pass removes a little of what the flow flags.**
   * Every pass at 128–137k moves generator songs toward human, and the
     near-transparent 320k pass does nothing. Human songs move much less
     (≤ 0.02 σ).
   * *Hypothesis:* part of what the flow flags in generator audio is fine
     detail that a lossy pass near 128k degrades. If so, detection weakens on
     synthetic songs that were compressed again, e.g. re-uploaded. That is a
     robustness limit, not a codec shortcut. The common chain (stage 2) would
     show its size at 64k.
   * This is section 13's unexplained sensitivity in a weaker, more general
     form. There, only `mp3:128k:44100:2` moved the probes, down to 0.28. Here
     every ~128k pass moves the flow, by at most 0.03 of shift AUROC.
3. **What stays open.** Ruling out the codec does not attribute the separation
   to generation. Section 13's dataset confound applies to the flow unchanged:
   SHS100K is live and amateur YouTube covers, MoM is polished studio-like
   output.

**What stage 2 would add now** (the user's question, 2026-10-24). Stage 2
scores a second condition, with both classes through `mp3:64k`, and repeats
the counterfactual on top of it.
* *It no longer tests codec bias.* By the reading table, a clean
  original-audio counterfactual means the headline stands whatever the
  common-chain AUROC turns out to be.
* *It would still give two things.*
  * The flow on the same audio as section 13's probes. Section 14's comparison
    of the probe (1.000) with the flow (0.856) would then no longer cross codec
    conditions.
  * The size of reading 2 at 64 kbps. A drop would mix detail lost to the pass
    with the flow's unfamiliarity with `mp3:64k` audio (measurement 1's limit).
    Measurement 3 separates the two.
* *Cost:* 30,000 MERT windows. Optional.

---

## 16. The dilution diagnostic — swamped, but not by dilution (2026-10-25)

`scripts/dilution_diagnostic.py` (section 14, "Diagnosing it") on
`mert-flow-unfrozen`. Human = val50, held out: 300 songs from 50 works. 300
songs per generator, 4 windows each, original audio. Everything is at window
level. w is the Gaussian baseline's whitened coordinate, so its score is
const − ½‖w‖².

### Findings

| generator | Δ | probe(Δ) | toy, d = 1,024 | pred | observed | obs − pred [95 % CI] |
|---|---|---|---|---|---|---|
| udio | 8.09 | 1.000 | 0.839 | 0.867 | 0.731 | −0.136 [−0.195, −0.083] |
| riffusion | 11.80 | 1.000 | 0.979 | 0.989 | 0.782 | −0.207 [−0.256, −0.158] |
| diffrhythm | 12.83 | 1.000 | 0.992 | 0.996 | 0.807 | −0.189 [−0.241, −0.146] |
| yue | 11.66 | 1.000 | 0.977 | 0.987 | 0.867 | −0.120 [−0.172, −0.079] |

The shrinkage correction is minor: d_eff = 805, against the toy's 1,024.

1. **The information is there.**
   * Δ is 8.1–12.8 human standard deviations.
   * A pure shift of that size gives a perfect probe. That confirms section
     13's diagonal independently: on original audio, with nothing trained.
   * It is larger than the 6.9–10.2 section 14 inferred.
2. **All four generators score below the prediction, by 0.12–0.21.** Section
   14 named three possible causes:
   * *The generator is more concentrated than human music:* no. Its spread is
     +328 to +783, so generators are wider.
   * *Held-out human music sits off the model:* no. Its offset is
     Δ_H² = −0.2, and its spread is +78, 9 % of Σr = 898.
   * *Human scores spread wider than the toy assumes:* yes. The human sd of
     ‖w‖² is 490, against the toy's 40.
     - This is not a few outliers. The AUROC implies an effective spread
       (gap / Φ⁻¹(observed)) of 513–843, 9–14× the toy's 59–62.
     - So the squares co-vary: a window atypical along one direction tends to
       be atypical along all of them.
     - As a scale mixture w = τ g, τ² has a coefficient of variation of about
       0.54.
3. **Each band of principal components alone gives nearly the whole AUROC.**

   | generator | each band of 128 PCs alone | all 1,024 |
   |---|---|---|
   | udio | 0.69–0.74 | 0.731 |
   | riffusion | 0.70–0.79 (PCs 641–768 alone: 0.790) | 0.782 |
   | diffrhythm | 0.78–0.81 | 0.807 |
   | yue | 0.84–0.86 | 0.867 |

   Independent pieces of evidence would add up; these do not. It is the same
   common factor as in point 2.
4. **The density detects spread, not shift.**
   * The gap in mean ‖w‖² between generator and human windows is 316–843.
   * The shift Δ² is only 16–27 % of that gap; the rest is excess spread.
   * The AUROCs rank as the gaps do: udio < riffusion < diffrhythm < yue.
   * So the probe reads the shift, and the density mostly reads the spread.
     They are using different signals.
5. **Removing dimensions does not help, so the toy's fix is refuted.**
   * The shift is spread over hundreds of components. 50 % of Δ² sits in
     91–115 PCs and 90 % in 438–479; an even spread would need 512 and 921.
   * Observed AUROC is flat in k. Keeping the top 128 PCs gives 0.721, 0.697,
     0.810 and 0.858, against 0.731, 0.782, 0.807 and 0.867 with all 1,024.
   * Section 14's table (0.856 → 0.994 at d = 128) assumed independent
     Gaussian noise in each direction. Point 2 rules that out.
6. **Along the top PCs, generators sit inside the human core.**
   * Udio's top 4–8 PCs score 0.39–0.40. Riffusion's top 4–32 score about
     0.52, and its band-1 spread is −1.9.
   * Generators are narrower than human music along the dominant human
     variation, and wider everywhere else.

**Flow vs. Gaussian, window level:** 0.741, 0.796, 0.809 and 0.880 against
0.731, 0.782, 0.807 and 0.867.
* Any elliptical density ranks windows by ‖w‖², exactly as the Gaussian does.
  So no better density from that family can help.
* The flow's small gain is all that a non-elliptical model has found so far.

### Conclusions

* *Swamped, not missing:* confirmed.
* *Diluted by many independent nuisance directions:* refuted.
  - What swamps the shift is one common factor: how atypical a human window is
    overall.
  - Section 14's "count" effect describes independent directions. This is
    neither its count effect nor its scale effect.
* *Ruled out as levers:*
  - scoring a subset of components, or a PCA projection;
  - two-sided typicality, because generators sit on the high side;
  - a better density from the same family.
* *Which lever is right depends on where the common factor comes from.*

### Next (caches only)

1. **Where the factor lives.** Split the variance of log ‖w‖² over human
   windows into three parts: between works, between recordings of one work,
   and between windows of one recording. This is section 14's diagnostic 2,
   extended to three levels.
   * *Between works* means content, which proposal 1 targets.
   * *Between recordings* means performance and production: live, amateur,
     recording quality. Proposal 1 does not remove that, and the dataset
     confound lives there.
   * *Between windows* means the passage (an intro, a quiet section), which
     points at window choice and aggregation.
   * *Run 2026-11-01:* section 17. No level dominates.
2. **Confirm the factor.** The 8 × 8 correlation of band norms over human
   windows, and the quantiles of ‖w‖².
   * *Run 2026-11-02:* section 18. A pure scale outside the top 128 PCs.
3. **A score that cancels the factor: the pattern across bands.**
   * The factor moves every band together. Generators are narrower in the top
     PCs and wider in the rest.
   * Log band norms taken relative to the window's total cancel the first
     effect and keep the second.
   * Fit the human distribution of the 8 statistics on training windows, with
     the bands fixed in advance. Score how atypical a window's pattern is.
   * This is section 14's multi-statistic typicality test (DoSE), now with a
     specific reason to expect it to work. Any choice beyond the fixed bands
     is made on a dev generator.
   * *Run 2026-11-02:* section 18. Refuted: the generators' gap is mostly the
     same scale, so the ratio cancels it along with the factor.

**Caveats.** One human split (val50) and one flow. The per-band AUROCs are
labelled reporting, not choices.

### Why the number of dimensions stopped mattering (a discussion, not a run)

Added 2026-10-28, while going through the theory behind dilution. It writes
out the arithmetic that links point 2 (the wide human spread) to points 3 and 5
(every band carries the AUROC, dropping components gains nothing).

**The model.** Write the Gaussian's statistic as a scale mixture:
‖w‖² = τ² S, with S = Σᵢ rᵢ gᵢ², the gᵢ independent N(0, 1), and τ independent
of them, E[τ²] = 1, coefficient of variation c. Then

```text
Var(‖w‖²) =  c² (Σr)²        +  (1 + c²) · 2 Σr²
             common factor      independent directions (the toy's noise)
```

* With Σr = 898, Σr² = d_eff = 805 and c = 0.54: 235,100 + 2,100, a standard
  deviation of 487 against the measured 490. The common factor holds ~99 % of
  the human variance of ‖w‖².
* This is a decomposition, not a test: c was backed out of the measured
  spread, so the match is close by construction.

**The two terms scale differently.**
* The independent noise grows as √(2 Σr²), roughly √d. That is what makes the
  toy reward dropping dimensions.
* The common factor grows as c · Σr, roughly d. Dropping dimensions shrinks it
  in proportion.
* Take a band with Σr = m. If a generator's mean gap is spread over the bands
  roughly in proportion to m, the band's gap is ≈ gap · m / Σr and its noise
  ≈ c · m. Their ratio, gap / (c · Σr), does not depend on m. Every band alone
  then gives about the AUROC of all 1,024 (point 3), and AUROC is flat in k
  (point 5).
* The toy predicts otherwise: gap / noise ∝ √m for an evenly spread gap, and a
  large gain from a small m for a concentrated one. The data fits neither.

**What this implies for the levers.**
* The band statistics are near copies of one another, because they share τ.
  Combining them gains nothing. Dividing them cancels τ exactly:
  τ² S_band / (τ² S) = S_band / S. That is the case for item 3 of "Next". If
  the scale mixture holds, the ratio removes the term that holds ~99 % of the
  human spread, and what is left is the independent-direction regime where the
  toy's arithmetic applies.
* *A prediction for item 2.* Under the model, two bands of 128 components with
  rᵢ ≈ 1 correlate at c² m² / (c² m² + (1 + c²) · 2m) ≈ 0.93. Correlations well
  below that, or very uneven across bands, would say the factor is not a pure
  scale, and the ratio will cancel less of it.

**Names in the literature**, for the thesis text.
* The density score behaves like an *omnibus test* (a χ² with ~d degrees of
  freedom). In signal processing it is an *energy detector*. The probe is a
  *directed test*, a *matched filter*. An energy detector needs the signal
  energy Δ² to grow as √d: that is section 14's dilution.
* The common factor is an energy detector under *noise uncertainty*: the noise
  power itself varies from window to window. Tandra & Sahai (2008, "SNR walls
  for signal detection") show that this sets a floor that no number of samples
  removes, the analogue of AUROC flat in k. Their remedy is to calibrate the
  noise level from a reference, which is what the ratio across bands does.

---

## 17. Where the common factor lives — spread over all three levels (2026-11-01)

`scripts/variance_levels.py` (section 16, "Next", item 1) on
`mert-flow-unfrozen`. Human = the flow's val50 pooled cache, every track of the
split: 6,680 windows, 1,670 recordings, 50 works (11–80 recordings per work,
median 31), 4 windows per recording. Original audio, caches only.

**Why.** Section 16 found that one common factor swamps the generators' shift:
how atypical a human window is overall, ‖w‖² = τ² S. It holds ~99 % of the
human variance of the Gaussian's statistic. Which lever removes it depends on
where τ comes from, and SHS100K is nested: work → recording → window.

**Estimator.** Take one window from each of two distinct units. Half their
expected squared difference is the variance of every level at or below the one
that separates them. It is averaged over two windows of one recording, two
recordings of one work, and two works, and the three parts are the successive
differences. No grand mean is needed, and the unequal number of covers per
work causes no bias. Intervals resample works.

### Findings

Share of the total human variance, 95 % CI over works:

| window statistic | works | recordings | windows | sd |
|---|---|---|---|---|
| log ‖w‖² (the factor) | 0.359 [0.16, 0.51] | 0.396 [0.29, 0.52] | 0.245 [0.18, 0.35] | 0.343 |
| ‖w‖² (the Gaussian's score) | 0.338 [0.10, 0.49] | 0.391 [0.27, 0.57] | 0.271 [0.18, 0.49] | 457 |
| flow −log p | 0.337 [0.16, 0.46] | 0.359 [0.28, 0.45] | 0.304 [0.23, 0.41] | 179 |

* *Window position.* Each window is centred in one quarter of the track, away
  from second 0 and the end (`evaluate_mom.window_starts`). The slot's offset
  from its recording's mean is −0.021 to +0.028 in log ‖w‖². That is 1.5 % of
  the within-recording variance (1.1 % for ‖w‖², 0.7 % for the flow).
* *Cross-check.* The sd of ‖w‖² over all windows is 436, against section 16's
  490 on the 300-song sample of the same split.

### Readings

1. **No level dominates.** About a third of the factor's variance lies between
   works, two fifths between recordings of one work, and a quarter between
   windows of one recording. The Gaussian's and the flow's own scores split
   the same way, within the intervals, so the flow has not learnt to discount
   any level.
2. **Between works: the ceiling of any content conditioner.**
   * The works share is everything that a function of the work can explain.
     That includes melody and harmony, and also whatever the covers of one work
     share: genre, typical arrangement, era. So it bounds what conditioning on
     a cover-invariant content representation can remove (proposal 1, section
     14).
   * *In AUROC.* Suppose a perfect conditioner removed this share from both
     classes and left the gaps as they are. Every window AUROC's z would then
     scale by 1/√(1 − 0.36) = 1.25. Udio would go 0.731 → 0.78 and YuE
     0.867 → 0.92; across the interval, 0.75–0.81 and 0.89–0.94.
   * That is optimistic. It assumes a perfect conditioner, and that
     conditioning absorbs none of the generators' gap.
   * So proposal 1 is worth about +0.05 window AUROC at best (+0.02 to +0.08
     across the interval). Not the jump that the probes' 1.000 suggests is
     available.
3. **Between recordings: the largest part, and out of reach of conditioning.**
   * Human covers of one work differ a lot in how atypical they are overall:
     live against studio, amateur against professional, old against recent.
     Content cannot explain that, by construction.
   * This is the axis of the dataset confound. A production-matched human set
     (section 13) would show where studio-produced human music sits on it.
   * What the recording factor actually is has not been looked at. Listening
     to the recordings at both ends of log ‖w‖² would say (section 12's
     "listen to the tails").
4. **Between windows: not position.**
   * The slot explains 1.5 % of the within-recording variance, so where in the
     body of the track a window sits does not matter. Intros and outros were
     never sampled, so this says nothing about them.
   * A song mean over 4 windows already divides this part by 4. The human song
     mean keeps 0.36 + 0.40 + 0.25/4 = 0.82 of the window variance; 16 windows
     would keep 0.77, about 3 % of the sd. More windows per song is not a
     lever.
   * It does bear on the aggregate. Min over windows picks the most atypical
     of 4, and a quarter of the human variance is window to window. So min
     keeps noise that a mean averages out. That is consistent with mean
     beating min by +0.022 (section 15). The choice is still to be made on
     val50.
5. **The case for the ratio (section 16, item 3) is stronger.**
   * Each targeted fix reaches one level: conditioning reaches the works,
     production matching the recordings (if anything does), the aggregate the
     windows. None of these levels holds more than ~40 %.
   * A score that cancels τ wherever it comes from, the ratio of band norms,
     is the only lever on the table that could remove most of it.

**Caveats.**
* 50 works, so the works share is wide (0.16–0.51). The training cache
  (`--cache $CACHE/train`, ~20× the works) would narrow it, but in-sample.
* One flow, one split.
* This splits the human variance only. It says nothing about where the
  generators' gap sits.

**Next.**
1. Section 16's items 2 and 3, in order. First confirm that the factor is a
   pure scale (band-norm correlations near 0.93), then the band-ratio score.
   * *Script:* `scripts/band_pattern.py` (written 2026-11-01; run 2026-11-02,
     section 18: a pure scale outside the top 128 PCs, and the ratio refuted). Caches
     only: the flow's training cache for the fit (50,000 windows sampled), and
     the val50 evaluation cache of section 16 for scoring.
   * *Item 2.* The model is w_i = τ √v_i g_i. The script estimates c² two
     ways that must agree: from the cross-band covariances, and from the total
     as section 16 did. It sets the observed band-norm correlations against
     the model's and reports per band: coupling to the common factor (equal
     across bands under the model), variance in excess of the model, and the
     share of Var(log B_a) that the ratio cancels. It also gives the quantiles
     of ‖w‖² / E‖w‖² against no common factor and against a lognormal τ².
   * *Item 3, fixed before any result:* 8 equal bands of 128 PCs (section 16's
     bands). The statistic is the centred log-ratio of the band norms, scored
     by a Gaussian fitted on training windows. This is the pattern score, and
     all four generators are scored with it untouched.
   * *Labelled reporting, not choices:* the joint Gaussian on all 8 log band
     norms (pattern plus the common direction), and the per-band pattern shift
     of each generator. A band count or band edges suggested by them must be
     chosen on a dev generator.
2. Optional: the training-cache run, and listening to the recording tails.

---

## 18. The band-ratio score — the factor is a scale, and cancelling it cancels the signal (2026-11-02)

`scripts/band_pattern.py` (section 16, "Next", items 2 and 3) on
`mert-flow-unfrozen`.

* *Fit:* 50,000 windows sampled from the flow's training cache (`train_w100`),
  which is in-sample for the whitening.
* *Held out:* the val50 evaluation cache of section 16, original audio. That
  is 1,200 human windows (300 songs, 50 works), and 300 songs × 4 windows per
  generator.
* *Bands:* 8 equal bands of 128 PCs, fixed in advance.

The cache had been lost with the instance store. It was rebuilt with
`evaluate_mert_flow.py --codec none --human-split val50` (seed 0), and it is
section 16's cache. The Gaussian's window AUROCs come out at 0.731, 0.782,
0.807 and 0.867, and the flow's at 0.741, 0.796, 0.809 and 0.880, as there.

### Part 1: is the factor a pure scale? (item 2)

The table is on held-out human windows. The model is w_i = τ √v_i g_i, as in
section 16's discussion.
* *Coupling* is a band's mean cross-band covariance over μ_a μ_b. Under the
  model it is c² for every band.
* *Excess* is the band's variance beyond what the model predicts, 0 under the
  model.
* *Cancelled* is the share of Var(log B_a) that the ratio removes.

| band (PCs) | correlation with the other bands | coupling | excess | cancelled |
|---|---|---|---|---|
| 1 (1–128) | 0.59–0.68 | 0.146 | −0.09 | 0.59 |
| 2 (129–256) | 0.88–0.91 with bands 3–8, 0.68 with band 1 | 0.228 | −0.04 | 0.85 |
| 3–8 (257–1,024) | 0.92–0.94 among themselves | 0.265–0.281 | +0.04 to +0.08 | 0.88–0.90 |

* *Held out:* c² is 0.252 from the off-diagonal and 0.249 from the total
  (c = 0.50). The mean off-diagonal correlation is 0.844, against 0.927 for a
  pure scale.
* *Fit windows:* c² is 0.169 and 0.166 (c = 0.41), and the correlation is
  0.793 against 0.902. The band structure is the same; band 1's cancelled
  share is 0.63.

1. **Bands 3–8 are a pure scale, to the second decimal.**
   * Section 16's discussion predicted 0.93 for two bands of 128 PCs, before
     the run.
   * PCs 257–1,024 correlate at 0.92–0.94 and couple to the factor equally.
     The ratio cancels 88–90 % of their log variance.
2. **The top PCs are not.**
   * Band 1 couples at about half the strength of bands 3–8 and correlates
     0.59–0.68 with them. The ratio cancels only 59 % of its log variance.
   * Band 2 sits in between.
   * So the dominant directions of human variation carry τ only weakly, plus a
     variation of their own.
   * The two c² estimates still agree, because both average over bands.
3. **c = 0.50 held out, 0.41 in-sample.**
   * Held-out human windows spread more, as section 16's held-out spread
     (+78) already said.
   * 0.50 against section 16's 0.54 is a difference of normalisation, not a
     disagreement. Here τ² is normalised by the held-out mean of ‖w‖² (≈ 976,
     which is Σr plus that spread of 78). Section 16 normalised by Σr = 898.
     And 490 / 976 = 0.50.
4. **τ² has a floor and a long upper tail.**
   * Quantiles of ‖w‖² / E‖w‖² on val50: 0.54 at 1 %, 0.87 at the median,
     1.87 at 95 % and 2.86 at 99 %. Without a common factor they would span
     0.90–1.10.
   * Against a lognormal with the same sd of log (0.35), the lower tail is
     lighter (0.54 against 0.42) and the upper tail heavier (2.86 against
     2.11 at 99 %).
   * So no human window is much less atypical than half the average. A few
     percent are atypical everywhere, at two to three times it.
   * That tail sets the 5 % threshold. It is heavier held out than in-sample
     (2.86 against 2.38 at 99 %).

### Part 2: the pattern score (item 3)

| score | udio | riffusion | diffrhythm | yue | all, window | all, song mean [95 % CI] | flagged @ 5 %, song min / mean |
|---|---|---|---|---|---|---|---|
| flow | 0.741 | 0.796 | 0.809 | 0.880 | 0.807 | 0.834 [0.781, 0.877] | 37 % / 33 % |
| Gaussian | 0.731 | 0.782 | 0.807 | 0.867 | 0.797 | 0.820 [0.763, 0.866] | 30 % / 26 % |
| **pattern** | 0.535 | 0.610 | 0.559 | 0.585 | **0.572** | **0.601** [0.568, 0.638] | 14 % / 17 % |
| joint (labelled) | 0.605 | 0.652 | 0.674 | 0.728 | 0.665 | 0.709 [0.667, 0.750] | 23 % / 26 % |

* The per-generator columns are window AUROCs.
* Pooled song min: flow 0.823 [0.770, 0.866], Gaussian 0.814, pattern 0.579,
  joint 0.679.

Mean pattern shift per band, in val50 human sds (labelled reporting):

| source | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 |
|---|---|---|---|---|---|---|---|---|
| train (fit) | +0.03 | +0.08 | +0.00 | +0.01 | +0.02 | −0.06 | −0.04 | −0.06 |
| udio | −0.14 | +0.31 | +0.32 | +0.15 | −0.13 | −0.14 | −0.10 | −0.20 |
| riffusion | −0.92 | −0.60 | −0.18 | +0.50 | +0.39 | +0.48 | +0.64 | +0.32 |
| diffrhythm | −0.43 | −0.01 | −0.03 | −0.11 | +0.20 | +0.03 | +0.27 | +0.32 |
| yue | −0.58 | −0.24 | −0.05 | +0.26 | +0.20 | +0.25 | +0.24 | +0.32 |

5. **The pattern score barely detects.**
   * It scores 0.572 at window level and 0.601 for the song mean, against the
     Gaussian's 0.797 and 0.820.
   * Its interval excludes 0.5, so the pattern is not empty. But it holds a
     quarter to a third of the Gaussian's margin over chance.
   * It is not miscalibrated: the training windows sit within 0.08 human sd
     of val50 in every band.
6. **The joint score is worse than the Gaussian alone (0.665).**
   * It is a Gaussian density on the 8 log band norms, so it scores the common
     direction two-sidedly. Generators sit on the high side (section 16,
     "Conclusions").
   * Its other seven dimensions are the pattern's, which add little.
7. **Why: the generators' gap is itself mostly the common scale.** This
   corrects section 16's discussion.
   * That discussion explained points 3 and 5 by assuming each generator's gap
     is spread over the bands in proportion to the band's Σr.
   * A gap spread that way *is* a change of scale. The ratio cancels it
     exactly, just as it cancels the human τ.
   * So the ratio could only ever keep the part of the gap that is not
     proportional: the pattern departure of section 16's point 6. Item 3
     rested on that part being large. It is not: every per-band shift is under
     one human sd.
   * So the common factor is both the nuisance and most of the signal.
     Generator windows look like the most atypical human windows: atypical
     everywhere.
   * What the density measures, then, is overall atypicality τ, compared
     between the two classes. The human spread of τ (point 4) limits the
     AUROC, and the heavy human upper tail limits the 5 % operating point.
8. **Band 1's shift is partly τ in disguise.**
   * All four generators have a negative band-1 share (−0.14 to −0.92), as
     section 16's point 6 found.
   * But band 1 couples to τ at only half strength (point 2), so u_1 is not
     τ-free. A window with a larger τ has a smaller band-1 share even when its
     pattern has not changed.
   * That leakage alone predicts band-1 shifts in the order of the gaps in
     ‖w‖²: udio < riffusion < diffrhythm < yue. Udio, DiffRhythm and YuE follow
     it (−0.14, −0.43, −0.58).
   * Riffusion's −0.92 breaks the order, so Riffusion at least has a band-1
     narrowing of its own. That matches its band-1 spread of −1.9 in section
     16.
   * Udio's pattern differs from the other three (bands 2–3 up, band 8 down).
     There is no common generator pattern to target.
9. **The aggregate, on val50.**
   * For all four scores, the song mean beats min on AUROC (+0.006 to
     +0.030).
   * But for the flow and the Gaussian, min flags more at 5 %: 37 % against
     33 %, and 30 % against 26 %.
   * So the choice depends on which metric is the target. Section 17's
     reading 4 explains the AUROC side: min keeps window-to-window noise. Why
     the 5 % point goes the other way has not been established.

### Conclusions

* *Item 2, the factor is a pure scale:* confirmed for PCs 257–1,024, where the
  advance prediction held to ±0.01. Not confirmed for the top 128 PCs.
* *Item 3, a score that cancels the factor:* refuted as a lever. Cancelling τ
  cancels most of the generators' gap along with it.
* *The reading of sections 14 and 16 changes.*
  - "Swamped" is still true of the shift Δ that the probes read. It is 8–13
    human sds, but it reaches ‖w‖² only as Δ², which is 16–27 % of the gap.
  - What the density actually detects is the rest of the gap: the generators'
    excess of τ.
  - So any lever on this score has to shrink the human spread of τ and leave
    the generators' excess alone.
* *Section 17 says what is left:*
  - Conditioning on the work: ≤ +0.05 window AUROC. It is worth less if the
    conditioner also explains away part of the generators' excess along with
    the human works share, a real risk now that the excess is the same factor.
  - The recording level, which holds 40 %. What it is is not known.
  - The aggregate.
* *Every lever on the energy statistics of pooled MERT has now been tried:*
  - subsets of PCs and projections (section 16);
  - a better elliptical density (section 16);
  - ratios of band energy (here).
* *Using the shift Δ itself needs a direction known in advance.* A model
  trained on human music alone does not have one.
* *The remaining large levers are on the feature side* (section 14's
  proposals). On these features, proposal 1's conditioning is worth ≤ +0.05
  (section 17).

**Caveats.**
* One flow, one human split (val50), and 8 equal bands. Other band partitions
  were not tried, and should not be tried on these generators.
* The band-1 leakage argument (point 8) is qualitative. It rests on the
  coupling and the order of the gaps, not on a comparison at matched τ.
* The fit windows are in-sample for the whitening, so the fit's c understates
  the factor.

### Next

1. **Listen to the human tails** (section 12; section 17, reading 3). This is
   now the first item.
   * The upper tail of ‖w‖² is heavier than lognormal and sets the 5 %
     threshold, and 40 % of the factor lies between recordings.
   * Take the val50 recordings with the highest and lowest mean log ‖w‖². Are
     they live, amateur, old, or not music at all?
   * If the upper tail is a recognisable kind of recording, that says whether
     the human spread of τ is a property of human music or of SHS100K.
2. **Optional, cheap: settle point 8.** Compare each generator's band-1 share
   with human windows of the same ‖w‖² (a comparison at matched τ).
   * That decides whether a directed band-1 score is worth a dev-generator
     run.
   * Udio's near-zero shift already says it would not help the hardest
     generator.
3. The choice of aggregate (point 9), on val50.

---


## 20. Listening to the tails of τ, and a τ-trimmed Gaussian (2026-11-10)

Section 18's "Next" item 1, then a proposal it led to. The listening is done
for the absolute ranking; the trimmed Gaussian is written, not run.

### The listening

`scripts/listen_tails.py` on the flow's val50 cache (`mert-flow-unfrozen`),
both rankings. The author labelled the absolute ranking:
`data/results/listen-tail/absolute/tails.csv`. The within-work list is
written but not labelled yet.

**The header does not match section 18, and should not.** 6,680 windows, 1,670
recordings, mean ‖w‖² = 942.5. Window τ² quantiles: 0.56 at 1 %, 0.62 at 5 %,
0.88 at 50 %, 1.78 at 95 %, 2.99 at 99 %. Section 18's 976 and 0.54 / 0.87 /
1.87 / 2.86 come from section 16's evaluation cache: 300 val50 songs, not all
1,670 recordings. The runbook's check table quoted the wrong cache; it now
gives these numbers.

**Tally, labelled recordings only** (19 of 45):

| group | labelled | studio | amateur | old | not-music |
|---|---|---|---|---|---|
| high (top 20) | 13 | 10 | 2 | 1 | 0 |
| middle (5) | 2 | 2 | 0 | 0 | 0 |
| low (bottom 20) | 4 | 2 | 0 | 2 | 0 |

* **The high group is six works.**
  * *Deathcrush*, 6 recordings: heavy and black metal, and noise.
  * Prince's *1999*, 6: 8-bit, hyperpop, a keyboard lullaby version, synth
    pop, and pop the author dates to the 1970s.
  * *Bury a Friend*, 5: ambient, 8-bit, and Billie Eilish's own recording.
  * Three single recordings: a worn jazz tape, a house track, *Ptačí tanec*.
* **Whole works sit high.** The geometric-mean τ² of the recordings of
  *Deathcrush* is ≈ 2.2, of *Bury a Friend* ≈ 1.9 and of *1999* ≈ 1.5. The
  median recording is at 0.88. So the absolute top is mostly the works level,
  as the runbook's last row warned.
* **What the author heard in the high group.**
  * Four recordings could be called bad samples: a phone recording of a solo
    electric guitar, a very lossy noise/black-metal recording, a worn jazz tape
    and a noise piece that is "barely musical".
  * The other nine labelled ones are ordinary productions of styles the author
    judges rare in SHS100K: heavy and black metal, hyperpop, house, 8-bit,
    ambient, a lullaby, 1970s pop.
* **The low group** is mid-century vocal pop, crooners, jazz standards, tango
  and schlager. Two of its four labelled recordings are old. That is
  SHS100K's centre: standards and their covers. Old audio is not atypical in
  itself.
* **Reading, against the runbook's table.**
  * Not the first row: the high group is not mostly live, amateur or old (3 of
    13).
  * Not the second: no not-music.
  * The upper tail of τ is mostly *style that is rare in SHS100K*, at the works
    level, plus a minority of degraded recordings.
* **Limits.** 19 recordings of 45, one listener who knew the groups, and the
  absolute ranking only. The within-work ranking, which separates recordings
  from works, is the one that would show recording conditions, and it is
  unlabelled.

### Proposal (the author's): fit the density on the bulk

Drop the training windows whose τ² is above a threshold (2 suggested), so that
the density is fitted without the junk and comes out tighter, leaving less
room for false negatives. Test it with the Gaussian first, which lands within
0.01 AUROC of the flow, instead of training a flow blindly. The threshold is
an argument. The author's own caveat: the trim also drops rare genres (metal,
house), which then look even less human. The question is whether the trade is
net positive.

### Assessment, before the run

1. **Under the scale model the trim changes nothing.**
   * The kept windows are w = τ g with τ restricted. Their covariance is
     E[τ² | kept] Σ_g and their mean stays 0.
   * The refitted Gaussian is the old one up to a scale, so it ranks every
     window the same way. The AUROC and the share flagged at 5 % FPR are
     unchanged.
   * "Tighter" does not help by itself. The AUROC uses no threshold, and the
     operating point is set on human windows (5 % FPR), so it moves with any
     scale.
   * Strictly, the trim selects on ‖w‖² = τ² S, not on τ alone. Because S is
     a sum over ~900 directions (CV ≈ 0.05 against τ²'s 0.4–0.5), this adds only
     the small asymmetry of the shrinkage floor.
2. **The false positives are not in the training set.**
   * They are held-out human recordings of the same kinds: val50 here, any
     human music in use. The trim leaves them in the evaluation.
   * For the AUROC to rise, the refit has to rank generators below them. A
     change of scale cannot do that; only a change of shape can.
3. **Where the shape can change.**
   * Section 18: the top 128 PCs carry τ at about half strength, plus a
     variation of their own.
   * If the trimmed tail sits in particular directions, the refit becomes
     stricter or looser along them. That helps only if generators depart along
     those directions more than held-out human music does.
4. **The listening favours the cost side.**
   * 9 of the 13 labelled high recordings are ordinary music of rare styles.
   * A trim on ‖w‖² cannot tell those from junk, since both are just a large
     ‖w‖². It removes training windows of those styles, and held-out
     recordings of the same styles then score lower still.
5. **Literature.** This is a one-step trimmed likelihood: the idea behind
   robust covariance estimators such as the minimum covariance determinant
   (MCD; Rousseeuw, 1984). Those protect a fit from a contaminating minority
   that drags it. Under a scale mixture the tail only inflates the fit, and
   inflation does not change the ranking.
6. **What addresses rare styles** is not fewer of them in training. Either
   more coverage of them, or a density that judges style against content: the
   conditional p(style | content) of the main pipeline. The works level (36 %
   of τ, section 17) is the part of τ that content can explain.

**Follow-up (the author's): a fixed likelihood threshold.** The author agreed
that the AUROC should not move, and proposed flagging below a fixed
log-likelihood instead of below the 5 % human quantile. In the tightened model,
synthetic windows score lower and cross it.
* *Held-out human windows score lower by the same rule.*
  * Under the scale model, the refit scores a window C − ‖w‖² / 2k and the
    untrimmed Gaussian C − ‖w‖² / 2.
  * C is the same for both: the Gaussian is on standardized features, and the
    trim leaves their correlation unchanged.
  * So the refit flags log p′ < L on exactly the windows where the untrimmed
    Gaussian has log p < C − k (C − L). The windows are the same, so the TPR
    and the FPR are the same.
* *A trim at a fixed threshold is the untrimmed model with a looser
  threshold.*
  * A threshold picks a point on the ROC curve; it cannot move the curve.
  * Each extra synthetic song flagged costs exactly the extra human songs that
    the current model already trades for it.
* *A fixed likelihood threshold leaves the FPR uncontrolled.*
  * Held-out human music is less typical than training music: mean ‖w‖² is
    942–976 held out against 898 in-sample, with a heavier tail.
  * So a threshold calibrated on training likelihoods flags more than its
    nominal share of held-out human music, and the excess changes with every
    refit.
  * That is why detectors here are compared at a fixed human FPR.
* *What would make it work is the same as before:* a change of shape (band/k ≠
  1, ρ < 1). How much FPR to accept is a separate, legitimate choice, and it
  can be made on the current model.

**Second follow-up (the author's): an asymmetric cost.** The author prefers
false positives to false negatives, especially when the false positives are
noisy, experimental or non-musical recordings. The bet is that MoM holds no
such samples, so the false negatives saved outnumber the false positives
added.
* *The preference is legitimate, and it is a choice of operating point.*
  * For example a higher FPR (10–20 %), or the threshold that maximises
    TPR − FPR.
  * It does not need the trim: the untrimmed model reaches the same points by
    moving its threshold.
  * No operating point changes the AUROC, which averages over all of them.
* *The listened recordings are already false positives at 5 %.*
  * Every one of the 20 high recordings has a window with τ² ≥ 3.17, above
    the same cache's 99 % window quantile (2.99).
  * With 4 windows per song and song = min over windows, at most 4 × 1 % =
    4 % of human songs can have a window above 2.99. So the 5 % threshold lies
    at or below 2.99, and all 20 are flagged today (Gaussian; the flow ranks
    nearly alike).
  * A looser threshold adds the next tier: human songs below the top 5 %,
    which nobody has listened to. The middle group suggests they are ordinary.
* *The missed synthetic songs sit in the human bulk, not in the tail.*
  * At 5 % FPR, only 34–51 % of synthetic songs are flagged (val50, test50).
  * Catching the rest means flagging human songs of similar ‖w‖², which are
    less atypical than the listened tail.
  * Whether MoM itself contains odd samples does not enter.
* *The script now measures the bet* (item 4 of `trim_tau.py`).
  * Each trim is scored at the untrimmed refit's 5 %-FPR threshold, kept as
    a fixed log density.
  * It reports the human FPR and synthetic TPR there, the untrimmed TPR at
    the same FPR, and the human songs newly flagged, by key, to listen to.
  * Prediction: the TPR equals the untrimmed TPR at the same FPR within a few
    songs. The newly flagged human songs are not mostly noise, amateur or
    not-music.

**Prediction, fixed before the run.**
* *band/k* (below) at 1.00 ± 0.02 for bands 3–8 at every threshold. Above 1
  for band 1 (PCs 1–128): the trim selects on τ, which couples weakly there,
  so band 1 shrinks less. Band 2 in between.
* *ρ*, the rank correlation of evaluation scores with the untrimmed refit,
  ≥ 0.99 at every window-level t ≥ 2.
* *ΔAUROC* (song = min, pooled) within ±0.01 at every t ≥ 1.5, and its
  interval contains 0. No prediction of the sign.
* A gain is believable only if it shows on the dev generators (riffusion,
  diffrhythm) and comes with band/k departing from 1. Otherwise it is noise.

### The script

`scripts/trim_tau.py` (written 2026-11-10, not run).
* *τ² per training window:* every window of the flow's training cache goes
  through the checkpoint's layer mix. τ² is ‖w‖² under the checkpoint's
  Gaussian, divided by the training mean (in-sample, mean 1). The header also
  prints the held-out mean, to convert listen_tails.py's val50-normalised
  values.
* *Trim levels:* `--levels window recording`. Keep the windows with τ² ≤ t, or
  every window of the recordings whose geometric-mean τ² ≤ t (the statistic
  the listening ranked by). Thresholds: `--thresholds`, default 1.25 1.5 2 3.
  The header prints the training τ² quantiles and the table the share each t
  keeps, so how much each removes is read off the run.
* *Refit:* exactly train_mert_flow.py's Gaussian, i.e. `MertFlow.set_moments`
  on the kept windows' mix moments with the checkpoint's shrinkage. A refit
  on all windows ("none") is the reference, and is checked against the
  checkpoint's own Gaussian.
* *Diagnostics:* k, band/k over 8 bands, the mean shift, ρ, and the share of
  held-out human windows (or songs) above t.
* *Operating points:* the untrimmed refit's TPR at 5, 10, 20 and 30 % FPR, and
  each trim at the untrimmed 5 %-FPR threshold kept as a fixed log density
  (second follow-up).
* *Detection:* song-min AUROC per generator, pooled over all, over the dev
  generators and over the others; pooled window AUROC; share flagged at 5 %.
  Δ against "none" with a paired bootstrap interval (human by work, generators
  by song, the same resamples for every threshold).
* *Input:* the flow's training cache (`s3://$BUCKET/training-1/mert-flow/cache/train`,
  ~10 GB; `layer_stats.pt` is not needed) and section 16's val50 evaluation
  cache (`$CACHE/eval-val50` by default, or `--eval-cache`).

```bash
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/train $CACHE/train \
    --exclude layer_stats.pt --only-show-errors
python -u scripts/trim_tau.py --checkpoint $FLOW --train-cache $CACHE/train \
    --eval-cache $CACHE/eval-val50 2>&1 | tee ~/trim_tau.log
```

*If `$CACHE/eval-val50` is gone* (it lives on NVMe), first look for a copy:
`aws s3 ls s3://$BUCKET/training-1/ --recursive | grep 'eval-val50/meta.json'`.
Otherwise rebuild it. `evaluate_mert_flow.py` builds it with the same sample as
section 16 (300 songs per source, seed 0). MoM streams from S3, but the 300
human tracks must be on local disk, so fetch only those:

```bash
cd ~/Tesis
ls $DATA/manifests/val50/tracks.jsonl || { aws s3 cp $RUN_S3/preprocessing/manifests.tgz /tmp/manifests.tgz \
    && tar xzf /tmp/manifests.tgz -C $DATA; }
python - > /tmp/val50_eval_tracks.txt <<'PY'
import os, sys
from pathlib import Path
sys.path[:0] = ["scripts", "."]
import evaluate_mom as em
songs = em.deterministic_sample(em.human_songs(Path(os.environ["DATA"]), "val50", 20.0), 300, 0)
print("\n".join(s.location for s in songs))
PY
wc -l < /tmp/val50_eval_tracks.txt                              # 300
sed 's#^audio/##' /tmp/val50_eval_tracks.txt \
  | xargs -P 32 -I{} aws s3 cp --only-show-errors "$AUDIO_S3/{}" "$DATA/audio/{}"
python -u scripts/evaluate_mert_flow.py --checkpoints $FLOW --human-split val50 --codec none \
    --eval-dir $CACHE --data-root $DATA --bucket $BUCKET 2>&1 | tee ~/eval_val50.log
aws s3 sync $CACHE/eval-val50 s3://$BUCKET/training-1/mert-flow/cache/eval-val50 --only-show-errors
```

`--codec none` builds only the original-audio condition (the default would
also build an mp3:64k one). The last line keeps a copy for the next stop.
*Check:* a rebuilt cache must reproduce section 18's val50 pooled song-min
AUROCs: flow 0.823, Gaussian 0.814. `evaluate_mert_flow.py` prints both, and
`trim_tau.py`'s `checkpoint` row prints the Gaussian one.

### Results (2026-11-10)

`checkpoints/mert-flow-unfrozen/trim_tau_val50.json` and `~/trim_tau.log` on
the box. The evaluation cache is section 16's, restored from
`s3://$BUCKET/training-1/mert-flow/cache/eval-val50`.

**Checks pass.**
* Training: 203,372 windows, 50,843 recordings, 959 works. Mean ‖w‖² = 897.5
  in-sample (Σr = 898).
* Held out: 1,200 windows, mean ‖w‖² 977.5 (section 18: 976).
* The refit on all windows reproduces the checkpoint's Gaussian to 0.0095
  nats. Both give AUROC 0.8138, and section 18's Gaussian song min was 0.814.
* Training τ² quantiles at 50 / 90 / 95 / 99 / 99.9 %: windows 0.91 / 1.38 /
  1.62 / 2.42 / 4.29, recordings 0.92 / 1.30 / 1.51 / 2.16 / 3.61.

**Shape and detection.** Song = min over windows. Δ is against "none", with a
paired 95 % interval. Band 2's band/k is 1.002–1.006 throughout.

| trim | kept windows | band 1 /k | bands 3–8 /k | ρ | AUROC all | Δ all | Δ dev | Δ others | flagged @ 5 % |
|---|---|---|---|---|---|---|---|---|---|
| none | 1.000 | 1 | 1 | 1 | 0.814 | — | — | — | 0.302 |
| window 3 | 0.996 | 1.007 | 0.998–1.000 | 0.9998 | 0.815 | +0.002 [+0.001, +0.002] | +0.002 | +0.001 | 0.306 |
| window 2 | 0.979 | 1.015 | 0.995–0.999 | 0.9989 | 0.818 | +0.004 [+0.003, +0.006] | +0.005 | +0.003 | 0.312 |
| window 1.5 | 0.930 | 1.024 | 0.993–0.997 | 0.9969 | 0.821 | +0.007 [+0.005, +0.009] | +0.008 | +0.005 | 0.306 |
| window 1.25 | 0.848 | 1.024 | 0.992–0.996 | 0.9942 | 0.818 | +0.004 [−0.005, +0.011] | +0.005 | +0.003 | 0.263 |
| recording 3 | 0.998 | 1.003 | 0.999–1.000 | 0.9999 | 0.815 | +0.001 [+0.000, +0.001] | +0.001 | +0.001 | 0.305 |
| recording 2 | 0.986 | 1.009 | 0.996–0.999 | 0.9991 | 0.818 | +0.004 [+0.003, +0.005] | +0.004 | +0.004 | 0.310 |
| recording 1.5 | 0.948 | 1.016 | 0.994–0.998 | 0.9970 | 0.821 | +0.008 [+0.005, +0.010] | +0.009 | +0.006 | 0.309 |
| recording 1.25 | 0.876 | 1.019 | 0.993–0.997 | 0.9942 | **0.824** | **+0.011 [+0.007, +0.015]** | +0.012 | +0.010 | 0.292 |

**Operating points.** The untrimmed refit's curve catches 0.302 / 0.537 /
0.698 / 0.792 of the synthetic songs at 5 / 10 / 20 / 30 % human FPR, the dev
generators and the others alike. Each trim, at the untrimmed 5 %-FPR threshold
kept as a fixed log density:

| trim | human FPR | TPR | untrimmed TPR at that FPR | difference | human songs newly flagged |
|---|---|---|---|---|---|
| window 1.25 | 0.080 | 0.474 | 0.470 | +0.004 | 9 |
| window 1.5 | 0.070 | 0.416 | 0.398 | +0.018 | 6 |
| window 2 | 0.060 | 0.355 | 0.365 | −0.010 | 3 |
| window 3 | 0.053 | 0.318 | 0.321 | −0.003 | 1 |
| recording 1.25 | 0.073 | 0.448 | 0.447 | +0.001 | 7 |
| recording 1.5 | 0.063 | 0.395 | 0.374 | +0.021 | 4 |
| recording 2 | 0.057 | 0.340 | 0.358 | −0.018 | 2 |
| recording 3 | 0.053 | 0.310 | 0.321 | −0.011 | 1 |

No trim stops flagging any human song that "none" flags.

**The predictions, scored.**
* *band/k:* held. Bands 3–8 are at 0.992–1.000 (1.00 ± 0.02 predicted), band
  1 is above 1 (1.003–1.024), and band 2 is in between.
* *ρ ≥ 0.99 for window trims at t ≥ 2:* held (0.9989 and 0.9998). Every trim
  is at ≥ 0.994.
* *|ΔAUROC| ≤ 0.01 for t ≥ 1.5:* held (at most +0.008).
* *"Its interval contains 0": wrong.*
  * Every trim except window 1.25 gains, with a paired interval above 0, on
    the dev generators and the others alike.
  * The intervals are narrow because both scores are on the same songs and
    rank them almost alike (ρ > 0.99).
* *Fixed threshold, TPR equal to the untrimmed TPR at the same FPR within a
  few songs:* held on average, not row by row.
  * The differences run from −0.018 to +0.021, mixed in sign, and average
    0.000.
  * One human song is 1/300 of FPR. At the curve's slope between 5 and 10 %
    FPR (4.7), that is ±0.016 TPR, so the differences are within the
    resolution of the FPR estimate.

**Reading.**
1. **The trim is nearly a pure scale, as predicted.** Rank agreement is
   0.994–0.9999. The one departure the diagnostics show: the top 128 PCs
   shrink 0.3–2.4 % less than the rest.
2. **That small departure buys a small, real AUROC gain.**
   * +0.001 to +0.011, growing with the trim, on the dev generators and the
     untouched ones alike.
   * Best: dropping the 12 % of training recordings with geometric-mean τ² >
     1.25. That gives 0.824 against 0.814, +0.011 [+0.007, +0.015], level
     with the flow on the same songs (0.823, section 18).
   * The sweep stops at 1.25, so the gain may not have peaked.
3. **Recordings are a better unit than windows.**
   * At similar kept fractions, recording trims gain at least as much.
   * The deepest window trim becomes unstable: its interval spans 0 and its
     flagged share drops to 0.263.
4. **The gain is not at the 5 % operating point.**
   * The flagged share moves by −0.039 to +0.010, and recording 1.25 lowers
     it (0.292).
   * The AUROC gain is spread over the rest of the curve.
   * The 5 % share is set by the 15th human song, so it is noisy anyway.
5. **The author's fixed-threshold trade is a threshold move.**
   * Up to the FPR resolution, every trim lands on the untrimmed curve.
   * The table shows the curve is steep. Going from 5 % to 10 % FPR raises
     the share of synthetic songs caught from 0.30 to 0.54, with no trim.
   * If a higher FPR is acceptable, choosing it is the largest lever here.
     But it is a choice of operating point, to be fixed before test50, and it
     leaves the AUROC where it is.
6. **A guess at the mechanism: band 1's relative weight, not the junk as
   such.**
   * The refit is relatively looser along the top 128 PCs and stricter along
     the rest. Those PCs are the dominant directions of human variation, and
     they carry a variation of their own besides τ (section 18).
   * band/k sees only per-band variances, not rotations, so this is a guess.
   * If it is right, rescaling band 1 of the untrimmed Gaussian reproduces the
     gain without discarding any data. Not tested.

**The newly flagged human songs, listened to (the author, 2026-11-10).** Many
are ordinary music; some are experimental or noisy recordings. The prediction
held: the false positives a fixed threshold adds are not mostly junk.

**Next.**
1. *Done:* listen to the newly flagged human songs (above).
2. If the trim is pursued:
   * Extend the recording-level sweep below 1.25 (e.g. 1.0 and 1.1) on val50.
   * Choose on the dev generators, then score test50 once.
   * Training a flow on the trimmed set needs a keep-list option in
     `train_mert_flow.py`.
3. Optional, the mechanism: apply the trim's per-band ratios to the untrimmed
   Gaussian.
4. Label the within-work list. It decides whether the recordings level of τ
   (40 %, section 17) is production, which the absolute list cannot show.

---

## 21. A convolutional autoencoder before the flow, or a content-conditional scale (2026-11-10)

A discussion, not a run.

**Proposal (the author's).** Add a convolutional autoencoder to the pipeline
to enrich the features the flow receives, for better separation between human
and synthetic music.

**Assessment: unlikely to help.**
1. **The information is not missing.** Linear probes on the same pooled
   features separate every generator at 0.999–1.000 (section 13). Detection
   is limited by the human-only score, not by the features.
2. **The density reads spread, and human spread overlaps the generators.**
   * Section 16: the probe reads the generators' shift, the density mostly
     their spread.
   * Sections 17–20 say what the human spread is: rare styles at the works
     level, plus a minority of degraded recordings.
   * An autoencoder trained to reconstruct human music learns that spread
     first. To first order its objective is PCA's.
3. **A reconstruction bottleneck keeps the wrong directions.**
   * Along the top PCs, generators sit inside the human core: their top 4–32
     PCs score 0.39–0.52 (section 16). They differ along the rest.
   * A bottleneck keeps the top directions and drops the rest.
   * The main pipeline's learned encoders cost 0.22 AUROC (section 11).
4. **A more flexible density does not help either.** The flow beats the
   Gaussian by ≤ 0.01, and the trims of section 20 by ≤ 0.011.
5. **On spectrograms, it would reopen the codec confound.** The MERT flow was
   cleared of it (section 15); a low-level model would need clearing again.

*Where an autoencoder could still earn its place:* as a temporal model over the
MERT frames, with its reconstruction error as the score rather than its latent
as features. Time pooling discards timing and dynamics, which the thesis
counts as style. That needs a new MERT pass, so it is lower priority.

**Recommended lever: a content-conditional scale.**
* **Why.**
  * The human false positives are rare styles (section 20), and 36 % of the
    variance of log τ² lies between works (section 17).
  * A density that expects metal to be atypical forgives metal for sounding
    like metal.
  * This is p(style | content) to first order. It is the thesis's own
    hypothesis, and it is untested on the MERT-only pipeline.
* **Why a scale, not a mean.**
  * τ is a common magnitude: a work sits far from the centre in every
    direction at once (section 18).
  * A conditional Gaussian N(Ac + b, Σ) moves the centre and leaves the scale
    alone, so it cannot remove the works level of τ.
  * The conditioner has to predict the scale: x | c ~ N(μ, τ̂²(c) Σ). The
    score is then −½ ‖w‖² / τ̂²(c) − (F/2) log τ̂²(c).
* **The cheapest test, from caches already on disk.**
  * *c:* cover-invariant directions of the pooled features, from an LDA with
    the training works as classes. These are directions that vary between
    works and not between covers of one work. Every training key carries its
    work.
  * *τ̂²(c):* a regression of log τ² on c fitted on training windows, e.g.
    the mean log τ² of the k nearest training works in c-space. A linear
    regression cannot work, because τ is far-from-centre in any direction.
  * *Read on val50:*
    * the share of held-out human log τ² variance that τ̂ explains (the works
      level, 36 %, is the ceiling);
    * the AUROC, on the dev generators and the others;
    * τ̂ for each generator.
* **Ceiling and risk.**
  * Section 17 put the gain at about +0.05 window AUROC at best.
  * The risk is excusing the generators: if they project onto
    "atypical-looking content", τ̂ rises for them too. The per-generator τ̂
    shows this directly.

**Smaller levers, about 0.01 each.**
* Song mean instead of min: +0.011 for the flow on val50 (section 18), but it
  flags fewer songs at 5 %.
* A deeper recording-level trim (section 20).

### The run (script written 2026-11-10, not run)

`scripts/content_scale.py`, the cheapest test above.
* *Content:* an LDA over the 959 training works in the Gaussian's whitened
  coordinates. η_j is the between-work share of direction j's variance. The
  top `--dims` directions (default 8, 32, 128) are scaled to unit within-work
  variance.
* *Scale-free:* each window's content is c / ‖w‖, averaged over its recording.
  Under w = τ g this does not depend on τ, so a window's own atypicality
  cannot leak into what is expected of it. Without this, generators, which
  sit far out, would be expected to sit far out and be excused automatically.
* *Expected atypicality:* the mean log τ² of the `--k` (default 20) nearest
  training works. It is calibrated by least squares on the training
  recordings, with each recording's own work left out.
* *Scores:*
  * *density*: log N(x; 0, τ̂² C), the checkpoint's Gaussian with the
    predicted scale.
  * *ratio*: −‖w‖² / τ̂².
* *Reported:*
  * r² of log τ̂² against log τ², on training recordings (own work left out)
    and on val50 human songs.
  * The ceiling: an oracle that predicts each song from the other songs of
    its work.
  * The "excuse" per generator: its mean log τ̂² minus the humans'.
  * Detection as in section 20, with a paired bootstrap Δ against the
    unconditional Gaussian.

**Prediction, fixed before the run.**
* The content directions recover less than half of the oracle's r² on val50.
* ΔAUROC (song min, all) lies in [−0.01, +0.03] for every setting. None
  reaches section 17's ceiling of about +0.05.

**Reading.**
* A gain counts if it shows on the dev generators and the others alike, and
  comes with a held-out r² clearly above 0.
* The excuse column says how much of each generator's distance was forgiven
  along with the humans'.
* Settings are chosen on the dev generators; test50 is scored once,
  afterwards.

```bash
python -u scripts/content_scale.py --checkpoint $FLOW --train-cache $CACHE/train \
    --eval-cache $CACHE/eval-val50 2>&1 | tee ~/content_scale.log
```

### Results (2026-11-10)

`checkpoints/mert-flow-unfrozen/content_scale_val50.json` and
`~/content_scale.log` on the box. Same caches as section 20.

**Header.**
* Only 2.9 % of the whitened variance lies between works. The LDA still
  finds strongly work-specific directions: η = 0.68 for the first, 0.35 for
  the 8th, 0.15 for the 32nd and 0.05 for the 128th.
* Oracle r² (a recording's log τ² from the other recordings of its work):
  0.237 on training, 0.449 on the 300 val50 human songs.
* The val50 oracle is noisy, with ~6 songs per work, and probably
  understates val50's true works share. The training one, with ~53
  recordings per work, is precise.

| setting | b | r² train | r² held out | excuse udio / riffusion / diffrhythm / yue | AUROC all, density | Δ density | AUROC all, ratio | Δ ratio |
|---|---|---|---|---|---|---|---|---|
| d = 8 | 1.35 | 0.299 | 0.449 | +0.25 / +0.29 / +0.22 / +0.31 | 0.807 | −0.006 [−0.011, −0.002] | 0.665 | −0.149 [−0.171, −0.123] |
| d = 32 | 1.59 | 0.380 | 0.559 | +0.28 / +0.35 / +0.21 / +0.34 | 0.809 | −0.005 [−0.010, −0.000] | 0.646 | −0.167 [−0.196, −0.134] |
| d = 128 | 1.93 | 0.393 | 0.554 | +0.27 / +0.35 / +0.19 / +0.32 | 0.809 | −0.005 [−0.009, −0.000] | 0.652 | −0.162 [−0.192, −0.129] |

* All rows use k = 20. The untrimmed Gaussian scores 0.814.
* The generators' actual excess of log τ² over human songs is +0.28 / +0.40 /
  +0.49 / +0.59.
* The dev generators and the others move alike.
* Flagged at 5 %: density 0.29–0.31, ratio 0.23–0.24, against 0.30.

**The predictions, scored.**
* *"Less than half of the oracle's r²": wrong.* The predictor matches or
  beats the oracle: 0.45–0.56 against 0.449 held out, 0.30–0.39 against
  0.237 in training.
* *"ΔAUROC in [−0.01, +0.03]":* held for density (−0.005 to −0.006). Wrong
  for ratio (−0.15 to −0.17). No setting gains.

**Reading.**
1. **The conditioner predicts atypicality very well, for humans and
   generators alike.**
   * On val50 human songs it explains 45–56 % of the variance of log τ².
   * It also expects the generators to be atypical: their predicted excess is
     39–99 % of their actual one. Udio is excused almost entirely (0.278 of
     0.281 at d = 32), diffrhythm least (0.21 of 0.49).
   * So the ratio score, which divides the predicted atypicality out, takes
     udio below chance (0.47). Its per-generator AUROCs order by how much was
     left unexcused.
   * The density score's log-det term holds most of it back, and it still
     loses 0.005.
2. **What the LDA found is style, not content.**
   * In training, the predictor never sees a recording's own work, yet it
     explains more (0.38–0.39) than the recording's work does (0.237). It is
     reading the recording's own position, not just its work's.
   * The directions are "between works", but in SHS100K covers of a work
     often share genre and production: every *Deathcrush* cover is metal.
     Cover invariance does not make a direction style-blind.
   * Conditioning style on them normalises style away, the generators' along
     with the humans'.
   * The scale-free guard (c / ‖w‖) cannot tell these apart. It is exact only
     under the pure scale model, which fails in the top PCs (section 18),
     where between-work variance lives.
3. **The same pattern as section 18.**
   * There, cancelling the common factor cancelled the signal. Here,
     predicting human atypicality also predicts the generators'.
   * Read together: on pooled MERT, what makes generators atypical is largely
     what makes rare human styles atypical. A score built from MERT alone can
     explain both or neither.
   * Separating them needs information that is blind to style by
     construction.
4. **For the thesis.** This supports the design's insistence that the
   conditioner of p(style | content) be free of style. It also warns that
   cover-contrastive training alone may not deliver that, for the reason in
   point 2.

**Next.**
1. *If the conditioning thread continues:* a content descriptor that is blind
   to timbre and production by construction, such as key-normalised
   beat-synchronous chroma (the alignment pipeline's features). The same
   script with c from chroma.
   * The question is whether the generators' excuse falls faster than the
     humans' r².
   * Training chroma probably exists already: `align_covers.py` computed it
     for every downloaded track and archived it at
     `$RUN_S3/preprocessing/chroma.tgz` (to verify: which splits, how many
     of the 50,843 recordings). Only the MoM songs would need a CPU chroma
     pass.
2. *Otherwise, consolidate the MERT-only detector:*
   * Fix the protocol on val50 dev: aggregate (mean or min), trim depth and
     the operating FPR.
   * Score test50 once.

---

## 22. The positive pairs do not share content, and a test of disentanglement (2026-11-11)

A discussion, no run. The author listened to the positive pairs the content
encoder trained on (`scripts/listen_pairs.py`).

### The observation (the author's)

* Many pairs do not match in content at all. Some do; others match only
  vaguely, or only over a fragment of the 20 s window.
* The conclusion drawn: what the content encoder learned as content is not
  content. "Covers share content" is too idealistic. Some artists change a
  song substantially in their version.
* Two ways out: drop the disentanglement idea, or change how positives are
  made.
* *Proposal A:* extract melody, harmony, rhythmic structure, lyrics and other
  content elements with existing models, after bringing all covers of a work
  to one key, and keep window pairs that match above a threshold.
* *Proposal B:* an evaluation task showing the separation is real, beyond
  losses and retrieval metrics. The example: linear heads predicting major vs
  minor, one on content, one on style. Content should do it well. Style should
  do it worse and more noisily, though not impossibly, because style and
  content are not independent. Equal accuracy means no disentanglement.

### What the listening changes

* Nothing in the current detector depends on the encoders: it is MERT-only
  since section 11. The listening concerns the route of `CLAUDE.md` (Proposal
  1 of section 14), not the recent numbers.
* It agrees with what the encoders did. The `mqa-w100` latents scored 0.20
  below pooled MERT (section 11), and the work mAP plateaued at 0.224
  (section 9).
* No earlier entry measured pair quality against a human judgement.
  `validate_alignment.py` measured only how non-covers score. This listening
  is the first ground truth.

### Why the pipeline produces such pairs

Six mechanisms in the current code produce what was heard. The first five can
be measured from the alignment files, without new models.

1. **The threshold admits 1 in 20 non-covers.** `--min-score 0.2` is the 95th
   percentile of scores between *different* songs (`align_covers.py:19`,
   measured on 50 val tracks). `--kept-per-song` walks a work's candidates
   until K pass, so works with few true matches fill their quota with pairs
   just above the threshold.
2. **Matches are relative to each pair.** `smith_waterman_path` binarises the
   similarity at a quantile of the pair's own matrix (`align_covers.py:242`).
   The top cells count as matches whatever their absolute similarity, so two
   unrelated songs in one key with common progressions still produce diagonal
   runs.
3. **Chroma is harmony.** Melody is never checked. A verse and a chorus over
   the same progression align with each other.
4. **Windows run past the aligned stretch.** Anchors are spread over the whole
   path, ends included (`extract_mert_features.py:196`), and each window
   reaches 10 s either side of its anchor. The path can also contain gaps
   (vertical or horizontal steps).
5. **Fixed clock time, different tempo.** Both windows are 20 s. With tempo
   ratio r they cover different numbers of beats, and at best min(r, 1/r) of
   the window corresponds: 100 against 130 bpm leaves ~77 %. "Matches only in
   a fragment" fits 4 and 5.
6. **Label noise in SHS100K:** medleys, reworkings, wrong videos.

If the `same_content` column of `pairs.csv` was filled in, these can be
checked against it: score, OTI, tempo ratio, the window's path coverage, gap
fraction.

### A problem better pairs do not fix

* Section 21 found that the directions separating works in pooled MERT are
  style: covers of a work often share genre and production.
* A contrastive loss whose negatives are other works rewards whatever separates
  works. Style shared within a work is such a feature, so even perfect pairs
  leave the shortcut open.
* Two changes aim at it directly:
  - *Positives that match in content and differ in style.* Require different
    performers, and drop near-duplicates (re-uploads, the same artist's live
    version).
  - *Negatives with the same style and different content:* other works by the
    same performer. SHS100K lists performers. With a crude name normalisation,
    ~18,800 performers have ≥ 2 works, covering ~102k of the ~130k listed
    recordings. This makes "ignore style" a term of the loss rather than a
    hope.

### Proposal A, assessed per cue

| cue | what it adds | caveat |
|---|---|---|
| melody (vocal separation + f0, key-normalised with the OTI) | the strongest addition: what chroma misses | f0 fails on dense mixes and instrumentals; a GPU separation pass |
| chords, key-relative | little beyond chroma | common progressions match across unrelated songs |
| rhythm | beat and bar positions place both windows on the same bars (fixes 5) | **as a similarity criterion it selects pairs with the same groove and arrangement, i.e. pairs that share style**: the wrong positives |
| lyrics (ASR on separated vocals) | strong confirmation for sung covers in one language | fails on translations and instrumentals; costly at scale. Evidence, not a requirement |

* The threshold has to be calibrated on human labels, which the author's
  listening started.
* A second listening pass on the re-mined pairs, labelled blind to the score,
  measures the improvement.

### Proposal B, assessed and extended

The idea is right, and it should become the gate: no encoder goes back into the
detector without passing it. Mode is the right attribute: the content encoder
is trained to be key-invariant, so it should not know the tonic, but mode
survives transposition. Four additions.

1. **Both directions.** Major/minor tests only "style is blind to content". An
   empty style branch passes it, and a content branch that copies MERT passes
   the content half. It needs the mirror: a style attribute content should
   not predict.
2. **A label-free 2×2 from SHS metadata.**

   | task | content should be | style should be |
   |---|---|---|
   | same work, different performer (cover retrieval) | high | low |
   | same performer, different work (performer retrieval) | low | high |

   * Disentanglement is the diagonal against the off-diagonal. Only the
     top-left cell has been measured (work mAP, sections 1–9).
   * Within val50 and test50 (listed recordings, before download losses),
     ~530 performers have ≥ 2 works inside one split, covering ~1,700
     recordings. That is thin. If needed, the candidates can be widened to the
     performer's training recordings of other works.
3. **Named attributes by probes.**
   * For content: mode.
   * For style, given labels: vocal vs instrumental, live vs studio (the
     `kind` vocabulary of section 20), singer register.
   * Mode labels can come from a key estimator (a CNN key model, or key
     profiles on the chroma already computed). Keep the windows where two
     estimators agree.
   * The ceiling is not 100 %: mode is ambiguous in much music (modal, blues).
4. **References and hygiene.**
   * Rows: pooled MERT (entangled: high everywhere), window chroma statistics
     (content by construction), a randomly initialised encoder (chance). The
     learned branches are read between them.
   * Split the probes by work, and by performer for the style task.
   * Use linear and small MLP probes: the claim "style is blind" needs the MLP
     to fail too. Add a shuffled-label control task for each probe.
   * The confound the author named (mode correlates with genre and performer)
     cannot be removed on SHS100K. The clean version is factorial data: the
     same MIDI rendered with many instruments and productions, where content
     and style are independent by construction. A later step.

### Plan, by cost

1. Keep the hypothesis; stop using the current encoders. The listening says
   their content is not content, and sections 11 and 21 agree.
2. **Test the hypothesis without an encoder** (section 14's "stronger test",
   section 21 Next 1): condition on chroma, which is blind to style by
   construction. If a real content variable does not help, re-mining pairs and
   retraining is not worth it for the detector.
3. **Build the evaluation suite** of Proposal B and score `mqa-w100` and the
   reference rows. It puts a number on the listening and is needed before any
   retraining.
4. Only if 2 is positive: re-mine pairs (calibrated on labels; beat-placed
   windows; path coverage; a melody check; different performers;
   deduplication), add same-performer negatives, retrain, gate on 3.

Steps 2 and 3 are independent.

*Prediction for step 3 on `mqa-w100`:* both branches well above chance on
performer retrieval, the content branch near pooled MERT's, and the style
branch at most slightly worse than content on mode.

### Follow-up (2026-11-11): the author's reply

**Five changes to the pair pipeline (the author's).**
1. Raise `--min-score`.
2. Lower `--kept-per-song`.
3. Let works with few good matches stay below K instead of filling up with
   bad pairs. Uneven pair counts per work are acceptable within limits.
4. Use melody and rhythmic structure (time signature) to inform matching.
5. Shorter windows, so less of each window runs past the matched stretch;
   the trade-offs need evaluating.

**Assessment.**
* *A correction to point 1 of "Why the pipeline produces such pairs".* The
  selection already does 3. `write_selection` keeps only pairs at or above
  `--min-score`; a work with fewer just keeps fewer, and the log counts it as
  "ran out of candidate pairs" or "hit the candidate budget". What point 1
  should have said: a work with few true matches *walks more candidates*, and
  each is one more chance for a non-cover to clear a threshold set at the
  non-covers' 95th percentile. Such works end up with a larger share of false
  pairs. The levers are the threshold (1) and the candidate budget
  (`--max-pairs-per-song`).
* *1, a higher threshold:* yes, the main lever. Calibrate it on labelled pairs:
  the score at which the labelled-bad share falls below a target. Caveat: the
  score is normalised by the shorter track, so a high threshold favours covers
  that match over most of their length, i.e. similar structure, and often
  similar arrangement.
* *2, a lower K:* alone it does not raise quality. The selection keeps the
  *first* K passing pairs in round-robin order, not the best K. With a fixed
  step budget, fewer pairs also means more passes per pair, which sections
  5–9 tied to work memorisation. To make K a quality lever, keep the K
  highest-scoring passing pairs, with the round-robin's recording diversity as
  the tie-break.
* *3:* already the behaviour.
* *4, melody and meter:* melody yes (the table above). Meter is closer to
  content than groove is: matching on time signature does not select for a
  shared arrangement the way matching rhythm patterns would. Estimators confuse
  3/4, 6/8 and 4/4, so as a hard filter it would drop valid pairs. Downbeats
  are most useful for placing windows on bar boundaries.
* *5, shorter windows:* S is shared by every cache and by the detector, so
  changing it means re-extracting everything. A shorter window also holds
  fewer chords, a weaker content signal. A cheaper fix for the same problem:
  keep S and accept an anchor only if the alignment path covers most of both
  windows (say ≥ 80 % of each window's beats map inside the other window).
  That removes anchors at the path's ends and pairs with a large tempo ratio
  without touching S. Its cost: covers with very different tempos give no
  pairs, and tempo is style, so the positives teach less tempo invariance.
  Shorter S only if the coverage filter leaves too few pairs.

**The style-in-content concern (the author disagrees).**
* *The author's view:* covers of a work often differ in genre and style (heard
  while listening), so the content encoder should learn to leave style out;
  the same style does not mean the same content.
* *Agreed in part.* SHS100K's own lists show both cases. "Wolverton Mountain"
  (train) by Claude King, Nat King Cole with orchestra and Southern Culture on
  the Skids spans country, vocal pop and rock. "Isn't It a Pity" (val) by
  Sarah Vaughan, Ella Fitzgerald and Mel Tormé is orchestral jazz vocal
  throughout. Section 21's "every *Deathcrush* cover is metal" is the extreme
  case, not the typical one.
* *What varied positives do:* each pair that differs in style pushes the
  content encoder to ignore that difference. The force is real and grows with
  the style variation within works.
* *What they leave:* a style feature only *partly* shared within works still
  ranks same-work candidates above random ones on average, and the
  contrastive loss uses anything that ranks. It is penalised only when a
  negative shares the anchor's style, which random negatives from other works
  rarely do.
* *Which wins is empirical.* The measurements so far are on pooled MERT, not
  on the encoder: 36 % of the variance of log τ² lies between works (section
  17), and section 21's work directions carried style. The evaluation suite's
  "same performer, different work" cell measures it on the encoder. If content
  retrieves performers well above chance, add same-performer negatives; if
  not, the author is right and they are unnecessary.

**Decided (the author).** If the disentanglement route continues, the mode
probe (major/minor from content and from style) is its evaluation task.

---

## 23. A Gaussian conditioned on chroma (2026-11-11)

**Question.** Section 22's plan, step 2 (also section 14's "stronger test" and
section 21's Next 1): does conditioning the human Gaussian on content that is
blind to style *by construction* help detection? If it does not, re-mined
pairs and a retrained content encoder will not help the detector either.

### The script

`scripts/chroma_condition.py` (written 2026-11-11, not run).
* *Chroma.* Training tracks from the archive `align_covers.py` wrote
  (`chroma.tgz`). Evaluation songs, human and MoM, computed fresh with the
  same function, so the two classes go through identical code. The human songs
  that are also in the archive are compared with it (the "chroma check" line),
  which tells whether training and evaluation chroma match.
* *Descriptors per window* (the beats inside it), standardized on training:
  - `abs`: mean chroma and its second moment (90): which pitch classes sound,
    and which sound together;
  - `rel`: the same rotated to the track's tonic (Krumhansl–Kessler profiles),
    plus the mode (91);
  - `dftm`: 2D Fourier transform magnitude of 16-beat patches, median over the
    window (108). Invariant to transposition and time shift (Bertin-Mahieux &
    Ellis 2012);
  - `all`: the three together.
* *Scores*, from one joint Gaussian of (z, c) with the checkpoint's correlation
  shrinkage. Its z block is exactly the unconditional baseline ("none"),
  refitted on the same windows.
  - `mean`: log p(z | c), z against the mean its content predicts;
  - `joint`: log p(z | c) + log p(c), α = 1;
  - `scale`: section 21's density score with chroma as the content, log τ²
    predicted by ridge regression;
  - `mean+scale`: both;
  - `content`: log p(c) alone, a diagnostic.
* *Diagnostics:* the between-work share of c (against MERT's), the share of
  z's whitened variance c explains, the PMI log p(z | c) − log p(z) per source,
  r² of log τ² from c, and the excuse per generator.
* *Detection* as in `trim_tau.py`. Songs with a window that has no chroma are
  dropped from every row alike.
* *Mode labels.* The key estimate gives every track a major/minor label; the
  header prints the minor share per source. It is a first look at the labels
  section 22's mode probe would need.

### Prediction (before the run)

* *Between-work:* `rel` and `dftm` above `abs` (covers change key), all three
  above MERT's.
* *Explained:* small, under 5 % of z's whitened variance.
* *PMI:* positive for humans, with the generators within 20 % of the human
  value.
* *Scale:* held-out song r² under 0.15, far below section 21's 0.45–0.56;
  excuses near 0.
* *Detection:* no score gains more than +0.02 pooled AUROC with an interval
  above 0 on both the dev generators and the others. `content` alone at or
  below 0.5.
* *Why so little:* the human spread the density struggles with is a common
  scale in every direction (sections 16 and 18). A conditional mean moves the
  centre, not the scale. Chroma relates to few of the 1,024 directions. And
  chroma is a noisy proxy for the work, whose share of log τ² is 36 % at most
  (section 17).

**Reading.** A gain counts only if it shows on the dev generators and the
others alike, and the PMI gap points the same way (synthetic below human). If
nothing gains, the conditional hypothesis is not supported with this content,
and section 22's step 4 is not worth it for the detector.

### Run

On the Mac: commit and push `scripts/chroma_condition.py`. On the box:

```bash
source ~/.bashrc; mkdir -p $DATA $CACHE; cd ~/Tesis && git pull
# caches (NVMe, gone after a stop)
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/train $CACHE/train \
    --exclude layer_stats.pt --only-show-errors
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/eval-val50 $CACHE/eval-val50 --only-show-errors
# manifests and the chroma archive
ls $DATA/manifests/val50/tracks.jsonl || { aws s3 cp $RUN_S3/preprocessing/manifests.tgz /tmp/manifests.tgz \
    && tar xzf /tmp/manifests.tgz -C $DATA; }
aws s3 ls $RUN_S3/preprocessing/chroma.tgz
aws s3 cp $RUN_S3/preprocessing/chroma.tgz /tmp/chroma.tgz && tar xzf /tmp/chroma.tgz -C $DATA
for s in train val test; do echo "$s $(ls $DATA/chroma/$s | wc -l)"; done
# the 300 val50 human tracks of the evaluation cache (as in section 20)
python - > /tmp/val50_eval_tracks.txt <<'PY'
import os, sys
from pathlib import Path
sys.path[:0] = ["scripts", "."]
import evaluate_mom as em
songs = em.deterministic_sample(em.human_songs(Path(os.environ["DATA"]), "val50", 20.0), 300, 0)
print("\n".join(s.location for s in songs))
PY
sed 's#^audio/##' /tmp/val50_eval_tracks.txt \
  | xargs -P 32 -I{} aws s3 cp --only-show-errors "$AUDIO_S3/{}" "$DATA/audio/{}"
python -u scripts/chroma_condition.py --checkpoint $FLOW --train-cache $CACHE/train \
    --eval-cache $CACHE/eval-val50 --data-root $DATA --bucket $BUCKET --workers 6 \
    2>&1 | tee ~/chroma_condition.log
```

* *Time:* reading the archive into descriptors, minutes. Chroma for ~1,500
  evaluation songs (fetch + HPSS + CQT + beats), on the order of an hour with 6
  workers. The fits and bootstraps, tens of minutes. The CPU stages are cached
  in `checkpoints/mert-flow-unfrozen/chroma_condition/`, so a re-run skips
  them.
* *Checks before reading the results:*
  - `train ... have chroma` near 100 % (a warning prints below 90 %);
  - every source keeps nearly all of its 300 songs;
  - the chroma check's median correlation near 1 and "same key" near 1. Below
    0.98 a warning prints: the library version changed since the archive was
    made, and training and evaluation descriptors differ;
  - the `checkpoint` and `none` rows near section 20's 0.814.

### Results (2026-11-12)

`checkpoints/mert-flow-unfrozen/chroma_condition_val50.json` and
`~/chroma_condition.log` on the box; 2,793 s in all. The header lines
(training coverage, songs kept per source, the chroma check) were not pasted
here. The `checkpoint` row (0.815, against section 20's 0.814) and `none`
(0.815) agree.

**Descriptors.** MERT's between-work share is 0.029 (whitened z). The work
oracle for log τ² is 0.476 on these songs.

| descriptor | dims | between-work | explained | r² train | r² window | r² song | r² resid |
|---|---|---|---|---|---|---|---|
| abs | 90 | 0.117 | 0.0195 | 0.089 | 0.091 | 0.118 | 0.127 |
| rel | 91 | 0.172 | 0.0053 | 0.133 | 0.270 | 0.356 | 0.349 |
| dftm | 108 | 0.142 | 0.0060 | 0.244 | 0.390 | 0.450 | 0.442 |
| all | 289 | 0.143 | 0.0244 | 0.273 | 0.422 | 0.484 | 0.465 |

| descriptor | PMI human (nats) | udio | riffusion | diffrhythm | yue |
|---|---|---|---|---|---|
| abs | 18.66 | −0.13 | −2.32 | −3.44 | −4.12 |
| rel | 3.40 | +1.51 | +0.88 | −0.15 | +0.70 |
| dftm | 3.82 | +1.32 | −0.13 | +0.53 | +0.06 |
| all | 20.71 | +1.12 | −1.63 | −3.20 | −3.32 |

Generators as the difference from the human PMI.

| descriptor | excuse udio | riffusion | diffrhythm | yue |
|---|---|---|---|---|
| abs | +0.036 | +0.033 | +0.032 | +0.039 |
| rel | +0.059 | +0.076 | +0.043 | +0.093 |
| dftm | +0.116 | +0.075 | +0.094 | +0.129 |
| all | +0.133 | +0.113 | +0.112 | +0.165 |
| *actual* | *+0.282* | *+0.402* | *+0.483* | *+0.590* |

**Detection** (song min, all generators pooled; `none` 0.815, flagged 0.308):

| descriptor | content | mean | joint | scale | mean+scale |
|---|---|---|---|---|---|
| abs | 0.558 | 0.814 | 0.803 | 0.814 | 0.813 |
| rel | 0.488 | 0.814 | 0.801 | 0.814 | 0.813 |
| dftm | 0.434 | 0.814 | 0.812 | 0.817 | 0.816 |
| all | 0.501 | 0.814 | 0.787 | 0.816 | 0.815 |

* Δ against `none`, all generators: `mean` −0.001 to 0.000; `joint` −0.003
  to −0.028, intervals below 0 except `dftm`; `scale` and `mean+scale`
  −0.002 to +0.002. Best: `dftm scale` and `all scale`, +0.002
  [−0.001, +0.006]; dev +0.003 [−0.001, +0.007], others +0.001 / +0.000.
* `content` alone per generator for `dftm`: udio 0.287, riffusion 0.564,
  diffrhythm 0.282, yue 0.604. For `abs`: 0.439 / 0.569 / 0.547 / 0.680.
* Flagged at 5 % FPR: `dftm scale` 0.364, `all scale` 0.364,
  `dftm mean+scale` 0.367, against 0.308. No interval was computed for it.

**The predictions, scored.**
* *Between-work: `rel` and `dftm` above `abs`, all above MERT's:* held.
  0.12–0.17, four to six times MERT's 0.029.
* *Explained under 5 %:* held (0.5–2.4 %).
* *PMI positive for humans, generators within 20 %:* positive, yes. Within
  20 %: held for `abs` except yue (22 %); wrong for `rel` and `dftm` (up to
  44 %). In absolute terms every gap is under 4.2 nats.
* *Scale: held-out song r² under 0.15, excuses near 0:* **wrong** for `rel`,
  `dftm` and `all` (0.36, 0.45, 0.48, the last at the work oracle). Held for
  `abs`. Excuses: near 0 for `abs` only; 12–47 % of the actual excess for the
  others.
* *No gain above +0.02 with an interval above 0 on both pools:* held. Best
  +0.002 [−0.001, +0.006].
* *`content` at or below 0.5:* held for `rel` and `dftm`, ≈ 0.5 for `all`,
  wrong for `abs` (0.558).

**Reading.**
1. **The conditional density does not help with chroma content.** `mean` is
   flat and `joint` hurts. This is the thesis's own formulation, α = 0 and
   α = 1, with a content variable that is content-like (four to six times as
   work-specific as MERT).
2. **Why `mean` is flat: chroma explains almost none of z.** Linearly, 0.5–2.4
   % of z's whitened variance.
   * With `abs`, three generators are explained 2–4 nats less than humans,
     the direction the hypothesis predicts.
   * But log p(z) spans hundreds of nats: the human 5–95 % range of τ² is
     0.62–1.78 times a mean ‖w‖² of ~940 (section 20). A few nats is noise.
3. **The surprise: chroma predicts human atypicality as well as the work does,
   and forgives the generators much less than section 21's content did.**
   * Song r² 0.45–0.48 for `dftm` and `all`, at the oracle's 0.476.
   * Excuses are 19–47 % of each generator's excess, against 39–99 % in
     section 21.
   * *Probable mechanism: tonal clarity.* `rel` holds the same information as
     `abs`, only rotated to the key, yet predicts three times better (0.356
     against 0.118). So what predicts τ is how well a window sits in its key.
     Noisy, distorted, percussive or experimental recordings, the high-τ
     recordings heard in section 20, have flat, unstable chroma. The
     generators make clean diatonic music (their 2D-FTM is *more* typical
     than the humans': udio and diffrhythm 0.28), so they are not forgiven.
     Not verified.
   * *Consequence:* chroma is not fully style-blind. Noise and distortion
     flatten it, so part of what it predicts is production.
4. **Why the scale scores did not use it: the density form cancels the
   conditioner to first order.** With u = log τ² and ĥ its prediction,
   log N(z; 0, τ̂² Σ) = −(F/2)(e^(u − ĥ) + ĥ) + const
   ≈ −(F/2)(1 + u + ½ (u − ĥ)²) + const.
   * The terms linear in ĥ cancel. The score still ranks by u, and uses the
     prediction only through a small quadratic term.
   * This is also why section 21's density moved −0.005 while its ratio moved
     −0.15.
   * The form that uses the conditioner fully is the ratio, u − ĥ. This
     script did not compute it.
5. **`joint` hurts because synthetic content looks typical.** `content` is
   below 0.5 for `rel`, `dftm` and `all`, as section 10 found with learned
   content. It is also generator-specific: under `dftm`, udio and diffrhythm
   at 0.28, riffusion and yue at 0.56–0.60. As a detector in either direction
   it would be fitted to the generators.
6. **A hint at the low-FPR end.**
   * `dftm scale` and `all scale` flag 36 % of synthetic songs at 5 % FPR,
     against 31 %.
   * This is the mechanism of point 3: forgiving the noisy humans in the tail
     moves the threshold.
   * No interval. The 5 % quantile rests on ~15 human songs.

**For the thesis.** Three content variables have now been tried as the
conditioner: the learned content encoder (section 10), MERT's own work
directions (section 21) and chroma (here). The conditional density helped with
none of them. With chroma the reason is not style leaking into the conditioner
(the excuse is modest), but that content explains too little of the window for
the density, and the density form ignores a predicted scale to first order.

**Next.**
1. *Close the chroma thread (optional, ~15 min on the cached chroma):*
   * add the ratio score u − λĥ, λ ∈ {0.5, 1} chosen on the dev generators;
   * add paired intervals for the TPR at 5, 10 and 20 % FPR.
   * *Rough estimate:* the separation changes by
     (1 − λ e/Δ) / √(1 − 2λ r² + λ² r²), with e/Δ the excused share and r²
     window-level. With `dftm` at λ = 0.5: about +7 % for riffusion,
     diffrhythm and yue, −5 % for udio. Pooled, at most ~+0.01 AUROC.
   * *Also possible:* ĥ for every val50 recording from the archive, joined
     with `tails.csv`, to test the tonal-clarity reading against the
     listening labels.
2. *Otherwise, consolidate:* aggregate, trim depth and operating FPR on val50
   dev, then test50 once.

---

## 24. Consolidating the MERT-only detector (2026-11-12)

**Decision (the author's).** Close the levers and consolidate: fix the song
aggregate, the trim depth and the operating FPR on val50 with the dev
generators, then score the result once on test.

### What is fixed, and how

`scripts/consolidate.py` (written 2026-11-12, not run). Two stages.

**Stage 1, `select`, on val50.**
* *Human songs:* every val50 recording, from the flow's val50 pooled cache
  (~1,670 recordings, 4 windows each, placed as `evaluate_mom.py` places
  them). Sections 16–23 used 300. Five times the human songs make each AUROC,
  and above all each threshold, less noisy: the 5 % quantile then rests on
  ~80 songs, not 15.
* *Synthetic songs:* the 300 per generator of the val50 evaluation cache,
  the same songs as sections 16–23.
* *Candidates:* every combination of the two choices below, 14 in all.
  - detector: the flow; its Gaussian; the Gaussian refitted on the training
    recordings with geometric-mean τ² ≤ t, for t = 1.5, 1.25, 1.1, 1.0, 0.9.
    These use section 20's recording level and units. Section 20 stopped at
    1.25 with the gain still rising, so the sweep goes deeper;
  - aggregate: min or mean over the song's windows.
* *The rule, fixed before the run:*
  1. Keep the candidate with the highest song AUROC on riffusion and
     diffrhythm pooled. Udio and YuE are printed and not used.
  2. On that candidate, pick the human FPR f (1 % grid, f ≤ 0.30) that
     maximises TPR_dev(f) − w·f. With w = 1 this is Youden's J.
     * `--fp-weight` encodes the author's preference for false positives over
       false negatives (section 20).
     * `--operating-fpr` fixes f by hand instead. That is legitimate as long
       as it is done before the test.
  3. The threshold is the val50 human quantile at f. It is kept as a fixed
     log density, and a song below it is flagged as synthetic.
* *Output:* `checkpoints/mert-flow-unfrozen/consolidate/protocol.json`, plus
  `protocol_gaussian.pt` for a refitted Gaussian.
  - It records the checkpoint's sha256, the chosen candidate, the threshold,
    the val50 thresholds at 5, 10 and 20 %, every candidate's numbers, and the
    MoM songs used.
  - `select` refuses to overwrite a protocol that has already been tested.

**Stage 2, `test`, once.** Applies the frozen protocol. It needs no training
cache and makes no choices.

### Why the test needs new songs on both sides

* The val50 and test50 evaluation caches hold the same 300 MoM songs per
  generator. `deterministic_sample` with seed 0 does not depend on the human
  split. So every number since section 10, on either split, was on the same
  1,200 MoM songs.
* test50's 300 human songs were scored in sections 10–15. Section 15 saw on
  them that the mean beats the min (+0.022), and did not adopt it for exactly
  that reason.
* The test therefore uses:
  - *human:* every test50 recording except those 300 (~1,400 recordings, the
    same 50 works). Built with `cache_pooled_mert.py --split test50`.
    `--exclude-seen 300` drops the seen ones.
  - *synthetic:* MoM songs 301–1,300 of each generator's deterministic order,
    from `cache_pooled_mom.py --skip 300 --per-generator 1000`. No evaluation
    has scored these songs. The probes of section 13 trained on songs
    301–2,300, but only under `mp3:64k`, and the probes do not feed into the
    flow. `test` refuses any MoM song the selection used.
* This gives the thesis a clean split of the result:
  - *dev:* generators the protocol was tuned on, scored on new songs;
  - *others:* udio and yue, never tuned on;
  - *all.*
  The "others" row is the unseen-generator number the project is about.

### What `test` reports

* The protocol's song AUROC per generator and pooled (dev, others, all), with
  bootstrap 95 % intervals: human songs resampled by work, synthetic by song.
* At the frozen threshold:
  - the human FPR it actually reaches on test50, with an interval by work;
  - the TPR per generator and pool.
  - The same for the val50 thresholds at 5, 10 and 20 %. This shows whether a
    threshold calibrated on one split's works holds on another's.
* The share flagged at test50's own 5 % quantile, comparable with earlier
  tables.
* Paired changes against fixed comparison rows on the same songs: {flow,
  Gaussian} × {min, mean}. Section 11's protocol (flow | min) is among them.
* It refuses to run a second time. `--again` overrides, and the result is
  labelled a repeat.

### Prediction (before the run)

* *Selection.*
  - A trimmed Gaussian with the mean aggregate wins, at t ≤ 1.25.
  - The mean beats the min for every detector on dev (sections 15 and 18).
  - Flow and untrimmed Gaussian land within 0.01 of each other.
  - The winner beats flow | min on dev by +0.01 to +0.04, with an interval
    above 0.
  - Against the runner-up, the interval spans 0: neighbouring trims are near
    ties.
  - The deepest trims (1.0, 0.9) stop gaining or lose: they drop the rare
    styles of section 20.
* *Operating point.* Youden's J has a flat top (section 20's curve: J ≈ 0.25,
  0.44, 0.50, 0.49 at 5, 10, 20, 30 %). The rule lands between 0.15 and 0.30.
  If it sits at the 0.30 cap, the cap chose it, not the data.
* *Test.*
  - Pooled AUROC between 0.83 and 0.88. On the old samples the same flow
    scored 0.856 on test50 and 0.821 on val50, so the human split matters as
    much as the protocol.
  - Udio is still the hardest generator.
  - The protocol minus flow | min is between +0.01 and +0.04 on all. Its
    interval may include 0 on "others".
  - The human FPR at the frozen threshold is within a factor of 1.5 of
    nominal, because the held-out works differ between splits.

**Reading.**
* The thesis's detection number is the test AUROC on "all" and "others",
  with its interval, plus the TPR and human FPR at the frozen threshold.
* If the test FPR is far from nominal, report that as the finding: a
  threshold calibrated on 50 works does not transfer to another 50. Then give
  the TPR at test50's own quantile next to it.
* Nothing chosen here is changed after the test. A change means a new
  protocol and a new test sample.

### Run

On the Mac: commit and push `scripts/consolidate.py`. On the box, select
first. The protocol is frozen before the test caches exist.

```bash
source ~/.bashrc; mkdir -p $DATA $CACHE; cd ~/Tesis && git pull
# caches (NVMe, gone after a stop)
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/train $CACHE/train \
    --exclude layer_stats.pt --only-show-errors
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/val50 $CACHE/val50 --only-show-errors
aws s3 sync s3://$BUCKET/training-1/mert-flow/cache/eval-val50 $CACHE/eval-val50 --only-show-errors
grep -o '"split": *"[^"]*"' $CACHE/val50/meta.json                 # must say val50
ls $DATA/manifests/test50/tracks.jsonl || { aws s3 cp $RUN_S3/preprocessing/manifests.tgz /tmp/manifests.tgz \
    && tar xzf /tmp/manifests.tgz -C $DATA; }

# 1. select, on val50
python -u scripts/consolidate.py select --checkpoint $FLOW --train-cache $CACHE/train \
    --human-cache $CACHE/val50 --mom-cache $CACHE/eval-val50 --data-root $DATA \
    2>&1 | tee ~/consolidate_select.log
aws s3 sync checkpoints/mert-flow-unfrozen/consolidate \
    s3://$BUCKET/training-1/mert-flow/consolidate --only-show-errors

# 2. the test caches: every test50 recording, and MoM songs 301-1,300 per generator
python - > /tmp/test50_tracks.txt <<'PY'
import os, sys
from pathlib import Path
sys.path[:0] = ["scripts", "."]
from src.data.manifest import read_tracks
print("\n".join(t.audio for t in read_tracks(Path(os.environ["DATA"]), "test50") if t.duration >= 20.0))
PY
wc -l < /tmp/test50_tracks.txt
sed 's#^audio/##' /tmp/test50_tracks.txt \
  | xargs -P 32 -I{} aws s3 cp --only-show-errors "$AUDIO_S3/{}" "$DATA/audio/{}"
python -u scripts/cache_pooled_mert.py --split test50 --out-dir $CACHE/test50 --data-root $DATA \
    2>&1 | tee ~/cache_test50.log
python -u scripts/cache_pooled_mom.py --out-dir $CACHE/mom-fresh --bucket $BUCKET \
    --per-generator 1000 --skip 300 2>&1 | tee ~/cache_mom_fresh.log
aws s3 sync $CACHE/test50 s3://$BUCKET/training-1/mert-flow/cache/test50 --only-show-errors
aws s3 sync $CACHE/mom-fresh s3://$BUCKET/training-1/mert-flow/cache/mom-fresh --only-show-errors

# 3. test, once
python -u scripts/consolidate.py test \
    --protocol checkpoints/mert-flow-unfrozen/consolidate/protocol.json \
    --human-cache $CACHE/test50 --mom-cache $CACHE/mom-fresh --data-root $DATA \
    2>&1 | tee ~/consolidate_test.log
aws s3 sync checkpoints/mert-flow-unfrozen/consolidate \
    s3://$BUCKET/training-1/mert-flow/consolidate --only-show-errors
```

* *Time.*
  - `select`: the training-feature pass (as in `trim_tau.py`), five refits
    and the bootstraps. Minutes to tens of minutes.
  - The two caches are MERT passes over about 7,000 test50 windows and 16,000
    MoM windows (streamed from S3). Each prints windows/s and an ETA.
  - `test`: minutes.
* *Checks in `select`'s header before reading anything else:*
  - the refit drift near section 20's 0.0095 nats;
  - on the evaluation cache's own 300 val50 songs, flow 0.823 and Gaussian
    0.814 (section 18);
  - ~1,670 human songs from 50 works;
  - few songs left out for a missing window.
* *Checks in `test`'s header:*
  - "300 left out as seen" (fewer means the manifest is not the cache's);
  - ~1,000 songs per generator;
  - "none used by the selection".

### Results (2026-11-12)

`checkpoints/mert-flow-unfrozen/consolidate/` and `~/consolidate_test.log`
on the box. Only the test output has been pasted so far. Of `select`, it
shows two numbers: the chosen candidate and its val50 AUROC. The candidate
table, the trims, the operating curve and the checks are in
`~/consolidate_select.log` and still need logging here.

**The frozen protocol.**
* The MERT-only flow (`mert-flow-unfrozen`), song score = mean of its 4
  windows' log densities.
* Operating FPR 0.20, by Youden's J (not at the 0.30 cap). Threshold
  −357.829.
* On val50 (all recordings): dev AUROC 0.851, all 0.854.
* No trimmed Gaussian was chosen. The flow beat them on dev.

**Test checks pass.**
* 1,414 test50 songs from 50 works, after leaving out the 300 seen ones; none
  missing a window.
* 1,000 songs per generator (skip 300, seed 0), none used by the selection.

**AUROC on unseen songs.** Song level, bootstrap 95 % (human by work,
synthetic by song). * = dev generator.

| udio | riffusion* | diffrhythm* | yue | dev | others | all |
|---|---|---|---|---|---|---|
| 0.812 [0.782, 0.842] | 0.877 [0.853, 0.900] | 0.868 [0.844, 0.890] | 0.949 [0.935, 0.961] | 0.873 [0.849, 0.894] | **0.881 [0.860, 0.902]** | **0.877 [0.854, 0.896]** |

**Flagged at the val50 thresholds.** Test FPR with an interval by work, then
TPR.

| val50 threshold | test FPR | udio | riffusion* | diffrhythm* | yue | dev | others | all |
|---|---|---|---|---|---|---|---|---|
| 5 % | 0.018 [0.009, 0.030] | 0.242 | 0.369 | 0.425 | 0.565 | 0.397 | 0.404 | 0.400 |
| 10 % | 0.056 [0.038, 0.078] | 0.404 | 0.579 | 0.589 | 0.769 | 0.584 | 0.587 | 0.585 |
| **20 % (operating)** | **0.155 [0.121, 0.195]** | 0.616 | 0.735 | 0.733 | 0.906 | 0.734 | 0.761 | **0.748** |

TPR intervals at the operating point:
* udio 0.616 [0.584, 0.646]
* riffusion 0.735 [0.708, 0.762]
* diffrhythm 0.733 [0.706, 0.760]
* yue 0.906 [0.886, 0.925]
* all 0.748 [0.734, 0.761]

At test50's own 5 % human quantile, the share flagged is udio 0.382,
riffusion 0.557, diffrhythm 0.577, yue 0.750, all 0.567.

**Against the fixed rows, same songs.** Δ = the protocol minus the row,
paired 95 %.

| row | udio | riffusion* | diffrhythm* | yue | all | Δ dev | Δ others | Δ all | flagged @ own 5 % |
|---|---|---|---|---|---|---|---|---|---|
| **flow \| mean** (protocol) | 0.812 | 0.877 | 0.868 | 0.949 | 0.877 | — | — | — | 0.567 |
| flow \| min (section 11) | 0.761 | 0.867 | 0.846 | 0.937 | 0.853 | +0.016 [+0.010, +0.022] | +0.032 [+0.025, +0.039] | +0.024 [+0.019, +0.031] | 0.520 |
| Gaussian \| mean | 0.791 | 0.866 | 0.864 | 0.938 | 0.865 | +0.007 [+0.002, +0.012] | +0.016 [+0.011, +0.021] | +0.012 [+0.007, +0.017] | 0.551 |
| Gaussian \| min | 0.746 | 0.855 | 0.846 | 0.926 | 0.843 | +0.022 [+0.014, +0.031] | +0.045 [+0.036, +0.055] | +0.034 [+0.026, +0.043] | 0.494 |

**The predictions, scored.** The selection-stage predictions wait for the
select log; only the winner is known.
* *A trimmed Gaussian with the mean wins:* wrong. The flow with the mean won.
* *Mean beats min for every detector:* held on test, for the flow (+0.024 on
  all) and for the Gaussian (+0.022). Not yet checked on val50.
* *Flow and untrimmed Gaussian within 0.01:* borderline on test, at 0.010 with
  the min and 0.012 with the mean. With the mean the flow's lead has an
  interval above 0.
* *Winner over flow | min by +0.01 to +0.04 with an interval above 0:* held on
  test (dev +0.016, all +0.024).
* *Operating FPR between 0.15 and 0.30:* held (0.20, not at the cap).
* *Pooled test AUROC between 0.83 and 0.88:* held (0.877).
* *Udio still the hardest:* held (0.812).
* *The interval on "others" may include 0:* wrong. The gain is larger on the
  never-tuned generators: +0.032 [+0.025, +0.039].
* *Test FPR within a factor of 1.5 of nominal:* held at the operating point
  (0.155 against 0.20). Wrong lower down: 0.056 against 0.10, and 0.018
  against 0.05, a factor of 2.8.

**Reading.**
1. **The thesis's detection result.**
   * The detector is trained on human music only, and scored on songs that no
     choice ever looked at.
   * AUROC 0.877 [0.854, 0.896] over the four MoM generators. 0.881 [0.860,
     0.902] on the two it was never tuned on (udio, yue).
   * At the threshold frozen on val50, it flags 74.8 % [73.4, 76.1] of
     synthetic songs at a human FPR of 15.5 % [12.1, 19.5].
   * Per generator: udio 61.6 %, yue 90.6 %.
2. **Tuning on two generators bought them nothing over the others.**
   * Dev 0.873, others 0.881.
   * The dev and the never-tuned generators sit at the same level. "Others"
     averages the hardest generator (udio) and the easiest (yue).
   * So there is no sign that the protocol fitted riffusion and diffrhythm.
3. **Of the three choices, only the aggregate carried.**
   * The mean over windows beats the min by +0.024 [+0.019, +0.031] for the
     flow and +0.022 for the Gaussian.
   * Most of it is on udio: +0.051 for the flow, against +0.010 to +0.022 for
     the others. Section 15 saw the same +0.050 on udio.
   * Section 17's reading 4 is the mechanism. A quarter of the human variance
     of τ is window to window. The min keeps it; the mean averages it out.
   * Section 18 found the min flagged more at 5 %. That does not hold here:
     0.567 against 0.520 at test50's own 5 %. Section 18's 5 % quantile
     rested on 15 human songs.
   * The trim did not survive the selection. The operating point adds no
     AUROC by construction.
4. **The flow beats its Gaussian, and for the first time the difference is
   resolved.**
   * With the mean, +0.012 [+0.007, +0.017]: udio +0.021, riffusion +0.011,
     diffrhythm +0.004, yue +0.011.
   * Section 11's 0.007 was inside the noise. Here 1,414 human and 4,000
     synthetic songs resolve it.
   * Section 20's best trim (+0.011 on the Gaussian) at most brought the
     Gaussian level with the flow. That is consistent with the flow winning
     the selection.
   * So the flow captures a little beyond second-order statistics, but only a
     little: 0.012 of the 0.377 above chance.
5. **The val50 thresholds over-protect on test50.**
   * Nominal 5 / 10 / 20 % become 1.8 / 5.6 / 15.5 %.
   * test50's human songs are more typical than val50's under the flow. The
     same thing shows in the AUROC, which rises from 0.851 / 0.854 on val50 to
     0.873 / 0.877 here. And it is the old gap between test50 and val50:
     0.856 in section 11 against 0.821 in section 12.
   * The error is on the safe side, fewer false alarms. But the FPR a
     threshold reaches depends on the human music it meets, and here that
     music is 50 works.
   * For the thesis: report the realised FPR next to the nominal one, and say
     that the threshold transfers best in the bulk (×0.78 at 20 %) and worst
     in the tail (×0.36 at 5 %).
6. **The fresh sample agrees with the old one.**
   * Flow | min scores 0.853 on the new songs, against 0.856 on section 11's
     300.
   * Its share flagged at its own 5 % is 0.520, against 51 %.
   * So the old 300-song samples were representative, and nothing has
     drifted.

**What this does not establish.**
* One flow checkpoint and one training run.
* The human side varies by work, and test50 has 50 works. The intervals,
  resampled by work, are what that allows.
* "Unseen generators" rests on two of them, udio and yue, from one benchmark.
* This detector is an unconditional density on pooled MERT. It does not use
  P(style | content). The conditional route was tried in three forms and none
  helped (sections 10, 21, 23). That is a result about the core hypothesis
  with these features, not support for it.

**Next.**
1. Log `~/consolidate_select.log`: the candidate table, the trims at 1.1, 1.0
   and 0.9, the operating curve, and the checks (refit drift; 0.823 / 0.814
   on the 300-song sample).
2. Nothing in the protocol changes after this test. Any further look at the
   test songs, such as listening to udio's misses, is error analysis, not
   selection.

---

## 25. Measuring disentanglement on its own terms (2026-11-13)

A discussion, no run. The datasets were checked and the label-only baselines
computed on the Mac.

### The question (the author's)

* Separating content from style is a contribution of the thesis in its own
  right. Whether it helps detection is a separate question. Section 24's
  detector does not use it.
* So the encoders need their own evaluation, beyond the losses and the work
  mAP. The author proposes three pieces:
  1. *A task content should solve and style should not:* mode (Ionian to
     Locrian), or major/minor if no mode labels exist. A linear head on each
     code.
  2. *A task style should solve and content should not:* performer
     identification. A few performers with many songs each. Train one linear
     head on content and one on style, with some songs of every performer
     held out, and test on those.
  3. *A guard against a false reading.* Style and content are dependent random
     variables. Even perfectly disentangled codes could let a style head
     predict mode well, because style carries information about content. The
     tasks therefore need pairing with a measure of that dependence, or with a
     metric that measures disentanglement itself. The work mAP was suggested as
     a candidate.
* Section 22 already chose mode as the content probe and proposed the
  performer 2×2. This section adds the datasets and an answer to point 3.

### Point 3 first: what disentanglement does and does not promise

Point 3 decides how points 1 and 2 must be set up, so it comes first.

* *Notation.* C and S are a window's true content and style; z_c and z_s are
  the codes. Mode M is a function of C. Performer P depends mostly on S and
  partly on C (songwriting).
* *Perfect disentanglement:* z_c = f(C) and z_s = g(S).
* *What it does not promise.* By data processing, I(z_s; M) ≤ I(S; M), and
  that bound is not zero. A perfect style code predicts mode as well as style
  itself does. The author's objection holds: a raw style-on-mode accuracy has
  no zero to be judged against. Likewise I(z_c; P) ≤ I(C; P), and performers
  have songwriting habits.
* *What it does promise:* two conditional statements.
  * I(z_c; S | C) = 0. Given the content, the content code says nothing more
    about style.
  * I(z_s; C | S) = 0. Given the style, the style code says nothing more about
    content.
  * Dependence between C and S does not create conditional information; only
    leakage does. This is the measure point 3 asks for. The question is not
    "does style predict mode" but "does style predict mode beyond what the
    style itself implies".
* This is the *factors-invariance* of Almudévar and Ortega, "Rethinking
  Disentanglement under Dependent Factors of Variation" (arXiv 2408.07016):
  I(Z_j; Y_~i | Y_i) = 0 for the code Z_j of factor Y_i. They argue that the
  standard metrics (MIG, SAP, DCI, the FactorVAE score) read dependent factors
  as entanglement. Their minimality score is the one that tracks
  interventional robustness (Suter et al., ICML 2019) when the factors are
  dependent.
* *The dependence between the two codes is not a disentanglement measure.*
  Perfect codes inherit I(C; S), so HSIC or cross-correlation between z_c and
  z_s should not be zero. It is still worth reporting next to the factors'
  own dependence.
  * *A consequence for training.* The decorrelation loss (`"xcorr"`, weight
    0.1, `src/config.py:58`) drives the codes' cross-correlation to zero.
    When the factors are dependent that target is wrong: it can only be met
    by dropping or distorting the shared information. Roth et al. (ICLR 2023,
    Hausdorff factorized support) make this argument and ask instead that the
    *support* of the codes factorize. Nothing to change now. When the
    encoders are retrained, weight 0 is worth an arm.

**Three ways to measure the conditional quantities**, by what each needs.

1. *Condition on the observed factor.* When the factor is labelled, compare
   two probes on held-out data: one sees the factor, the other sees the factor
   and the code. The drop in log-loss estimates I(z; Y | factor) as usable
   information (V-information, Xu et al., ICLR 2020).
   * Content is observable: HookTheory (below) annotates melody, chords, key
     and mode for every segment. "Does z_c predict the performer beyond the
     annotated content" is measurable.
   * Style is not observable. Performer identity is a proxy. What it leaves is
     song-level dependence within a performer (the slow ballad in minor), so
     for style this gives an upper bound on leakage, not an estimate.
2. *Intervene: hold one factor, change the other* (Suter et al.'s
   interventional robustness).
   * *Style changes, content held.* Covers, approximately (section 22's pairs).
     Also audio transforms the encoder never trained on: time stretch, and
     reverbs, EQs and codecs outside `augment.py`'s ranges. z_c should not
     move; z_s should.
   * *Content changes, style held.* Sections of one recording share
     performer, session, mix and instruments, and differ in melody and chords.
     HookTheory has **1,033 songs whose annotated segments differ in mode, 527
     of them major against minor**. Centre each code on its recording's mean,
     then probe mode on the residuals, split by artist. Under disentanglement
     z_s's residuals do not predict mode and z_c's do.
   * *Caveat:* arrangement often builds into the chorus. If choruses are more
     often major, style residuals predict mode with no leakage. The
     timbre-reference row below measures that level.
3. *Design the dependence out of the evaluation set.* Sample so the factors
   are independent within the sample, by crossing: every performer plays every
   work. Then I(work; P) = 0 in the sample, and the raw cross-probes become
   readable again.
   * SHS100K contains such a grid (below).
   * The exact version is synthetic. Render HookTheory's symbolic segments in
     K style presets (instruments, tempo, production) and in their parallel
     mode (melody and chords remapped by scale degree). That gives exact
     interventions on both factors and exact independence. The costs are a
     renderer and a domain shift away from real recordings. A later step.

**Label-only dependence baselines.** How dependent the factors are for these
tasks, measured with no model.

* *Mode from the artist's identity.* On HookTheory songs in a single major or
  minor key, predict each song's mode by the majority mode of the same
  artist's other songs (leave one song out).

  | artists | songs | mode from artist | majority class |
  |---|---|---|---|
  | ≥ 5 songs (399) | 4,515 | 0.727 | 0.585 |
  | ≥ 10 songs (149) | 2,902 | 0.720 | 0.585 |
  | ≥ 20 songs (38) | 1,488 | 0.728 | 0.583 |

  * Knowing only *who* performs predicts major/minor about 14 points above
    the majority class. This is the dependence the author anticipated, now
    measured.
  * Dropping the game, film and classical composers (Nintendo, ZUN, Koji
    Kondo, Bach and others) moves the accuracy by at most 0.015. The majority
    class moves more, to 0.60–0.66.
  * The plug-in I(M; A) is 0.25–0.33 bits of 0.98, but it is biased upward at
    a few songs per artist. The leave-one-out accuracy is the honest number.
* *Consequence:* the mode probe must be **artist-disjoint**. Artist identity
  is then unusable, and what remains of the dependence is the part that
  generalises across artists (genre).
* *Performer from the annotated content* is the mirror baseline: a probe on
  chord and melody statistics. Not computed yet; it needs the probe script.
* Both are lower bounds on the true dependence: performer identity is less
  than style, and the annotations are less than content. The conditional
  measures carry the weight. These baselines say how far above chance a
  "wrong" probe may legitimately sit.

### Point 1: the content task, mode on HookTheory

* **Source.** The HookTheory annotations released with Sheet Sage (Donahue,
  Thickstun and Liang, ISMIR 2022): `Hooktheory.json.gz`, 20 MB, CC BY-NC-SA
  3.0, sha256 `917b7cd5…` checked. Each record is a segment of a YouTube
  recording, with a refined beat alignment, key, mode, melody and chords. No
  audio is distributed.
* **Measured (2026-11-13).**
  * 26,175 segments, 22,248 marked `AUDIO_AVAILABLE`. These come from 12,822
    YouTube videos, 12,929 songs and 5,409 artists.
  * Segment length: median **20.1 s**, 10th percentile 11.1 s, 90th 36.0 s.
    That is S.
  * The official 8:1:1 split is **artist-disjoint**: none of the 6,079 artists
    appears in two splits.
  * 25,626 segments are in one key; the other 549 are tagged `KEY_CHANGES`.
  * Modes, among audio-available segments in one mode:

    | ionian | aeolian | dorian | mixolydian | lydian | phrygian | locrian | harmonic minor | phrygian dominant |
    |---|---|---|---|---|---|---|---|---|
    | 11,141 | 8,707 | 837 | 831 | 226 | 218 | 58 | 32 | 26 |

* **Why it fits.**
  * It labels modes beyond major/minor, as the author wanted.
  * Mode is relative to the tonic and survives transposition. The content
    encoder is trained key-invariant, so it should keep mode and drop the
    tonic.
  * The audio is YouTube, like SHS100K's, so the codec and loudness confound
    is shared rather than new.
  * The symbolic annotations enable the conditional measure for content (way
    1) and the within-recording contrasts (way 2).
  * It covers a wide range: pop, rock, game and film music.
* **Label set.** The seven-way task as stated is too thin at the tail: 58
  locrian segments cannot be split by artist. Proposed:
  * primary: **ionian vs aeolian** (19,848 segments);
  * secondary: a **four-way** task, ionian, aeolian, dorian, mixolydian;
  * lydian, phrygian and locrian appear only in the confusion matrix.
  * The ceiling is below 100 %. The labels come from a crowd, dorian and
    aeolian differ by one scale degree, and much music is modally ambiguous
    (blues, modal rock).
* **Windows.** One 20 s window centred on each segment. Keep it only if most
  of the window lies inside the segment or the song is in one mode
  throughout. Otherwise the window spills into a section in another mode.
* **Cost.** At the measured ~765 tracks/hour, all 12.8k videos take ~17 h. A
  subset takes ~7 h: every non-major/minor segment, the mode-contrast songs,
  and a balanced major/minor sample, ~5k videos in all. September's YouTube
  soft block is the risk.
* **Alternatives.**
  * *FMAK* (Wong and Hernandez, ISMIR 2023 late-breaking demo; Zenodo
    10719860). 5,489 FMA songs over 17 genres, labelled by one expert with a
    cross-annotated sample. **Major/minor only.** CC audio on Zenodo, 39.3 GB,
    not from YouTube. It is the right **replication**: the same task in
    another domain.
  * *GiantSteps Key.* EDM only, and mostly minor. Style predicts mode through
    genre, which makes it the worst set for this question.
  * *Propagating HookTheory labels to SHS100K covers.* Title and performer
    match 158 train works (15,717 recordings), but only 4 val50 works and 2
    test50 works. The held-out works cannot be labelled this way.

### Point 2: the style task, performer

* The design as stated has the mirror image of point 3's problem.
  Performers have songwriting habits: chord vocabulary, melodic idiom,
  preferred modes. A content code that knows only content can still identify
  songwriters. Two sets handle this in different ways.
* **(a) SHS100K's cover factories: a crossed grid.** The most prolific
  performers in SHS100K are cover projects that each play the same pool of
  hits in one fixed style. Twelve of them:

  | performer | style (from the name; verify by listening) | works listed / downloaded |
  |---|---|---|
  | Twinkle Twinkle Little Rock Star | lullaby | 214 / 117 |
  | Vitamin String Quartet | string quartet | 86 / 47 |
  | Midnite String Quartet | string quartet | 80 / 35 |
  | 8 Bit Arcade | chiptune | 78 / 43 |
  | Roma Symphony Orchestra | orchestra | 78 / 39 |
  | Yoga Pop Ups | ? | 66 / 32 |
  | 3 na Bossa | bossa nova | 64 / 44 |
  | Fausto Papetti | saxophone | 61 / 36 |
  | 8-Bit Misfits | chiptune | 56 / 28 |
  | Acoustic Heartstrings | acoustic | 55 / 33 |
  | Lullaby Baby Trio | lullaby | 46 / 21 |
  | Music Box Mania | music box | 43 / 24 |

  * 128 works are covered by ≥ 3 of the twelve (118 train, 8 test, 2
    validate), with 632 factory recordings. 329 are downloaded. Of the other
    303, 158 have already failed once, so a retry adds roughly 110.
  * Every performer plays the same works, so the work carries almost no
    information about the performer. Split the probe by **work**: the
    author's held-out songs become held-out works. Neither probe can then map
    a known work to its performer. Under disentanglement, z_s scores high and
    z_c scores at chance.
  * *Caveats.*
    * The styles are extreme, so the task is easy for style. It is a coarse
      test, not a sensitive one.
    * The factories change content a little. Chiptune simplifies the
      voicings, and lullabies drop the vocal and so the lyrics.
    * Most grid works are SHS100K training works. The encoder has heard them,
      though never with performer labels.
  * *A small crossed mode test comes with the grid.* 63 of the 128 works match
    HookTheory, and 43 are in a single major or minor key (27 major, 16
    minor). There, mode is independent of the performer by design. It is
    thin, since works are the unit, but it is the cleanest real-audio mode
    test available.
* **(b) HookTheory artists: the author's design as stated.** 56 artists have
  ≥ 20 songs (2,285 songs). Without composers and franchises (Nintendo, ZUN,
  Sega, Koji Kondo, Bach, Disney and others) about 40 performing artists
  remain; the list needs a hand check. Split by song within each artist, and
  keep the segments of a song together.
  * The content is annotated here, so way 1 applies: compare performer from
    the annotations against performer from the annotations plus z_c. The gain
    is the style that leaked into content, with the songwriting dependence
    conditioned away.
  * The songs of one album share production, and a song-disjoint split lets
    the style probe use it. That is legitimate, since production is style,
    but it makes (b) easier than (a).

### On the work mAP (the author's question)

* It is one cell: how the content code responds to a style intervention
  (covers). It measures z_c's invariance and discrimination and says nothing
  about z_s.
* It is necessary, not sufficient. Pooled MERT also retrieves covers well
  above chance, and section 21 found that its work directions are style:
  covers of a work share genre and production. An entangled code passes it.
* It becomes part of a disentanglement measure only inside section 22's 2×2
  retrieval (same work, different performer, against same performer,
  different work, for both codes). The factory grid supplies a population
  where the off-diagonal cell is not confounded.

### The suite

Rows (representations):

| row | role |
|---|---|
| z_c and z_s of the checkpoint under test (`mqa-w100` first) | measured |
| pooled MERT, content mix and style mix | entangled reference: should score high everywhere |
| beat-synchronous chroma statistics | content by construction |
| MFCC and spectral statistics | style-leaning reference (not pure: MFCCs keep some pitch) |
| a randomly initialised encoder | chance |
| labels only (artist identity, annotated content) | the factors' own dependence |

Columns (measures):

| # | measure | data | disentangled reading |
|---|---|---|---|
| 1 | mode, artist-disjoint (2-way and 4-way) | HookTheory | z_c high; z_s no higher than the timbre reference |
| 2 | performer, work-disjoint | factory grid | z_s high; z_c ≈ chance |
| 3 | performer, song-disjoint: raw, and the gain over the annotated content | HookTheory artists | z_c's gain ≈ 0 |
| 4 | mode: the gain over performer identity | HookTheory | z_s's gain small (an upper bound on leakage) |
| 5 | mode on within-recording residuals | HookTheory mode-contrast songs | z_s ≈ chance; z_c above it |
| 6 | displacement under held-out style transforms, relative to the distance between unrelated windows | any | z_c moves little; z_s moves |
| 7 | the 2×2 retrieval | val50/test50 and the factory grid | diagonal high, off-diagonal low |
| 8 | mode, crossed | factory grid ∩ HookTheory | z_s ≈ chance |

*Probe hygiene,* kept from section 22:
* Flatten the 8 tokens to 2,048 dimensions. Token order is fixed by the
  learned queries, so flattening is valid.
* Use logistic regression with L2 chosen on a validation split, plus a
  one-hidden-layer MLP. "Style is blind to mode" has to hold for the MLP
  too.
* Run a shuffled-label control task for each probe (Hewitt and Liang, EMNLP
  2019).
* Bootstrap by artist or by work.

*Reading.* "Disentangled" requires all three of the following:
* z_c is sufficient: high on column 1.
* z_s is sufficient: high on column 2.
* Both conditional leakages are near zero (columns 3, 4, 5 and 8).

Sufficiency is part of the verdict because an empty style branch passes
every leakage test. Pooled MERT must fail the leakage tests, which shows the
tests can detect entanglement.

### Prediction for `mqa-w100`, before any run

From section 22's listening and section 21:
* z_c and z_s both sit close to pooled MERT on most columns: weak
  disentanglement.
* z_c identifies the factory performers far above chance, by at least half of
  z_s's margin over chance.
* On mode, artist-disjoint, z_s comes within 0.05 of z_c, and its
  within-recording residuals predict mode above chance.

### Plan, by cost

1. *Labels only, on the Mac, in minutes.* The performer-from-annotations
   baseline, and a hand-checked list of HookTheory's performing artists. The
   mode-from-artist table above is done.
2. *Downloads.* Retry the factory grid (~150 attempts, minutes). Fetch a
   HookTheory subset (~5k videos, ~7 h), segments only.
3. *One embedding cache on the box.* For a list of (audio, start) windows,
   store z_c, z_s, the pooled mixes, and the chroma and MFCC statistics.
   Every column reads from it.
4. *One probe script* that computes columns 1–8 with intervals.
5. *Later, if 4 is ambiguous:* the rendered factorial set from HookTheory's
   symbolic segments, and FMAK as the cross-domain replication.

### Follow-up (2026-11-15): the author's reply

**Three points (the author's).**
1. *The conditional probe for mode is degenerate.* Mode is easy to predict
   from annotated chords and melody. A probe given the annotations would score
   about 1, so adding the content code would add nothing; the probe would
   learn to ignore it.
2. The cover-factory test should work well.
3. *The decorrelation term may hurt.* Content and style are correlated, so
   penalising their correlation makes no sense. The term was introduced to
   stop the two encoders from learning identical, non-disentangled
   representations. Do the other losses prevent that? If not, which term
   should be changed or added?

**On 1.**
* Right, and it holds by definition, not just in practice. When the
  conditioning variable determines the target, the gain is zero for *every*
  code, leaky or not. Mode is a function of content, so I(z; M | C) = 0 for
  any z, and that measure cannot detect anything.
* The suite does not use it. Way 1 conditions on the annotations only when
  the target is the performer (column 3). For mode, the suite conditions on
  performer identity (column 4) or on the recording (column 5), or designs
  the dependence out (column 8).
* The point does carry over to column 3, as a condition to check: the
  baseline must leave room. If the annotations alone identified the performer
  almost perfectly, column 3 would be degenerate in the same way, because a
  leaky code would be ignored too. Ignoring a code that adds nothing is the
  correct outcome; the problem arises only when the baseline sits at the
  ceiling. This is why the performer-from-annotations baseline is step 1 of
  the plan. Expected far from ceiling: a 20 s segment's chords and melody,
  among ~40 artists.

**On 2.** Adopted. One consequence: if the training changes below use
performer-level positives, the twelve factories must stay out of encoder
training. Otherwise the test measures memorised performers.

**On 3: what the other losses prevent.** There are two failures to
separate:
* (i) z_s = z_c, the two codes the same;
* (ii) z_s ⊇ content, where the style code carries everything and the content
  code carries the content.

| term | prevents (i) | prevents (ii) |
|---|---|---|
| content contrastive | partly. z_c drops the style that varies between covers; if z_s = z_c, z_s loses that style too and reconstruction pays | no. It acts on z_c only |
| plain reconstruction | partly, through the line above. Weak: 1.85 late in `lc-w25`, against ~2.0 for the dataset mean | no. It does not care which code holds what |
| cover swap, decode(s_b, c_a) → B | no | no. A z_s holding all of B satisfies it while ignoring c_a |
| cycle | weakly | weakly. The steganography failure `CLAUDE.md` names; at 0.015 late in `lc-w25` it is satisfied |
| decorrelation | yes (below) | partly, and it also penalises legitimate dependence |

So failure (ii) is open. Nothing but the decorrelation term pushes content
out of z_s.

**What the decorrelation term measures.**
* `cross_correlation_loss` standardises each of the 2,048 dimensions over the
  batch and averages the squared cross-correlations. Since ‖UᵀV‖²_F =
  tr(UUᵀ·VVᵀ), it is a linear-kernel HSIC between the two codes' B×B
  similarity matrices.
* At B = 12 windows (4 A, 4 B, 4 plain tracks) and 2,048 dimensions, it asks
  whether the two codes rank these 12 windows alike, not whether they share
  features.
* Two independent codes score (B−1)/B² ≈ 0.076 at B = 12 (with this
  implementation's 1/B normalisation). `lc-w25` went from 0.087 (steps 1–7k)
  to 0.069 (steps 44–51k), from a little above that floor to a little below.
* In a batch of four cover pairs, the dominant structure z_c learns is the
  pairing: A_i close to B_i. So in practice the term mostly tells z_s that
  covers should not look alike, a weak and implicit version of the cover
  negative proposed below. This is probable, not measured.
* It also penalises every other structure the codes share, including the
  legitimate kind: two minor-key metal windows in one batch, close in both
  codes.

**A tension in the definitions.**
* `CLAUDE.md` describes the style branch as learning "the complementary
  information required for accurate reconstruction". That is a *residual*
  definition: style is what remains given the content. A residual is
  independent of content by construction, and under that definition
  decorrelation would be the right target.
* The author's position, and the evaluation of section 25, use the
  *factor* definition: z_s = g(S), with S dependent on C.
* The core hypothesis needs the factor definition. If style were the
  residual, p(style | content) would equal p(style), and comparing
  P_human(style | content) against P_AI(style | content) would reduce to
  comparing marginals. So the decorrelation term was in tension with the
  hypothesis from the start. The thesis should state the factor definition
  explicitly.

**Proposal: pair-level constraints instead of a population-level penalty.**
* A penalty on population statistics cannot tell dependence from leakage.
  That covers correlation, HSIC, and an adversary predicting content from
  z_s.
* A constraint on matched pairs can, because one factor is held fixed within
  the pair.
* So each branch gets positives that differ in the other factor and hard
  negatives that share it.

*The 2×2 block.* Take one aligned cover pair (A, B) and two anchor points t1
and t2 on its path, in different sections. That gives four windows:

| | t1 | t2 |
|---|---|---|
| recording A (performer P) | A1 | A2 |
| recording B (performer P′) | B1 | B2 |

* *Content:* positives down the columns (A1 ↔ B1), hard negatives along the
  rows (A2: same recording, different section).
* *Style:* positives along the rows (A1 ↔ A2), hard negatives down the
  columns (B1: the cover).
* Within the block, style cannot help the content task, because A2 shares
  A1's style and B1 does not. Content cannot help the style task, because B1
  shares A1's content and A2 does not, and B2 shares A2's. This is section
  25's way 3, the crossed design, built into every batch.
* *Data.* `window_pairs.jsonl` already holds up to four aligned windows per
  pair (`--windows-per-pair 4`); a block uses two of them.

Terms:
1. **Style contrastive** (new). InfoNCE on pooled style tokens: anchor
   s(A1), positive s(A2), negatives s(B1), s(B2) and the rest of the batch,
   with a style queue like the content one. It penalises content in z_s
   directly, because any content feature pulls A1 towards B1.
2. **Content hard negatives** (changed). Add A2 and B2 to A1's content
   negatives.
   * Today `mil_nce` masks every window of the anchor's own work via
     `song_ids`, and A2 belongs to that work.
   * Unmask A2 and B2 only when t1 and t2 differ in harmony, measured with the
     beat-synchronous chroma already computed. A repeated chorus is the same
     content.
3. **Style-swap reconstruction** (new; the mirror of 2b). decode(s_A2, c_A1)
   → A1.
   * The target exists because A2 has A1's style. A decoder that read
     content from s would rebuild A2's content and fail.
   * Together with the cover swap, the decoder learns to read content from c
     and style from s.
   * Low weight, because style varies within a recording: the arrangement
     builds, a verse is quieter.
4. **Decorrelation:** weight 0 in the main arm, 0.1 in a control arm.

*What the block defines as style:* what persists across a recording.
Instrumentation that changes between verse and chorus, and the dynamic arc
of a song, are pushed out of z_s. Most of `CLAUDE.md`'s list (timbre,
production, articulation, expressive timing) is recording-level; dynamics
is not. A choice to state.

**Risks.**
* *A recording fingerprint.*
  * Codec, loudness and noise floor identify a recording perfectly, so term 1
    can be solved by production cues alone. These are style by definition,
    but they would crowd out the musical part.
  * Remedy: performer-level positives. Pair A1 with a recording of another
    work by the same performer, which is a different upload with a different
    codec. 9,267 performers have ≥ 2 downloaded train works, covering 39,623
    recordings.
  * Each block then needs a third recording and another MERT pass, so this
    is a second step.
* *False style negatives.* A cover by the same performer (a live version, a
  re-upload) or by a soundalike (The Hit Co.) does not differ in style. Mask
  covers whose performer matches.
* *Memory.* A block is four windows, so the 12-window cap allows three
  blocks per step, against four pairs and four tracks today. With the
  phase-2 cache there is no MERT in the step, and the cap is much higher.
* *Partial reach.* Term 1 removes only the content that A1 and B1 share.
  Where a cover changes the content (a medley, a new bridge), that part is
  not touched.

**Alternatives considered and rejected.**
* *An adversary predicting the work or the chroma from z_s* (gradient
  reversal). It is a population-level penalty again, only nonlinear, so it
  penalises legitimate dependence just like decorrelation does. Adversarial
  training is also unstable.
* *A bottleneck on z_s* (a KL rate, or fewer tokens). It discourages
  redundancy with z_c, but it implements the residual definition: the rate
  charges for style that content predicts, and so pushes that style out of
  z_s. That is independence by another route.

**How to test it.**
* *First, and cheapest: does failure (ii) actually occur?* Score `mqa-w100`'s
  pooled **style** tokens on val50 cover retrieval: the same windows and
  metric as the content work mAP, with section 25's 2×2 off-diagonal cell. If
  z_s retrieves covers about as well as z_c, failure (ii) is confirmed. This
  needs no new data.
* *Then, arms on the same budget:*
  * (a) the current losses;
  * (b) decorrelation at 0;
  * (c) block terms 1–3, decorrelation at 0;
  * (d) (c) plus decorrelation at 0.1.

  Each arm is gated on the section 25 suite.
* *Predictions:*
  * (b) ≈ (a) on every column, since the term sits near its floor all run.
  * (c) lowers z_s's cover retrieval and leakage columns (4, 5, 8) without
    lowering z_s's factory-performer accuracy (column 2), and keeps z_c's
    work mAP within noise of (a).

---

## 26. Style positives from the same artist, and disentanglement without independence (2026-11-20)

A discussion, no run. Two scripts written, not run:
`scripts/mine_artist_pairs.py` and `scripts/listen_artist_pairs.py`.

### The proposal (the author's)

* Section 22's listening found that many cover pairs do not share content, or
  share it only over part of the window. The content loss trained on weak
  positives.
* Before giving up on disentanglement: put a contrastive loss on **style**,
  with **songs by the same artist** as positives instead of covers. An
  artist's songs can differ in style, so the signal is imperfect, but it may be
  cleaner than the content one.
* To make the positives more reliable: two songs count only if they are on
  the **same album** or were **released less than a year apart**.
* A listening script must confirm that such pairs share style. If they do
  not, they are useless as positives.
* The objective must encourage real disentanglement **without rewarding
  independence**. Style and content are correlated. Which mechanism, from the
  style-disentanglement literature?

### Assessment

* *Why it may be cleaner.* A cover pair has to match in content at the
  aligned 20 s, which is local and fragile (section 22's six mechanisms). A
  style pair needs only a property that both *recordings* share, so any window
  of either song carries it. Most of `CLAUDE.md`'s style list (instrumentation,
  timbre, articulation, production) is recording- or session-level (section
  25 follow-up). There is no alignment, no anchor and no tempo ratio.
* *Section 25 proposed performer-level positives as a second step,* to avoid
  the recording fingerprint of within-recording positives. The author's era
  rule answers their weak point: an artist's style drifts over a career.
* *Scale, measured today* (downloaded train recordings, SHS credits folded
  only for case and whitespace):

  | works per performer | performers | recordings |
  |---|---|---|
  | ≥ 2 | 9,280 | 31,376 |
  | ≥ 5 | 1,428 | 12,021 |
  | ≥ 10 | 319 | 5,083 |
  | ≥ 20 | 62 | 1,794 |

  How many survive the era rule depends on MusicBrainz coverage, unknown until
  the mining runs.
* *What a style loss alone does not do.* It pushes content out of z_s. It does
  not push style out of z_c. If the content loss is dropped, nothing does, and
  z_c can carry the whole window: section 25's failure (ii), mirrored. That is
  fatal for the detector, because a z_c that contains style makes
  p(style | content) trivially peaked.
  * So z_c still needs a pair type that shares content and changes style.
    Covers are that type. **Keep the content loss, on fewer, stricter pairs**
    (section 22 follow-up: a higher `--min-score` calibrated on the labels,
    and the path-coverage filter).
  * Its job shrinks: removing style from z_c needs *some* good covers, not
    all of them.
  * If the strict set is too small, style-only augmentation (`augment.py`) is
    a partial substitute. It removes production from z_c, not
    instrumentation or voice.

### Risks specific to same-artist positives

1. **The album effect.** In artist identification, a classifier trained and
   tested on songs from the same album learns the album's production (EQ,
   compression, mastering) rather than the artist. Whitman et al. named it;
   Kim, Williamson and Pilli (ISMIR 2006) quantified it; Flexer and Schnitzer
   (2010) found it larger than the artist effect over ~250k songs.
   * Same-album positives invite the same shortcut. Production is style by
     `CLAUDE.md`'s definition, so the code is not wrong, but production can
     crowd out the musical part.
   * On YouTube it is worse. Two songs of one album uploaded by one channel
     share a ripping and encoding chain, which is a fingerprint, not style.
   * Speaker recognition documents the same problem. Huh et al. (2020) found
     that same-utterance positives teach the channel and added augmentation
     adversarial training. SSPS (2025) instead takes positives from different
     recording conditions of the same speaker.
   * *Measure first:* the listening labels split by relation (`same_album`
     vs. `within_year`).
   * *Remedies if needed:* prefer different-album pairs. Or randomise only
     the channel (bandwidth limit and gain, from `augment.py`) independently
     on each side of a style positive. EQ, reverb and saturation stay out,
     because they are production style that z_s should keep.
2. **Variation within an artist.** A ballad and an uptempo song on one album,
   a guest, a different band. This is the label noise the listening measures.
3. **Credits.** SHS credits are used as written. "Nat King Cole and His Trio"
   and "Nat King Cole with Orchestra conducted by Gordon Jenkins" are two
   performers, since a trio and an orchestra are two styles. Pairs whose
   MusicBrainz artist ids do not overlap are dropped as namesakes.
4. **The dates belong to MusicBrainz's recording, not the upload.** A live
   take or a re-recording uploaded under the studio title gets the studio
   date.
5. **Medleys.** One video listed under two works is the same audio twice. It
   is excluded.
6. **The evaluation factories.** The twelve cover factories of section 25 are
   excluded, as decided there.
7. **Songwriting stays in z_s.** An artist's songs share chord vocabulary and
   melodic idiom, so the positives share it and z_s keeps it. This is part of
   the dependence the author wants to keep. It shows as a z_s mode probe above
   chance, to be read against section 25's label-only baseline (0.727 against
   a majority class of 0.585).

### Mechanisms in the literature

| family | examples | what it enforces | verdict |
|---|---|---|---|
| independence penalties | cross-correlation and HSIC (our term); MI minimisation with CLUB (Cheng et al. 2020), IDE-VC (Yuan et al. 2021); adversarial classifiers (Mathieu et al. 2016); total correlation (β-TCVAE, FactorVAE) | I(z_c; z_s) → 0 | penalises legitimate dependence (section 25) |
| capacity bottlenecks | AutoVC (Qian et al. 2019), SpeechSplit (2020), VQ content codes (VQVC+; Cífka et al. 2021) | a code keeps only what the other code does not supply | the residual definition, so independence by another route (section 25); sensitive to bottleneck size |
| normalisation | AdaIN-VC (Chou et al. 2019) | style = channel statistics, content = normalised frames | style as stationary statistics only; too narrow |
| conditioning | ContentVec (Qian et al. 2022): the predictor receives the speaker | the code no longer *needs* the nuisance | removes an incentive, not the information; our decoder already receives both codes |
| factorised support | IOSS (Wang and Jordan 2021), HFS (Roth et al., ICLR 2023) | every combination of values is possible; frequencies are free | the only population-level criterion that allows dependence; assumes every style can meet every content, needs many samples per batch (we have 12), and does not say which code holds which factor. **Fallback arm** |
| paired weak supervision, multi-view invariance | match pairing (Shu et al., ICLR 2020); Ada-GVAE (Locatello et al., ICML 2020); content identifiability with dependent style (von Kügelgen et al., NeurIPS 2021); multimodal (Daunhawer et al., ICLR 2023); multi-view, partial observability (Yao et al., ICLR 2024). In music: Cífka et al. 2021 take style from another segment of the same recording; Wilkins et al. (ISMIR 2024 LBD, WASPAA 2025) learn shared and private spaces from views that share the instrument | each code is what stays invariant across *its own kind of pair* | **chosen** |

### The choice: invariance across matched pairs

* **The theory allows dependence explicitly.**
  * von Kügelgen et al. let style depend on content, statistically and
    causally. They still identify the content block, up to an invertible map,
    from pairs that share content.
  * Yao et al. generalise to several view types: the block that a set of
    views shares is identifiable by contrastive learning, and the latents may
    be causally related.
  * Here there are two view types. Covers share the content block;
    same-artist, same-era recordings share the style block.
  * Träuble et al. (ICML 2021) show the empirical side. Unsupervised methods
    trained on correlated factors encode the correlation into the latents,
    and weak pair supervision removes it.
* **It optimises the criterion section 25 chose for evaluation.**
  * Invariance across pairs that share S and differ in C pushes
    I(z_s; C | S) toward 0. Invariance across pairs that share C and differ in
    S pushes I(z_c; S | C) toward 0.
  * No term touches I(z_c; z_s), so the dependence between the factors is
    left alone. Training and evaluation target the same quantity.
* It needs no adversary and no tuned bottleneck. It is what the content side
  already does; the proposal makes it symmetric.
* **What does the separating.** In InfoNCE, the alignment term (positives
  close) removes whatever varies inside a positive pair; the uniformity term
  keeps what they share from collapsing (Wang and Isola, ICML 2020). Negatives
  that share the nuisance make it useless for the task, not costly to carry:
  conditional contrastive learning (Ma, Tsai et al. 2021). Both are needed:
  alignment removes the leak, and same-nuisance negatives stop the shortcut
  from being learned in place of the real factor.
* **The caveat.** The identifiability results assume that the positives share
  the block *exactly*. With noisy pairs, the code learns what is *usually*
  shared. That is why the listening gate comes first, and why soft positives
  (MIL-NCE over several windows of the partner) are worth keeping.

### The objective (proposed, not implemented)

A batch holds cover pairs (A, B) and style pairs (A, A′). Every window goes
through both encoders, so each pair type supplies the other loss's hard
negatives at no extra cost:

| pair | performer | work | content loss | style loss |
|---|---|---|---|---|
| cover (A, B) | different | same | positive | **hard negative**: same content, different style |
| style (A, A′) | same | different, same era | **hard negative**: same style, different content | positive |

In such a batch neither factor can stand in for the other. Style cannot win
the content task, because A′ shares A's style and is a negative while B
differs in style and is the positive. Content cannot win the style task, for
the mirror reason. This is section 25's way 3 (design the dependence out) in
every batch, without the within-recording assumption of section 25's 2×2
block.

Terms:
1. **Style InfoNCE** (new). Pooled style tokens. The positive is a window of
   A′ (MIL over K windows of A′ to tolerate a sparse intro). Negatives are
   every other window, plus a style queue *with a momentum style encoder*:
   section 6 showed a queue without one collapses. Same-performer entries are
   masked from the denominator, as same-work entries are for content.
2. **Content MIL-NCE** (kept, stricter cover pairs). The style partner A′ is
   another work, so it is a valid content negative and needs no chroma test,
   unlike section 25's within-recording A2.
3. **Plain reconstruction** 2a (kept). It keeps the two codes jointly
   sufficient, so neither pair type can make both of them drop something.
4. **Cover swap** 2b (kept, stricter pairs): decode(s_B, c_A) → B.
5. **Style swap** (new, the mirror of 2b): decode(s_A′, c_A) → A. A real
   target exists because A′ shares A's style. This is Cífka et al.'s
   mechanism, with an album-mate in place of another segment of the same
   recording. Low weight: one album is not one arrangement.
6. **Cycle** 2c: unchanged. It sits near zero and is not the point.
7. **Decorrelation: weight 0** in the main arm.

*Layer mixes.* The style mix stayed at uniform in phase 1 because its only
objective, reconstruction, was degenerate (`CLAUDE.md`). A style contrastive
is the first real gradient it gets. Train unfrozen, as `mqa-w100` did. A style
mix that leaves uniform, plausibly toward different layers than content, is a
cheap sign the style objective is alive (`CLAUDE.md`'s freeze condition 2).

*Memory.* Online MERT caps a step at 12 windows: 3 cover pairs and 3 style
pairs, with no plain tracks (style pairs supply plain-reconstruction windows
of their own).

### Plan, by cost

1. **Mine a sample** (Mac, MusicBrainz only, no YouTube, ~30 min):
   `python scripts/mine_artist_pairs.py --performers 500 --seed 0 --user-agent
   "<name>/0.1 ( <contact> )"`. Report the match rate and the pairs by
   relation.
2. **Listen, blind** (needs the audio: `$DATA` or `--audio-s3`):
   `python scripts/listen_artist_pairs.py --n 40 --controls 14` → judge
   `pairs.csv` (y / p / n) without opening *reveal* →
   `python scripts/listen_artist_pairs.py --score listen_artist_pairs`.
   * Random different-performer pairs are mixed in as controls, because "do
     these share style?" has no zero point. Two 1950s vocal-and-orchestra
     sides sound alike without being by one performer.
   * *Proposed gate:* positives judged same-style ≥ 0.75, and ≥ 0.4 above
     controls. Apply it per relation. If only `same_album` passes, train on
     `same_album` alone.
3. Only if 2 passes: **mine everything** (~9 h, resumable), re-mine stricter
   cover pairs, implement terms 1 and 5, the style queue and the batch mix.
4. **Arms on one budget**, gated on section 25's suite:
   * (a) the current losses;
   * (b) + style InfoNCE and style swap, decorrelation 0;
   * (c) (b) with strict cover pairs only;
   * (d) if leakage remains in (c): + HFS on the pair (z_c, z_s).

*Predictions, before any run:*
* Step 1: under half of the recordings match in MusicBrainz. Credits with
  accompaniment and non-English titles miss most often.
* Step 2: `same_album` scores higher than `within_year`, and controls land
  around 0.2–0.3.
* Step 4, (b) against (a):
  * z_s's cover retrieval (failure (ii)) falls toward chance;
  * z_s's factory-performer accuracy (section 25, column 2) rises;
  * z_c's work mAP stays within noise;
  * z_c's factory-performer accuracy does not fall, since only the covers
    push style out of z_c, and they are the same in both arms.
* The style layer mix leaves uniform in (b) and not in (a).

### Step 2, the listening (the author, 2026-11-23)

`listen_artist_pairs.py --n 40 --controls 14 --audio-s3 $AUDIO_S3` on the box.
The author judged the pairs blind, on the Mac, in
`data/results/listen-artist-pairs/`. `--score`:

| group | n | same style | 95 % interval (y/n only) |
|---|---|---|---|
| positive | 40 | 0.68 | [0.56, 0.86] |
| &nbsp;&nbsp;same_album | 20 | 0.72 | [0.55, 0.93] |
| &nbsp;&nbsp;within_year | 20 | 0.62 | [0.42, 0.85] |
| control | 14 | 0.18 | [0.04, 0.42] |

* *Against the proposed gate* (≥ 0.75, and ≥ 0.4 above controls, per
  relation): both relations clear the margin, by 0.54 and 0.44. Neither
  reaches 0.75.
* *More listening cannot settle a threshold this close.* same_album's
  interval contains 0.75. If the true rate is near 0.72, excluding 0.75 needs
  a half-width under 0.03, which is about 860 pairs. So the open question is
  whether the threshold was right, not whether the data pass it: can a style
  contrastive train on positives of which roughly a quarter to a third do not
  share style?
* *Predictions:* same_album above within_year held (0.72 against 0.62), but
  with heavily overlapping intervals, so it is not established. Controls came
  in at 0.18, just under the predicted 0.2–0.3.
* *The partial verdicts.* `--score` counts p as 0.5, which hides where the
  listener hesitated. `scripts/plot_listen_confusion.py` (written, not run)
  draws the truth × verdict matrix with p as its own column, and
  `--by-relation` splits it by relation.
* *Balancing the controls (the author's decision).* 26 more controls,
  pairs 55–80, bring the session to 40 positives and 40 controls
  (`listen_artist_pairs.py --add-controls 26`, written, not run). They come
  after judging and are not shuffled in, so **they are not blind**: the author
  knows they are controls and has committed to label them by ear anyway.
  * *A check on that.* The 14 blind controls scored 0.18. If pairs 55–80
    score far below that, knowing the answer probably pulled the labels
    toward n, and the 40-control row overstates the separation from the
    positives.
  * *Result (2026-11-24):* the added 26 scored 0.08 (1 y, 2 p, 23 n),
    against 0.18 for the blind 14 (2 y, 1 p, 11 n). The gap points the way
    the bias would, but it amounts to 3 non-n verdicts of 14 against 3 of 26,
    which 14 blind controls cannot tell from noise. All 40 controls together
    score 0.11.
  * The added pairs reuse no recording already in the session, so none of
    them is heard twice.

### Follow-up (2026-12-25): the style-code leak is not the only explanation

A discussion, not a run.

* *Claude's proposal:* before building the style loss, score `mqa-w100`'s
  style tokens on val50 cover retrieval (section 25's test of failure (ii)),
  and use the result to decide whether the style loss is worth building.
* *The author's correction:* that assumes the style code leaking content is
  why disentanglement failed. The content signal may simply be bad: covers of
  one work share less content than expected, as the listening of section 22
  found. Style positives from the same album may be a better signal whether or
  not the style code leaks.
* *Accepted.* The two explanations are separate and can both hold.
  * Bad positives damage z_c: it learns whatever covers do share, which can
    include genre and production. Evidence: the listening (direct), and
    section 21's between-work directions (indirect, on MERT, not on z_c).
  * The leak concerns z_s. It follows from the losses, but is not measured.
  * So the retrieval test does not decide whether to build the style loss. It
    stays as the "before" value for the arms of this section.
* *What style pairs do not replace.* The content loss still needs positives
  that share content and differ in style. Style pairs give it hard negatives
  (A': same style, different content), not positives. Candidates: strictly
  filtered covers, style-only augmentation, or both.
* *Suggested change to the arms, not decided:* add one with strict covers and
  no style loss, to separate the effect of cleaner content positives from the
  effect of style pairs.

**Second exchange (2026-12-25): is a content contrastive needed at all?**

* *The author's argument:* with a style contrastive in place, penalise style
  in z_c and let reconstruction fill it with whatever z_s lacks. That should
  be content. It is the first iteration's logic, mirrored.
* *Accepted:* the logic is the same, so Claude's "the content loss still needs
  positives" was too strong. A content contrastive is not strictly required.
* *Why the residual route is weak, in either direction:*
  * It needs strong reconstruction to fill the residual code. Ours is near
    1.78, against ~2.0 for predicting the mean (section 9).
  * It needs a penalty on style in z_c. Decorrelation also penalises the
    legitimate dependence (section 25). Pushing z_c(A) away from z_c(A') does
    not remove style: the two can differ in content and both still carry it.
  * The residual of "what an album shares" is not only content. It includes
    style that varies within an album or a song: dynamics, arrangement,
    guests.
* *The author's alternative, preferred by both:* two contrastive losses at
  once, style pairs for z_s and improved content pairs for z_c.
* *Arms suggested, not decided:* (a) current; (b) strict covers, no style
  loss; (c) style pairs, no content contrastive (the residual argument);
  (d) both. (d) first, against (b).

---

## 27. A stricter cover filter (2026-12-25)

**Decided (the author):** build the stricter cover filter first, then train
section 26's run D, with style pairs and strict covers together.

Script written, not run: `scripts/filter_covers.py`.

* *Unit.* The anchor, not the pair. `align_covers.py` scores a whole track, but
  training centres a 20 s window on any path point. Each anchor is now judged
  by its own two windows.
* *Coverage ≥ 0.8.* The share of each window's beats matched one to one inside
  the other window. Targets mechanisms 4 and 5 of section 22: windows past the
  aligned stretch, gaps, and tempo differences.
* *Chroma correlation,* after the OTI and after subtracting each track's mean
  chroma. An absolute measure, against mechanism 2 (matches relative to each
  pair). The subtraction removes the credit for merely sharing a key.
* *Calibration without labels.* 5,000 pairs from different works go through the
  same alignment and filter. The threshold is the lowest with an estimated
  false share ≤ 5 %.
* *Pairs dropped outright:* same performer, same video, near-duplicate
  recordings.
* *Selection.* Up to K = 40 per work, fresh recordings first, then the higher
  correlation. Every alignment on disk is a candidate. Works may stay below K.
* *Output.* `manifests/train_w100_strict/`, whose alignment files hold only the
  accepted anchors, so the training, extraction and listening code reads them
  unchanged.

**What it cannot catch.** Chroma is harmony, so a pair with the same chords and
another melody passes. Nor does the null cover two sections of one song that
share a progression. Listening is the check.

**What to decide from the counts.** The step budget is fixed, so fewer pairs
means more passes over each one, which sections 5–9 tied to memorisation. If
too few survive, align more candidates per work before loosening the filter.

### Dry run (2026-12-25)

`filter_covers.py --dry-run` on `train_w100`, defaults (coverage 0.8).

* 78,314 pairs fail the whole-track score, 72 share a performer, 10 are
  near-duplicates, 4 have no window that fits. 46,002 reach the window test.

| corr (coverage 0.8) | pairs | works | null passing, of 5,000 | est. false |
|---|---|---|---|---|
| 0.20 | 25,613 | 952 | 30 | 2.9 % |
| 0.40 | 24,765 | 945 | 10 | 1.0 % |
| 0.50 | 22,455 | 940 | 4 | 0.4 % |
| 0.60 | 16,870 | 887 | 0 | 0.0 % |
| 0.70 | 9,377 | 690 | 0 | 0.0 % |

| coverage (corr 0.20) | pairs | works | est. false |
|---|---|---|---|
| 0.5 | 44,647 | 957 | 14.2 % |
| 0.7 | 34,706 | 957 | 7.3 % |
| 0.8 | 25,613 | 952 | 2.9 % |
| 0.9 | 12,724 | 883 | 0.2 % |

* At corr 0.20 and the cap of 40: 22,589 pairs, 952 works, 21,124 recordings,
  median 23 pairs per work, 59 works below 5.
* *The calibration did not choose a threshold.* 0.20 is the bottom of the grid
  and already meets the 5 % target, so coverage does nearly all the work
  against unrelated songs. The null says nothing about the errors that remain:
  another section of the same song, or the same chords with another melody.
* *Recommended (Claude), not yet decided:* `--min-corr 0.5`. It costs 12 % of
  the pairs and 12 works. Above 0.55 the losses accelerate.
* *Next:* write the set and listen to 30 pairs.

### Listening to 30 strict pairs (the author, 2026-12-25)

`data/results/listen-strict-pairs/pairs.csv`, one pair per work, labelled
without seeing the scores. No notes were written.

| verdict | n | share | Wilson 95 % | median whole-track score |
|---|---|---|---|---|
| y | 11 | 0.37 | [0.22, 0.54] | 0.254 |
| p | 12 | 0.40 | [0.25, 0.58] | 0.352 |
| n | 7 | 0.23 | [0.12, 0.41] | 0.253 |

* Counting p as 0.5, 0.57. The same-album style pairs scored 0.72 on their own
  question (section 26).
* The 0.4 % estimated false share at corr 0.5 is far below the 23 % heard as
  different content. The null covers unrelated songs only, as warned.
* All 7 n lie below a whole-track score of 0.33; the 12 pairs above it are
  4 y and 8 p. That cut was read off these labels, on 12 pairs. It would remove
  n without raising the share of y.
* *Not known:* whether this improves on the old pairs, which were never
  labelled with the same key; and whether p means "half the window" or "same
  chords, another melody".
* *Next:* join the labels with each window's correlation and coverage.

**The labels against the window measurements (2026-12-25).** AUC over the 30
pairs, bootstrap 95 % by pair:

| measure | y or p against n | y against p or n |
|---|---|---|
| chroma correlation | 0.80 [0.61, 0.95] | 0.66 [0.44, 0.85] |
| accepted anchors in the pair | 0.77 [0.58, 0.92] | 0.75 [0.56, 0.91] |
| coverage (all ≥ 0.8 already) | 0.55 [0.28, 0.80] | 0.73 [0.54, 0.89] |
| whole-track score | 0.70 [0.49, 0.87] | 0.46 [0.23, 0.70] |

| kept if | y | p | n |
|---|---|---|---|
| corr ≥ 0.50 (this set) | 11 | 12 | 7 |
| corr ≥ 0.55 | 8 | 9 | 2 |
| corr ≥ 0.60 | 6 | 7 | 1 |
| corr ≥ 0.55 and ≥ 50 anchors | 8 | 5 | 1 |

* The bad pairs do cluster near 0.50: 5 of the 7 n are below 0.54. The
  author's argument for a stricter threshold holds.
* Correlation separates n from the rest. It does not clearly separate y from p.
* The anchor counts were taken at corr 0.5; a higher threshold lowers them.
* All cuts are read off the same 30 labels, 7 of them n. They need a fresh
  sample before they count as a result.
* *Suggested, not decided:* corr 0.55 with a higher `--min-anchors`, sized by
  dry runs, then 30 new pairs.

**What the p labels were (the author, 2026-12-25).** Mostly the same chords and
part of the same melodies, with one window holding more: added melodies,
rhythmic instruments or voices. Others had roughly the same chords and
melodies, different enough to notice.

* *Reading (Claude):* most p are usable positives. Added rhythm instruments and
  voices are largely arrangement, which z_c should ignore. An added melody is
  content that only one side has, so those pairs are noisier. The filter
  should be judged on its share of n, not of y.
* On that reading the first set had 23 usable pairs of 30, and at corr ≥ 0.55
  it has 17 of 19.

**Dry runs at corr 0.55** (after the cap of 40):

| `--min-anchors` | pairs | works | recordings | median per work | works below 5 |
|---|---|---|---|---|---|
| 8 | 17,799 | 925 | 16,797 | 16 | 147 |
| 30 | 14,538 | 883 | 13,803 | 13 | 240 |
| 50 | 12,625 | 835 | 12,034 | 11 | 267 |

* *Suggested, not decided:* 8. Among the labelled pairs at corr ≥ 0.55, asking
  for 30 removes one n and one p, and it costs 3,261 pairs and 42 works.
* *Next:* write that set and label 30 new pairs (seed 1). Proposed gate: at
  most 3 n of 30.

**Decided (the author, 2026-12-25): corr 0.70, not 0.55.** The set is
rewritten at `--min-corr 0.7 --min-anchors 8`: at most 9,377 pairs over 690
works before the cap of 40.

* *For it:* the three labelled pairs above 0.70 were all y, and `mqa-w25`
  trained well on ~8.7 k pairs over 241 works.
* *Cost:* 3 of the 11 labelled y and none of the 12 p remain, and each pair is
  repeated about twice as often as at 0.55.
* *Next:* 30 new pairs from this set (seed 1). Also note whether the two sides
  still differ in style, since near-copies teach z_c little.

---

## 28. Run D: style pairs and strict covers together (2026-12-25)

**Requested (the author):** retrain the encoders on the corr ≥ 0.70 covers with
a style contrastive loss. Code written, not run. When it was written, the 30
labels of the 0.70 set were still blank and the same-album pairs had not been
seen on the Mac.

* *Data.* `scripts/build_style_manifest.py` adds `style_pairs.jsonl` (same
  album only), `performers.json`, and one validation pair for each of 300
  held-out performers, whose pairs are never style positives.
* *Batch.* 3 cover pairs and 3 style pairs, 12 windows, no plain tracks. When a
  side of the cover pair has an album-mate, the style pair starts from that
  same window ("linked"). Then the cover is the style loss's hard negative and
  the album-mate the content loss's. Otherwise the style pair comes from a
  performer drawn uniformly.
* *Style InfoNCE,* weight 1, with its own momentum encoder and queue.
  Same-performer entries are masked.
* *Style swap,* weight 0.1: decode(c_S, s_T) → S.
* *Decorrelation* 0. *Queues* 2,700, i.e. 900 steps of content keys, as in
  `mqa-w100`. *Augmentation* on. *Layer mixes* unfrozen, from uniform.
* *Validation* reports the 2×2 every time:

  | | covers | performers |
  |---|---|---|
  | content tokens | `content_work_map`, high | `content_performer_map`, low |
  | style tokens | `style_work_map`, low | `style_performer_map`, high |

* *best.pt* is chosen on `both_map`, the geometric mean of the two high cells.
  The leakage cells are reported, not optimised.

**Caveats.**
* At most 9,377 cover pairs and 3 per step means at least 28 passes in 87,372
  steps, more than any earlier run made before its best checkpoint except
  `mqa-w25` (~25).
* Album-mates share production, so the style task can be solved partly by
  mastering or upload cues (section 26, risk 1).
* The held-out performers' recordings can still appear in cover pairs, for this
  run and for the earlier ones.
* `val/contrastive` uses 3 pairs per batch instead of 4, so it is not
  comparable with earlier runs. The retrieval metrics are.
* Run D changes the covers, the style terms, decorrelation and the batch at
  once. Attributing a gain to the style pairs needs arm (b), strict covers
  alone.

**Before launching:** score `mqa-w100` on the same 2×2 with
`evaluate_encoder.py --style-manifest`. That is the "before" row.

### The same-album pairs, from MusicBrainz's bulk dump (2026-12-26)

* *The API route failed.* After ~12 hours `mine_artist_pairs.py` had done 1,850
  of 30,907 lookups, with about a week left: the server answered 503 "busy".
* *Replacement:* `scripts/mine_album_pairs.py` streams the canonical data dump
  of 2026-12-17 (32.3 M rows) once and matches it locally. 14 minutes, nearly
  all of it download. The matches are saved, so rebuilding takes a second.
* *Result:* 17,954 of 30,907 recordings found (58 %). **5,740 same-album pairs,
  2,648 performers, 7,515 recordings;** 1,769 performers have a single pair.
* *Check against 1,753 API lookups:* songs found 957 by the API, 984 by the
  dump, 936 by both. Where the API knew both albums, 237 of the dump's 270
  pairs agree (88 %). Several of the other 33 share a real album that the API
  did not pick.
* *Excluded by name:* compilations, live albums, bootlegs, and self-titled
  albums, since an artist may have several. The dump gives no release type, so
  some compilations remain.
* *No within_year pairs:* the dump has no dates.
* *Smaller than assumed.* 300 performers go to validation. With 3 style pairs
  per step, 87,372 steps draw about 260,000 style pairs from roughly 5,000, i.e.
  ~50 each. The windows are random, but the style side now also repeats more
  than any earlier run. Watch `style_performer_map` for an early peak.

---
