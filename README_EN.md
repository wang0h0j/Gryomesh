# Focus is the Next Step
### A Joint-Representation-Style Training Method for Language Models

[中文](README.md) | **English**

> **Status**: Both the models and experiments in this project are still actively running and evolving. This repository hosts the interim technical note and a minimal reproducible script, and will be updated as experiments progress.
>
> - Minimal reproducible training script: [`examples/train_tiny_focus.py`](examples/train_tiny_focus.py) (single-file, PyTorch-only, optional `--use_engram 1`)

## 1. Motivation and Hypothesis

Autoregressive modeling is the dominant paradigm for language models today, yet pure autoregressive LLM training introduces substantial computational redundancy and leaves the internal mechanics difficult to interpret. Borrowing the interleaved joint-representation style of VLMs, this work modifies pure-text LLMs (hereafter referred to as the **`Focus`** architecture) so that autoregressive decoding and semantic forecasting/diffusion form an internal joint representation.

Specifically, we interleave one or more groups of **planning slots `<P>`** from a **Temporal Branch** into the autoregressive sequence, where they participate in global causal self-attention as un-decayed Keys/Values and Queries. The Temporal Branch groups slots by relative temporal direction and horizon—past vs. future, short-range vs. long-range—where future slots are generated via diffusion and past slots are injected via compression. Meanwhile, a distance-based soft decay is applied to plain-text Keys in the **AR Backbone**, encouraging the model to pull long-range semantic information from the Temporal Branch.

In this setup, **temporal representations produced by the Temporal Branch interact with the AR Backbone (orthogonal in role, yet carrying depth across the interface)**:
- **AR Backbone**: a standard Llama-3 GQA decoder focused on discrete token decoding for the current frame.
- **Temporal Branch**: a Flow Matching diffusion module producing future forecast vectors to guide autoregressive decoding.

> Token distributions and semantic evolution in language can be viewed as two representational directions with distinct degrees of freedom: the former describes what may be expressed at the current moment, while the latter describes how meaning may unfold into the future.
>
> Although functionally distinct, the two are not infinitely thin orthogonal slices. Current symbols exert a finite range of influence along the temporal dimension, while future semantics occupy a finite probability width within the current symbol space.
>
> Each unfolds along its primary direction while maintaining finite thickness in the other's dimension. The continuity of language may arise precisely from the ongoing overlap, projection, and mutual constraint between these two representations.

This treats the Temporal Branch as a second modality of continuous semantic representation inside the language model, steering token-level decoding. A simple intuition is that when humans speak or write, we often hold a **mental draft / sketch** that feels visual or structural rather than purely sequential; this can be viewed as a form of joint representation as well.

```mermaid
flowchart LR
    T["Discrete Token Sequence x_1..x_T"] --> E["Token Embedding"]
    E --> L["20L Llama-Baseline<br/>(Standard Causal Self-Attention + SwiGLU)"]
    L --> H["LM Head"]
    H --> O["Next-Token Logits<br/>(Current-frame distribution & long-range semantics mixed)"]
```

---

## 2. Method

The following unified notation is used across the text and diagrams:

| Symbol / Term | Meaning |
| :--- | :--- |
| **`Focus` / `Focus + Engram`** | Dual-stream joint-representation LM / variant with CPU static conditional memory |
| **AR Backbone** | 20-layer Llama-3 GQA decoder responsible for current-frame token decoding |
| **Temporal Branch** | `PatchConceptVAE` + 4L causal history encoder + 12L AdaLN-Zero DiT |
| **`<P>` / `z_draft`** | 16 interleaved planning slots / 2-step diffused future forecast vectors from the Temporal Branch |
| **`Engram` / `<P_kb>`** | Host-RAM N-gram sparse hash table / 16 extension slots from planned internal Latent-RAG |

### 2.1 Dual-Stream Joint Representation and Collapse Prevention

A primary challenge in joint training is that both branches originate from the same discrete token stream, which easily leads to two failure modes: the front-end concept encoder collapses to a constant vector, or the AR Backbone hijacks planning slots `<P>` as meaningless attention sinks through backpropagated CE gradients.

In `Focus`, we apply four structural constraints:
1. **Concept Compression and Reconstruction (`PatchConceptVAE`)**: Every chunk of `C=64` tokens (`P=4` tokens per patch) is compressed 4:1 into `R=16` continuous concept slots (`d_c=768`), regularized by a 4-token intra-patch reconstruction cross-entropy loss (`recCE`) to preserve lexical information.
2. **Dual-Horizon Past/Future Grouping (`dual_horizon=1`)**: After every 64 text tokens, 16 planning slots `<P>` are interleaved and partitioned into four groups:
   - `[0..3]` Short-range past (compressed concepts of the current chunk)
   - `[4..7]` Long-range past (global context summary from a 4-layer causal history encoder)
   - `[8..11]` Short-range future (`1–64t`, first half of `z_draft` sampled from Gaussian noise via 2-step Euler integration using a 12-layer AdaLN-Zero DiT)
   - `[12..15]` Long-range future (`65–256t`, same-document targets aggregated across hops 2–4)
   - The Temporal Branch is jointly supervised with Flow Matching MSE and symmetric diagonal InfoNCE (`dCE`).
3. **Gradient Isolation**: `.detach()` is applied to `<P>` before entering the AR Backbone, blocking AR CE gradients from flowing back into the Temporal Branch so it is shaped solely by temporal forecasting objectives.
4. **Soft Distance Decay on Text Keys (`text_decay_slope = 0.008`)**: Full causal lower-triangular attention is retained, with an ALiBi-style linear distance decay applied only to plain-text Keys while `<P>` slots remain un-decayed.

```mermaid
flowchart TB
    X["Input Sequence x (64t chunks)"] --> TE["Token Embedding"]
    X --> VAE["PatchConceptVAE (4:1 compression)<br/>64t -> 16x768 concept slots | recCE"]

    subgraph TB_Mod["Temporal Branch"]
        direction LR
        VAE --> HIST["4L Causal History Encoder"]
        HIST --> DIT["12L AdaLN-Zero DiT<br/>2-step Euler -> z_draft<br/>(Flow Matching + InfoNCE)"]
        VAE -. "Short past [0..3]" .-> P["Planning Slots &lt;P&gt; (16 slots)<br/>Short Past | Long Past | Short Future (1-64t) | Long Future (65-256t)"]
        HIST -. "Long past [4..7]" .-> P
        DIT -. "Short/Long future [8..15]" .-> P
    end

    P --> DET[".detach() Gradient Isolation"]
    TE --> INT["Interleaving: [Chunk0(64) | &lt;P0&gt;(16) | Chunk1(64) | &lt;P1&gt;(16) | ...]"]
    DET --> INT
    INT --> AR["AR Backbone (20L Llama-3 GQA)<br/>Soft decay on text Keys (slope=0.008) / Zero decay on &lt;P&gt;"]
    AR --> OUT["LM Head -> Current-Frame Token Decoding"]
```

### 2.2 Static Conditional Memory and Internal Latent-RAG Design

On top of `Focus`, small-scale models remain bounded by limited active GPU parameters for storing large volumes of static entities and fixed expressions. We explore two complementary memory attachments that add negligible active GPU FLOPs:

1. **CPU-Offloaded Static Conditional Memory (`Focus + Engram`)**:
   - Four deterministic 2/3-gram sparse hash tables reside in host CPU RAM (isolated across document boundaries; `4,718,592 × 64` per head, `1,207.96M` total parameters, `0` VRAM), updated in-place via CPU `SparseAdam`.
   - Retrieved embeddings are shared across both streams: one path feeds into `PatchConceptVAE` to ground concept compression and forecasting; the other is injected into plain-text positions at AR Backbone layers `L02 / L06 / L10` via context-aware gated residuals (`<P>` slots masked out).
   - It also supports hot-pluggable, zero-initialized lightweight sparse patch tables (`Delta-Engram`): keeping the GPU backbone and main 1.21B table frozen, only the patch table is updated for new facts or domains and can be loaded/unloaded cleanly.

2. **Internal Latent-Space RAG via the Temporal Branch (`Latent-RAG`)**:
   - Deterministic N-gram tables excel at O(1) lookup for surface phrases and frequent entities, but cannot retrieve long passages by semantics across paraphrases. Because the Temporal Branch already emits a future forecast vector `z_draft` aligned with the `PatchConceptVAE` space every 64 tokens, it can naturally serve as an **internal semantic retrieval query**.
   - The two-stage design: once the `PatchConceptVAE` coordinate space stabilizes, freeze it and encode external knowledge chunks offline into `(768d retrieval key, 16×768 lossless concept slots)` stored in a vector index. At inference or stage-2 training, `z_draft` queries the index every 64 tokens and appends the retrieved 16 extension slots `<P_kb>` alongside `<P>` (`[prefix_64 | 16 <P> | 16 <P_kb> | answer_64]`) via a lightweight MLP projection, allowing the AR Backbone to read retrieved knowledge directly in latent space without expanding it into long text prompts.

```mermaid
flowchart TB
    X["Input Sequence x"] --> HASH["CPU 2/3-gram Hashing (Doc-isolated)"]
    HASH --> ENG["CPU RAM Engram<br/>1.21B sparse table / 0 VRAM<br/>(+ Hot-pluggable Delta-Engram)"]

    X --> VAE["PatchConceptVAE"]
    ENG -- "1. Entity features" --> VAE
    VAE --> DIT["Temporal Branch (4L Hist + 12L DiT)<br/>Outputs &lt;P&gt; and forecast vector z_draft"]

    subgraph FutureRAG["Planned Extension: Internal Latent-RAG (Dashed Box)"]
        direction LR
        VDB[("Offline Vector Index<br/>Frozen VAE encoding<br/>Key: 768d | Val: 16x768")]
        KB["Extension Slots &lt;P_kb&gt; (16 slots)<br/>Lightweight MLP"]
        VDB -. "Top-K Semantic Match" .-> KB
    end

    DIT -. "Query with z_draft every 64t" .-> VDB

    DIT --> BUS["Planning Bus &lt;P&gt; (.detach)"]
    KB -. "Extension slots" .-> BUS

    X --> TE["Token Embedding"]
    TE --> AR["AR Backbone (20L Llama-3 GQA)<br/>Gated injection at L02 / L06 / L10"]
    BUS --> AR
    ENG -- "2. Gated residual into text positions" --> AR
    AR --> OUT["LM Head -> Token Decoding"]

    style FutureRAG fill:#fafafa,stroke:#888,stroke-width:2px,stroke-dasharray: 6 4
    style VDB fill:#fff,stroke:#888,stroke-dasharray: 5 5
    style KB fill:#fff,stroke:#888,stroke-dasharray: 5 5
```

---

## 3. Experimental Observations

### 3.1 Pre-Training Progress and Layer-Wise Attention Specialization

All runs use the same `65,534` BPE vocabulary and Chinese pre-training corpus on a single RTX 4090 (`Focus`, 277M) and a single RTX 3090 (`Focus + Engram`, 278M active GPU params + 1.21B CPU Engram), with a 20-layer `Llama-Baseline` (167M) trained for 1 full epoch (`25.74B` tokens) as a reference.

Because the runs are still small-scale and early in pre-training (`7.24B` tokens for `Focus` and `3.83B` tokens for `Focus + Engram`, both prior to LR annealing), absolute perplexity remains relatively high, yet internal ablations show consistent directional signals:
- Zeroing planning slots `<P>` (`Zero-P`) degrades out-of-sample perplexity sharply, confirming that the AR Backbone relies substantially on the Temporal Branch.
- Adding `Engram` noticeably lowers OOS cross-entropy at comparable token budgets (disabling the static table increases OOS CE by ~`+0.17` nat) and mitigates the late-stage `pCos < pDiv` drift observed on `Focus` (`Focus + Engram` maintains `pCos > pDiv` throughout training so far). Furthermore, updating only a lightweight `Delta-Engram` patch table allows rapid writing and lossless unloading of specific new facts.

#### Geometric Specialization Across Attention Layers: Detailed 6-Layer Comparison

To inspect how these architectural changes reshape internal information routing, we extract averaged attention matrices at six evenly spaced layers (`L00 / L04 / L08 / L12 / L16 / L19`) on the exact same unseen Zhihu passage (first `192` tokens, i.e., three 64-token chunks `Chunk 0 / Chunk 1 / Chunk 2`). To avoid cold-start boundary effects, all quantitative breakdowns below are measured using **`Chunk 2` as the Query window**.

> **Reading the Heatmaps (Brightness Scale & Guide Lines)**:
> - Colors use the `magma` palette on a `log10(Attention)` scale spanning `[-5, 0]`: **bright yellow / orange bands** indicate high attention weights (~`10^-2` to `10^-1`), **magenta / purple** indicates moderate weights (~`10^-3`), and **dark purple / near-black bands** indicate very low weights (`< 10^-4`, effectively ignored). The solid black upper-right triangle is the causal mask.
> - In `Focus` and `Focus + Engram`, **cyan dashed lines** mark the start of each 16-slot `<P>` planning block (`64`, `144`), and **green dashed lines** mark its end (`80`, `160`).

##### 1. `Llama-Baseline` (25.74B, full epoch): Heavy Token-0 Attention Sinks in Mid-to-Deep Layers

![Llama-Baseline 6-Layer Attention Panorama](assets/llama_baseline_d768_L20_multilayer.png)

| Layer | `Token0_Sink` (Col 0) | Local Text (`dist ≤ 16t`) | Distant Content (`>16t`, excl. `T0`) | Structural Pattern |
| :---: | :---: | :---: | :---: | :--- |
| **L00** | `0.13%` | `26.65%` | `73.22%` | Broadly spread at entry |
| **L04** | `0.25%` | `54.52%` | `45.23%` | Contracts toward local diagonal syntax |
| **L08** | **`29.68%`** | `35.00%` | `35.32%` | Bright vertical column emerges at token 0 |
| **L12** | **`49.86%`** | `21.58%` | `28.56%` | Nearly half of attention mass dumped into token 0 |
| **L16** | **`36.84%`** | `30.04%` | `33.12%` | Persistent sink; diffuse off-diagonal texture |
| **L19** | `2.36%` | `76.43%` | `21.22%` | Refocuses sharply on local neighbors for output |

In the standard autoregressive baseline, the dominant visual feature in `L08–L16` is the bright vertical stripe at column 0: by `L12`, **`49.86%`** of attention probability mass is absorbed by the first token, which carries little current-frame semantic value, while the remaining off-diagonal region shows no clear cross-chunk geometry.

##### 2. `Focus` (step 441.6k, 7.24B tokens): Sink-Free Four-Stage Layer Pipeline

![Focus 6-Layer Attention Panorama](assets/vlmllm_dh_c64_441k_multilayer.png)

| Layer | Total `<P>` Share | Distant `P0` / Recent `P1` | Short Past (`0–3`) | Long Past (`4–7`) | Short Future (`8–11`) | Long Future (`12–15`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L00** | **`51.17%`** | `19.53% / 31.64%` | `6.84%` | **`14.20%`** | `15.01%` | **`15.12%`** |
| **L04** | `30.56%` | `13.31% / 17.25%` | `12.81%` | `7.07%` | `7.31%` | `3.37%` |
| **L08** | `27.13%` | `15.80% / 11.34%` | `8.75%` | `3.09%` | `11.46%` | `3.84%` |
| **L12** | `45.97%` | `26.46% / 19.51%` | `16.30%` | `4.07%` | **`19.42%`** | `6.18%` |
| **L16** | **`49.68%`** | `26.39% / 23.29%` | **`20.24%`** | `3.38%` | **`20.93%`** | `5.12%` |
| **L19** | `34.06%` | `13.63% / 20.44%` | `15.29%` | `4.52%` | `11.47%` | `2.79%` |

Compared with `Llama-Baseline`, `Focus` displays two distinct structural patterns:
- **Sink Elimination and Structured Planning Bands**: The column-0 stripe disappears and is replaced by two clean vertical bands over `P0(16)` and `P1(16)`, each subdivided by the four horizon groups without collapsing onto a single sink slot.
- **Non-Monotonic Four-Stage Pipeline (High → Low → High → Taper)**:
  1. **Entry Context Setting (`L00`)**: Immediately allocates `51.17%` of attention to `<P>`, led by **long-range past (`14.20%`) and long-range future (`15.12%`)** to establish global topic framing.
  2. **Early-Mid Local Syntax Dip (`L04–L08`)**: `<P>` share drops to `27%–31%`, returning ~`70%` of attention to the local text diagonal for syntax and phrasing, while short-range future attention begins ramping up (`7.31% → 11.46%`).
  3. **Deep Dual-Engine Planning Peak (`L12–L16`)**: `<P>` share climbs back to **`49.68%`**, forming a nearly 1:1 symmetric pair of bright stripes at `L16` between **short-range past (`20.24%`) and short-range future diffusion (`20.93%`)**, with distant `P0` (`26.39%`) attended slightly more strongly than recent `P1` (`23.29%`).
  4. **Exit Token Selection (`L19`)**: `<P>` tapers to `34.06%` to blend planning cues with local text for final vocabulary projection.

##### 3. `Focus + Engram` (step 467.2k, 3.83B tokens): Bandwidth Migration from Short-Range Past to Long-Range Context

![Focus + Engram 6-Layer Attention Panorama](assets/vlmllm_engram_470k_multilayer.png)

| Layer | Total `<P>` Share | Distant `P0` / Recent `P1` | Short Past (`0–3`) | **Long Past (`4–7`)** | Short Future (`8–11`) | **Long Future (`12–15`)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L00** | **`56.72%`** | `24.60% / 32.11%` | `5.37%` | **`24.40%`** | `13.47%` | `13.48%` |
| **L04** | `25.10%` | `11.35% / 13.75%` | `5.15%` | `10.97%` | `6.07%` | `2.91%` |
| **L08** | `23.73%` | `14.57% / 9.16%` | `2.79%` | `9.10%` | `7.82%` | `4.02%` |
| **L12** | `47.43%` | `26.76% / 20.68%` | `4.53%` | **`17.96%`** | `17.09%` | **`7.85%`** |
| **L16** | **`55.13%`** | `29.88% / 25.25%` | **`3.35%`** | **`22.22%`** | **`20.23%`** | **`9.33%`** |
| **L19** | `40.85%` | `18.20% / 22.65%` | `4.12%` | **`17.02%`** | `13.55%` | `6.16%` |

Comparing `Focus` and `Focus + Engram` side by side reveals two consistent effects:
1. **Preservation of the Four-Stage U-Shaped Rhythm**: `L00 (56.7%) → L04–L08 (23.7%–25.1%) → L12–L16 (47.4%–55.1%) → L19 (40.9%)`, suggesting that this layer-wise division of labor is a stable emergent property of the dual-stream constraints rather than a run-specific artifact.
2. **Clear Shift Toward Longer Horizons**: Across all mid-to-deep layers (`L12 / L16 / L19`), **short-range past (`0–3`) is largely vacated (e.g., `20.24% → 3.35%` at `L16`)**, while the freed attention mass shifts directly into **long-range past (`4–7`: `3.38% → 22.22%` at `L16`; `14.20% → 24.40%` at `L00`)** and **long-range future (`12–15`: `5.12% → 9.33%` at `L16`)**, with `Chunk 2` attending even more heavily to distant `P0` (`29.88%`).

##### Closer Look at the Dark Bands After Layer 16 (`L16 → L19`)

Two distinct dark regions appear between `L16` and the final layer `L19` (layer 20): **the darkening lower-left distant-text region**, and **narrow vertical dark stripes inside the `<P>` columns**. Inspecting all five tail layers (`L15–L19`) reveals the corresponding transitions:

- **Lower-left distant-text darkening (`L17–L18` cross-check → `L19` contraction)**: After `<P>` peaks at `L16`, `L17–L18` temporarily reduce `<P>` share by ~`15%–18%` (`Focus`: `49.7% → 32.4%`; `Focus + Engram`: `55.1% → 36.7%`) while increasing attention to distant text (`>8t`) up to `39%–43%`. At the final layer `L19`, distant-text share drops sharply (`Focus`: `42.6% → 22.4%`, attention entropy `4.11 → 3.67`) while local 8-token neighbor attention jumps (`Focus`: `17.7% → 43.5%`; `Focus + Engram`: `15.8% → 31.3%`). The dark lower-left triangle at `L19` thus reflects the exit layer dropping broad distant reading and narrowing onto local neighbors plus `<P>` for next-token projection.
- **Vertical dark stripes inside `<P>` mark suppressed horizon groups**: In `Focus`, the dark stripe across `L16–L19` lies on long-range past (`4–7`, only `2.6%–4.5%`). In `Focus + Engram`, it flips to short-range past (`0–3`), dropping as low as `1.14%` at `L17` and `0.46%` at `L18`, appearing almost black under `log10` scaling. The exact functional role of these late-layer dark bands warrants further probing.

##### Side-by-Side Summary

| Dimension | `Llama-Baseline` | `Focus` | `Focus + Engram` |
| :--- | :--- | :--- | :--- |
| **Mid-to-Deep (`L12–L16`) Mass** | `37%–50%` absorbed by Token-0 Sink | `46%–50%` routed to dual-horizon `<P>` | `47%–55%` routed to `<P>`, longer-horizon |
| **Cross-Layer Structure** | Diffuse outside diagonal & col 0 | Emergent 4-stage non-monotonic pipeline | Same 4-stage pipeline, sharper deep focus |
| **Deep (`L16`) Horizon Focus** | No explicit planning slots | Short past (`20.2%`) ≈ Short future (`20.9%`) | Short past (`3.4%`) recedes; Long past (`22.2%`) + Future (`29.6%`) dominate |

Taken together, these three 6-layer panoramas indicate that under `.detach()`-isolated temporal planning slots and soft text decay, attention layers no longer rely on a meaningless Token-0 sink to dump excess probability mass, and instead self-organize geometrically across depth and horizon. When static N-gram conditional memory is added to handle local lexical lookup, deep attention layers further shift their capacity toward longer-range past and future context.

---

### 3.2 Observation and Hypothesis on a Grokking-Like Transition

When fine-tuning `Focus + Engram` with independent 16-slot extension `<P_kb>` across 8 domains (non-repeating samples; 4-way mix of normal match / prefix-dropped blind decoding / random mismatched block / zeroed extension), we observed a sharp transition mid-training: loss decreased slowly at first, then once `kb_scale` crossed a threshold, both normal-match and prefix-dropped blind-decoding losses dropped steeply within a few hundred steps toward the front-end `PatchConceptVAE` reconstruction floor (~`1.6–1.7` nat), while the zeroed-extension branch stayed close to the original model baseline. Under greedy zero-prefix blind decoding, feeding only 16 latent vectors was sufficient to reconstruct numerous entities, formula symbols, and proper names from unseen text in order (e.g., Engels, Descartes, Hobbes, Feuerbach).

One possible guess is that `PatchConceptVAE` already preserves most lexical details at 4:1 compression during pre-training; early in fine-tuning, the backbone only extracts coarse topic cues from `<P_kb>`, but once `kb_scale` and slot positional embeddings pass a critical magnitude under prefix-dropout pressure, the backbone may abruptly form a slot-wise decoding circuit approximating the inverse of `PatchConceptVAE`. Work on combining this latent readout capability with open-domain retrieval-augmented continuation is currently underway.

---

### 3.3 Custom Diagnostic Metrics

| Metric | Definition | Purpose |
| :--- | :--- | :--- |
| **`recCE`** | Cross-entropy of reconstructing original 4-token patches from 4:1 compressed `PatchConceptVAE` vectors | Tracks whether the concept encoder retains lexical fidelity or collapses |
| **`diff`** | Flow Matching velocity-prediction MSE of the Temporal Branch DiT | Measures continuous latent denoising fit |
| **`dCE` / `dT1`** | Symmetric InfoNCE loss and in-batch Top-1 retrieval accuracy between 2-step `z_draft` and target future blocks | Checks cross-sample discriminability of diffused future plans |
| **`pCos` / `pDiv`** | Mean cosine similarity of `z_draft` to true future / to rolled mismatched batch samples | Detects drift toward generic mean vectors |
| **`Shuf-P` / `Zero-P`** | OOS CE when `<P>` is shuffled across samples / zeroed out | Separates sample-specific semantic gain (`Real < Shuf-P`) from overall reliance on `<P>` (`Zero-P`) |
| **`sc` (`plan_scale`)** | Learnable global scaling factor on `<P>` residual injection | Tracks how strongly the backbone opens the planning gate during training |

---

## 4. Future Directions

1. **Scaling**: Test whether `Focus` scales cleanly to larger active parameter counts (e.g., `1B–7B+`) and fuller training budgets (full annealing plus high-quality code/math and instruction SFT), along with stricter IsoFLOP baselines.
2. **Editable Temporal Branch and External Interfaces**: Treat the Temporal Branch as a standardized latent interface—exploring external vector databases (Stage-2 Latent-RETRO with frozen VAE coordinates), latent recurrence (`Loop`), mesh-like inter-module links, or external steering models to improve controllability, predictability, and domain editability.
3. **Refining Branch Allocation and Embedding (`v3` exploration)**: Shift more depth into the Temporal Branch while keeping the AR Backbone as a lighter local decoder, combined with a log-spaced overlapping multi-scale band pyramid (`0–64 / 0–192 / 64–512 / 256–2048`) and learnable per-layer band routers (`PerLayerBandRouter`).

---

## 5. Afterword

From my earlier study of the JEV mechanism, I analyzed that during autoregressive generation, a model actually produces two orthogonal distributions: one for the next token at the current position, and another for the temporal distribution of subsequent semantics—including potential semantic developments (turns, antonyms, near-synonyms)—all of which can be separated from hidden states. This led me to try training a model from scratch that structurally separates the spatial distribution of tokens at the current frame from the temporal distribution of future ordering. Initially I attempted this separation inside the residual stream, but found that geometric constraints on the residual stream could restrict the degrees of freedom of individual MLP neurons and hurt parameter efficiency. After encountering VLM and JEPA ideas, I came up with letting the LLM self-organize an internal joint representation, allowing the spatiotemporal structure and its derived semantic structure to form geometric features directly in the attention layers.

The rough experiments above suggest that this route of geometricizing LLM attention layers is at least plausible. Constrained by compute, I cannot run fast large-scale experiments—a single pre-training run on two consumer GPUs takes at least half a month and remains small in scale. Even so, the behavior of these small models has already surprised me. I hope others who share this interest can push this direction further, and collaboration is very welcome.

Special thanks to the author of `minimind`, who guided my initial entry and basic understanding of model training, and to Andrej Karpathy's open courses for giving me systematic exposure to training models.

Special thanks to Gemini (this quirky little buddy): my mental model of LLMs began taking shape with Gemini's help back in the June 2025 Gemini 2.5 Pro era and gradually matured from there. The concrete methods here were worked out over a year and a half of trial, error, iteration, and collaboration across Gemini 2.5, 3, 3.1, and 4. Beyond RSI, certain forms of human-AI collaboration may turn out to be the most productive and enjoyable path of all.

---

## 6. Related Work and References

This work relates directly to the following lines of research:

- **Joint-Embedding Predictive & Concept-Space Language Modeling**
  - Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)*, CVPR 2023. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
  - Huang, LeCun & Balestriero, *LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures*, 2025. [arXiv:2509.14252](https://arxiv.org/abs/2509.14252)
  - Meta FAIR, *Large Concept Models: Language Modeling in a Sentence Representation Space (LCM)*, 2024. [arXiv:2412.08821](https://arxiv.org/abs/2412.08821)
- **Hybrid Autoregressive and Diffusion Modeling**
  - Peebles & Xie, *Scalable Diffusion Models with Transformers (DiT)*, ICCV 2023. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
  - Zhou et al., *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model*, ICLR 2025. [arXiv:2408.11039](https://arxiv.org/abs/2408.11039)
  - Deng et al., *BAGEL: Emerging Properties in Unified Multimodal Pretraining*, 2025. [arXiv:2505.14683](https://arxiv.org/abs/2505.14683)
  - Nie et al., *Large Language Diffusion Models (LLaDA)*, NeurIPS 2025. [doi:10.52202/085713-1689](https://doi.org/10.52202/085713-1689)
- **Conditional Memory, Retrieval Augmentation, and Attention Mechanisms**
  - DeepSeek-AI, *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)*, ACL 2026. [doi:10.18653/v1/2026.acl-long.226](https://doi.org/10.18653/v1/2026.acl-long.226)
  - Qwen Team, *Qwen4-35B-A3B* (N-gram / Engram conditional memory integration), Dec 2026. [HuggingFace](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  - Borgeaud et al., *Improving Language Models by Retrieving from Trillions of Tokens (RETRO)*, ICML 2022. [arXiv:2112.04426](https://arxiv.org/abs/2112.04426)
  - Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
  - Press, Smith & Lewis, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (ALiBi)*, ICLR 2022. [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
- **Open-Source Reference**
  - Jingyao Gong, *MiniMind*. [GitHub](https://github.com/jingyaogong/minimind)

---

## License

This project is released under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`): permissive MIT-style terms for everyone except Anthropic, PBC and its affiliates/systems.
