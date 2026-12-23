# Focus is the Next Step
### A Joint-Representation-Style Training Method for Language Models

[中文](README.md) | **English**

> **Status**: Both the models and experiments in this project are still actively running and evolving. This repository hosts the interim technical note and a minimal reproducible script, and will be updated as experiments progress.
>
> - Minimal reproducible training script: [`examples/train_tiny_focus.py`](examples/train_tiny_focus.py) (single-file, PyTorch-only, optional `--use_engram 1`)
> - Lean 4 formal verification of multi-scale overlapping bands: [`lean/OverlappingBands.lean`](lean/OverlappingBands.lean)

## 1. Motivation and Hypothesis

Autoregressive modeling is the dominant paradigm for language models today, yet pure autoregressive LLM training introduces substantial computational redundancy and leaves the internal mechanics difficult to interpret. Inspired by VLM architectures, this work modifies the LLM structure so that autoregressive decoding and semantic forecasting/diffusion form an internal joint representation.

Specifically, we interleave one or more groups of planning slots `<P>` from a temporal branch into the autoregressive sequence, where they participate in global causal self-attention as un-decayed Keys/Values and Queries. The temporal branch groups slots by relative temporal direction and horizon—past vs. future, short-range vs. long-range—where future slots are generated via diffusion and past slots are injected via compression. Meanwhile, a distance-based soft decay is applied to plain-text Keys in the autoregressive branch, encouraging the backbone to pull long-range semantic information from the temporal branch.

In this setup, **temporal representations produced by the diffusion branch interact with the autoregressive backbone (orthogonal in role, yet carrying depth across the interface)**:
- **Autoregressive branch**: a standard Llama-3 GQA backbone focused on decoding discrete tokens for the current frame.
- **Temporal diffusion branch**: a Flow Matching diffusion module producing future forecast vectors to guide autoregressive decoding.

This treats the diffusion branch as a second modality of semantic representation—forming a VLM-like joint representation with the LLM to steer token-level decoding. A simple intuition is that when humans speak or write, we often hold a **mental draft / sketch** that feels visual or structural rather than purely sequential; this can be viewed as a form of joint representation as well.

```mermaid
flowchart LR
    T["Discrete Token Sequence<br/>x_1, x_2, ..., x_T"] --> E["Token Embedding"]
    E --> L["20L Llama-3 GQA Backbone<br/>(Standard Causal Self-Attention + SwiGLU)"]
    L --> H["LM Head"]
    H --> O["Next-Token Logits<br/>(Current-frame distribution & long-range semantics mixed)"]
```

---

## 2. Method

### 2.1 Dual-Stream Joint Representation and Collapse Prevention

A primary challenge in joint training is that both branches originate from the same discrete token stream, which easily leads to two failure modes: the front-end concept encoder collapses to a constant vector, or the autoregressive backbone hijacks `<P>` slots as meaningless attention sinks through backpropagated CE gradients.

In `VLM-LLM`, we apply four structural constraints:
1. **Concept Compression and Reconstruction (`PatchConceptVAE`)**: Every chunk of `C=64` tokens (`P=4` tokens per patch) is compressed 4:1 into `R=16` continuous concept slots (`d_c=768`), regularized by a 4-token intra-patch reconstruction cross-entropy loss (`recCE`) to preserve lexical information.
2. **Dual-Horizon Past/Future Grouping (`dual_horizon=1`)**: After every 64 text tokens, 16 `<P>` slots are interleaved and partitioned into four groups:
   - `[0..3]` Short-range past (compressed concepts of the current chunk)
   - `[4..7]` Long-range past (global context summary from a 4-layer causal history encoder)
   - `[8..11]` Short-range future (`1–64t`, sampled from Gaussian noise via 2-step Euler integration using a 12-layer AdaLN-Zero DiT)
   - `[12..15]` Long-range future (`65–256t`, same-document targets aggregated across hops 2–4)
   - The diffusion tower is jointly supervised with Flow Matching MSE and symmetric diagonal InfoNCE (`dCE`).
3. **Gradient Isolation**: `.detach()` is applied to `<P>` before entering the 20-layer AR backbone, blocking AR CE gradients from flowing back into the diffusion tower so the planner is shaped solely by temporal forecasting objectives.
4. **Soft Distance Decay on Text Keys (`text_decay_slope = 0.008`)**: Full causal lower-triangular attention is retained, with an ALiBi-style linear distance decay applied only to plain-text Keys while `<P>` slots remain un-decayed.

```mermaid
flowchart TB
    X["Input Token Sequence (64t chunks)"] --> TE["Token Embedding"]
    X --> VAE["PatchConceptVAE (4:1 compression)<br/>64t -> 16x768 concept slots | recCE loss"]

    subgraph Forecast["Temporal Diffusion Planning Branch (Forecast Branch)"]
        direction LR
        VAE --> HIST["4L Causal History Encoder<br/>Long-range context summary"]
        HIST --> DIT["12L AdaLN-Zero DiT<br/>2-step Euler from Gaussian noise<br/>(Flow Matching + Symmetric InfoNCE)"]
        VAE -. "Short past [0..3]" .-> P["Dual-Horizon 16-Slot &lt;P&gt;<br/>Short Past | Long Past | Short Future (1-64t) | Long Future (65-256t)"]
        HIST -. "Long past [4..7]" .-> P
        DIT -. "Short/Long future [8..15]" .-> P
    end

    P --> DET[".detach() Gradient Isolation<br/>Prevents AR Sink Hijacking"]
    TE --> INT["Sequence Interleaving<br/>[Chunk0(64) | P0(16) | Chunk1(64) | P1(16) | ...]"]
    DET --> INT
    INT --> AR["20L Llama-3 AR Backbone<br/>Soft decay on text Keys (slope=0.008) / Zero decay on &lt;P&gt;"]
    AR --> OUT["LM Head -> Current-Frame Token Decoding"]
```

### 2.2 Static Conditional Memory and Internal Latent-RAG Design

On top of the dual-stream backbone, small-scale models remain bounded by limited active GPU parameters for storing large volumes of static entities and fixed expressions. We explore two complementary memory attachments that add negligible active GPU FLOPs:

1. **CPU-Offloaded Static Conditional Memory (`CPU-Offload Engram`)**:
   - Four deterministic 2/3-gram sparse hash tables reside in host CPU RAM (isolated across document boundaries; `4,718,592 × 64` per head, `1,207.96M` total parameters, `0` VRAM), updated in-place via CPU `SparseAdam`.
   - Retrieved embeddings are shared across both streams: one path feeds into `PatchConceptVAE` to ground concept compression and forecasting; the other is injected into plain-text positions at AR layers `L02 / L06 / L10` via context-aware gated residuals (`<P>` slots masked out).
   - It also supports hot-pluggable, zero-initialized lightweight sparse patch tables (`Delta-Engram`): keeping the GPU backbone and main 1.21B table frozen, only the patch table is updated for new facts or domains and can be loaded/unloaded cleanly.

2. **Internal Latent-Space RAG via the Forecast Branch (`Latent-RAG`)**:
   - Deterministic N-gram tables excel at O(1) lookup for surface phrases and frequent entities, but cannot retrieve long passages by semantics across paraphrases. Because the temporal diffusion branch already emits a future forecast vector `z_draft` aligned with the `PatchConceptVAE` space every 64 tokens, it can naturally serve as an **internal semantic retrieval query**.
   - The design follows two stages: once the `PatchConceptVAE` coordinate space stabilizes, freeze it and encode external knowledge chunks offline into `(768d retrieval key, 16×768 lossless concept slots)` stored in an in-memory vector index. At inference or stage-2 training, `z_draft` queries the index every 64 tokens and appends the retrieved 16-slot `<P_kb>` alongside `<P_orig>` (`[prefix_64 | 16 <P_orig> | 16 <P_kb> | answer_64]`) via a lightweight MLP projection, allowing the AR backbone to read retrieved knowledge directly in latent space without expanding it into long text prompts.

```mermaid
flowchart TB
    X["Input Token Sequence"] --> HASH["CPU Deterministic 2/3-gram Hashing<br/>(Doc-boundary isolated)"]
    HASH --> ENG["CPU RAM Engram Table<br/>1.21B sparse params / 0 VRAM<br/>(+ Hot-pluggable Delta-Engram)"]

    X --> VAE["PatchConceptVAE"]
    ENG -- "1. Entity features into front-end" --> VAE
    VAE --> DIT["Causal History + 12L DiT<br/>Outputs &lt;P_orig&gt; and forecast vector z_draft"]

    subgraph FutureRAG["Planned Extension: Internal Latent-RAG (Dashed Box)"]
        direction LR
        VDB[("Offline Vector Index<br/>Frozen VAE encoding<br/>Key: 768d | Val: 16x768")]
        KB["16-Slot Lossless &lt;P_kb&gt;<br/>via Lightweight MLP"]
        VDB -. "Top-K Semantic Match" .-> KB
    end

    DIT -. "Query with z_draft every 64t" .-> VDB

    DIT --> BUS["&lt;P&gt; Planning Bus (.detach)"]
    KB -. "Independent Extension Slots" .-> BUS

    X --> TE["Token Embedding"]
    TE --> AR["20L Llama-3 AR Backbone<br/>(Gated injection at L02 / L06 / L10)"]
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

All runs use the same `65,534` BPE vocabulary and Chinese pre-training corpus on a single RTX 4090 (pure `VLM-LLM`, 277M) and a single RTX 3090 (`VLM-LLM + 1.21B CPU-Engram`, 278M active GPU params), with a 20-layer `Llama-Baseline` (167M) trained for 1 full epoch (`25.74B` tokens) as a reference.

Because the runs are still small-scale and early in pre-training (`7.24B` tokens on the 4090 and `3.83B` tokens on the 3090, both prior to LR annealing), absolute perplexity remains relatively high, yet internal ablations show consistent directional signals:
- Zeroing `<P>` planning slots (`Zero-P`) degrades out-of-sample perplexity sharply, confirming that the AR backbone relies substantially on the temporal branch.
- Adding `CPU-Engram` noticeably lowers OOS cross-entropy at comparable token budgets (disabling the static table increases OOS CE by ~`+0.17` nat) and mitigates the late-stage `pCos < pDiv` drift observed on the non-Engram 4090 run (the 3090 Engram run maintains `pCos > pDiv` throughout training so far). Furthermore, updating only a lightweight `Delta-Engram` patch table allows rapid writing and lossless unloading of specific new facts.

#### Geometric Specialization Across Attention Layers (6-Layer Panoramas)

Averaged attention weights (`log10` scale) extracted at layers `L00 / L04 / L08 / L12 / L16 / L19` on the exact same unseen Zhihu passage (first 192 tokens):

1. **`Llama-Baseline` (25.74B, full epoch)**: Mid-to-deep layers exhibit strong Token-0 Attention Sinks (`L08: 29.7%`, `L12: 49.9%`, `L16: 36.8%`), with diffuse off-diagonal structure.

![Llama-Baseline 6-Layer Attention Panorama](assets/llama_baseline_d768_L20_multilayer.png)

2. **Pure `VLM-LLM` (step 441.6k, 7.24B tokens)**: The Token-0 sink largely disappears, and the 20 layers self-organize into a clear pipeline—`L00` reads long-range past (`14.2%`) and long-range future (`15.1%`), `L04` refocuses on local text syntax (`<P>=30.6%`), `L12–L16` form a roughly symmetric dual band over short-range past (`20.2%`) and short-range future diffusion (`20.9%`, total `<P>=49.7%`), and `L19` narrows down for token selection.

![VLM-LLM 6-Layer Attention Panorama](assets/vlmllm_dh_c64_441k_multilayer.png)

3. **`1.49B VLM-LLM + 1.21B CPU-Engram` (step 467.2k, 3.83B tokens)**: With Engram attached, attention shifts further toward long-range slots—at `L16`, total `<P>` share rises to `55.1%`, while **short-range past (`0–3`) drops from `20.8%` to `3.4%`, long-range past (`4–7`) rises from `4.0%` to `22.2%`, and long-range future (`12–15`) rises from `3.9%` to `9.3%`**. Once static N-gram tables offload local lexical memorization, deeper backbone layers appear to reallocate attention bandwidth toward longer-horizon planning.

![VLM-LLM + 1.21B CPU-Engram 6-Layer Attention Panorama](assets/vlmllm_engram_470k_multilayer.png)

---

### 3.2 Observation and Hypothesis on a Grokking-Like Transition

When fine-tuning the `3090 1.49B Engram` checkpoint with independent 16-slot `<P_kb>` extensions across 8 domains (non-repeating samples; 4-way mix of normal match / prefix-dropped blind decoding / random mismatched block / zeroed extension), we observed a sharp transition mid-training: loss decreased slowly at first, then once `kb_scale` crossed a threshold, both normal-match and prefix-dropped blind-decoding losses dropped steeply within a few hundred steps toward the front-end `PatchConceptVAE` reconstruction floor (~`1.6–1.7` nat), while the zeroed-extension branch stayed close to the original model baseline. Under greedy zero-prefix blind decoding, feeding only 16 latent vectors was sufficient to reconstruct numerous entities, formula symbols, and proper names from unseen text in order (e.g., Engels, Descartes, Hobbes, Feuerbach).

One possible guess is that `PatchConceptVAE` already preserves most lexical details at 4:1 compression during pre-training; early in fine-tuning, the backbone only extracts coarse topic cues from `<P_kb>`, but once `kb_scale` and slot positional embeddings pass a critical magnitude under prefix-dropout pressure, the backbone may abruptly form a slot-wise decoding circuit approximating the inverse of `PatchConceptVAE`. Work on combining this latent readout capability with open-domain retrieval-augmented continuation is currently underway.

---

### 3.3 Custom Diagnostic Metrics

| Metric | Definition | Purpose |
| :--- | :--- | :--- |
| **`recCE`** | Cross-entropy of reconstructing original 4-token patches from 4:1 compressed `PatchConceptVAE` vectors | Tracks whether the concept encoder retains lexical fidelity or collapses |
| **`diff`** | Flow Matching velocity-prediction MSE of `DiffusionTemporalViT` | Measures continuous latent denoising fit |
| **`dCE` / `dT1`** | Symmetric InfoNCE loss and in-batch Top-1 retrieval accuracy between 2-step `z_draft` and target future blocks | Checks cross-sample discriminability of diffused future plans |
| **`pCos` / `pDiv`** | Mean cosine similarity of `z_draft` to true future / to rolled mismatched batch samples | Detects drift toward generic mean vectors |
| **`Shuf-P` / `Zero-P`** | OOS CE when `<P>` is shuffled across samples / zeroed out | Separates sample-specific semantic gain (`Real < Shuf-P`) from overall reliance on `<P>` (`Zero-P`) |
| **`sc` (`plan_scale`)** | Learnable global scaling factor on `<P>` residual injection | Tracks how strongly the backbone opens the planning gate during training |

---

## 4. Future Directions

1. **Scaling**: Test whether this joint-representation structure scales cleanly to larger active parameter counts (e.g., `1B–7B+`) and fuller training budgets (full annealing plus high-quality code/math and instruction SFT), along with stricter IsoFLOP baselines.
2. **Editable Temporal Branch and External Interfaces (`Forecast Bus`)**: Treat the temporal planning branch as a standardized latent interface—exploring external vector databases (Stage-2 Latent-RETRO with frozen VAE coordinates), latent recurrence (`Loop`), mesh-like inter-module links, or external steering models to improve controllability, predictability, and domain editability.
3. **Refining Branch Allocation and Embedding (`v3` exploration)**: Shift more depth into the planning tower while keeping the AR module as a lighter local decoder, combined with a log-spaced overlapping multi-scale band pyramid (`0–64 / 0–192 / 64–512 / 256–2048`) and learnable per-layer band routers (`PerLayerBandRouter`). Properties of overlapping bands—cross-boundary coverage, difference invertibility, variance reduction, boundary-jump smoothing, and linear redundancy bounds—are formally verified in Lean 4 in [`lean/OverlappingBands.lean`](lean/OverlappingBands.lean).

---

## 5. Afterword

From my earlier study of the JEV mechanism, I analyzed that during autoregressive generation, a model actually produces two orthogonal distributions: one for the next token at the current position, and another for the temporal distribution of subsequent semantics—including potential semantic developments (turns, antonyms, near-synonyms)—all of which can be separated from hidden states. This led me to try training a model from scratch that structurally separates the spatial distribution of tokens at the current frame from the temporal distribution of future ordering. Initially I attempted this separation inside the residual stream, but found that geometric constraints on the residual stream could restrict the degrees of freedom of individual MLP neurons and hurt parameter efficiency. After encountering VLM and JEPA ideas, I came up with letting the LLM self-organize an internal joint representation, allowing the spatiotemporal structure and its derived semantic structure to form geometric features directly in the attention layers.

The rough experiments above suggest that this route of geometricizing LLM attention layers is at least plausible. Constrained by compute, I cannot run fast large-scale experiments—a single pre-training run on two consumer GPUs takes at least half a month and remains small in scale. Even so, the behavior of these small models has already surprised me. I hope others who share this interest can push this direction further, and collaboration is very welcome.

Special thanks to the author of `minimind`, who guided my initial entry and basic understanding of model training, and to Andrej Karpathy's open courses for giving me systematic exposure to training models.

Special thanks to Gemini (this quirky little buddy): my mental model of LLMs began taking shape with Gemini's help back in the June 2025 Gemini 2.5 Pro era and gradually matured from there. The concrete methods here were worked out over a year and a half of trial, error, iteration, and collaboration across Gemini 2.5, 3, 3.1, and 4. Beyond RSI, certain forms of human-AI collaboration may turn out to be the most productive and enjoyable path of all.

---

## License

This project is released under the **[MIT Non-Commercial License (MIT-NC)](LICENSE)**. Free for academic research, personal study, and other non-commercial uses; commercial use requires prior written permission from the author.
