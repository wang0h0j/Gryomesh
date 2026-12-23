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

#### Geometric Specialization Across Attention Layers (6-Layer Panoramas)

Averaged attention weights (`log10` scale) extracted at layers `L00 / L04 / L08 / L12 / L16 / L19` on the exact same unseen Zhihu passage (first 192 tokens):

1. **`Llama-Baseline` (25.74B, full epoch)**: Mid-to-deep layers exhibit strong Token-0 Attention Sinks (`L08: 29.7%`, `L12: 49.9%`, `L16: 36.8%`), with diffuse off-diagonal structure.

![Llama-Baseline 6-Layer Attention Panorama](assets/llama_baseline_d768_L20_multilayer.png)

2. **`Focus` (step 441.6k, 7.24B tokens)**: The Token-0 sink largely disappears, and the 20 layers self-organize into a clear pipeline—`L00` reads long-range past (`14.2%`) and long-range future (`15.1%`), `L04` refocuses on local text syntax (`<P>=30.6%`), `L12–L16` form a roughly symmetric dual band over short-range past (`20.2%`) and short-range future diffusion (`20.9%`, total `<P>=49.7%`), and `L19` narrows down for token selection.

![Focus 6-Layer Attention Panorama](assets/vlmllm_dh_c64_441k_multilayer.png)

3. **`Focus + Engram` (step 467.2k, 3.83B tokens)**: With Engram attached, attention shifts further toward long-range slots—at `L16`, total `<P>` share rises to `55.1%`, while **short-range past (`0–3`) drops from `20.8%` to `3.4%`, long-range past (`4–7`) rises from `4.0%` to `22.2%`, and long-range future (`12–15`) rises from `3.9%` to `9.3%`**. Once static N-gram tables offload local lexical memorization, deeper backbone layers appear to reallocate attention bandwidth toward longer-horizon planning.

![Focus + Engram 6-Layer Attention Panorama](assets/vlmllm_engram_470k_multilayer.png)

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

## License

This project is released under the **[MIT Non-Commercial License (MIT-NC)](LICENSE)**. Free for academic research, personal study, and other non-commercial uses; commercial use requires prior written permission from the author.
