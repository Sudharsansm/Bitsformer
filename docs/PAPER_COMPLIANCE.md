# Bitsformer 0.1.0 against "A Byte from Everything"

**Short answer.** The text models follow the paper's architecture. The other model types do **not** follow it
end to end: they reuse its global model only. The paper defers images, audio and video (section 1.3) and
claims nothing about them. Some paper items are not built (listed at the end). This audit was done by the
authoring assistant reading the code against the paper; it is not an independent review.

## Which models are the paper's architecture

`bf.architecture_report(model)` computes this for any model.

| level | model types | patcher 3.2 | local encoder 3.3 | global model 3.4 | local decoder 3.5 | source encoder 3.7 |
|---|---|---|---|---|---|---|
| paper decoder | `causal-lm` | yes | yes | yes | yes | |
| paper encoder-decoder | `seq2seq-lm` | yes | yes | yes | yes | yes |
| byte encoder (paper's byte input, new outputs) | `encoder`, masked LM, sequence / token classification, question answering, multiple choice, embeddings, text-to-speech | yes | yes | yes | | yes |
| shared core only | image / video / audio classification, segmentation, detection, image / video / speech to text, vision chat, time series, tabular, decision, composed | not all | not all | yes | text outputs only | composed text input only |
| not Bitsformer | dense byte and subword baselines (paper Table 3) | | | | | |

Section 7 names the intended route for other kinds of data: "modality-specific front ends producing typed
latents for a shared global model". `bf.build_model` has that shape (encoder, learned modality tag, shared
layers, head). The paper says each needs its own objectives and evidence, and none exists yet.

`bf.ByteBitsformer` (see BYTE_NATIVE.md) writes images, video, audio, series and tables as bytes and uses the
first two rows above (paper decoder, byte encoder), so those inputs do go through the paper's architecture. It
suits small signals only and has no real-data evidence.

`bf.Bitsformer(task)`, the easy front door, adds no architecture: it builds the models above. For text it
runs stage 1 for you (200 patcher steps, then a threshold aimed at 3 bytes per patch). In one toy run,
reversing digits, adaptive patches lost detail (0.74 right) where fixed 1-byte patches did not (1.00). This
bears on RQ1 and the "lossy patch compression" risk, but one run on made-up data settles nothing.

## Section by section

| paper | status | where | notes |
|---|---|---|---|
| 1.1 softmax attention in every layer | followed | `attention/` | no attention replacement |
| 3.2 causal patcher, entropy or surprisal, length limits, forced boundaries | followed | `patch/` | entropy is the default cut rule |
| 3.3 local encoder, query pooling, length embedding, m latents, n-grams | followed | `encoder/byte.py` | |
| 3.4 pre-norm, gated SiLU, RoPE, local window w, global every G and last | followed | `core/backbone.py` | |
| 3.4 GQA and MLA, local layers cache w patches | followed | `attention/`, `memory/cache.py` | MLA is a simplified form |
| 3.5 local decoder, next-byte loss, one global step per patch | followed | `decoder/byte.py`, `core/model.py` | see choices |
| 3.6 three memory tiers | followed | `memory/` | see choices and limits |
| 3.7 bidirectional source encoder, cross-attention | followed | `encoder/source.py` | compressed memory over long sources not built |
| 3.8 8-bit KV cache, speculative decoding, multi-byte heads | followed | `memory/`, `inference/` | |
| 3.9 Table 1 sizes | followed | `core/presets.py` | one value chosen where the table gives a range |
| 3.9 run records | followed | `training/runinfo.py` | cache memory is arithmetic; peak memory is the whole process |
| 4 cost accounting | followed | `evaluation/cost.py` | reproduces the 54x illustration |
| 5.1 split by document, deduplication, manifest | followed | `training/data.py` | licence and language mix are yours to supply |
| 5.2 stages 1 to 3 | followed | `training/trainer.py` | `bf.load(folder, memory_mode="tiered")` starts stage 3 memory |
| 5.2 stage 4 distillation, preference tuning | partly | `training/` | the safety evaluation the paper requires first is not built |
| 5.3 AdamW, schedule, bf16, clipping, label smoothing, retrieval loss | followed | `training/trainer.py` | patch-length regulariser not built |
| 6.1 BPB, retrieval, copy, robustness, efficiency | partly | `evaluation/` | no few-shot, distribution-shift or energy measurement |
| 6.1 / Table 3 baselines | partly | | dense byte (also matched parameters), subword, fixed patch, all-global. **No BLT, no MambaByte.** "Fixed patch" is Bitsformer with fixed cuts, not MegaByte itself |
| 6.2 Table 4, A0 to A11 | followed | `evaluation/ablations.py` | stage-1 patcher and per-experiment tasks |
| 6.3 go / no-go gates | followed | `evaluation/gates.py` | you set the thresholds |
| Appendix B | partly | | tools exist; datasets, seeds and results are yours to publish |

## Choices where the paper is silent

* The local decoder's own attention looks back a fixed byte window (`decoder_window`) across patch edges. It
  therefore carries some context past the global model. Keep this in mind in comparisons.
* The decoder reads the global output once, before its layers.
* In the encoder-decoder, cross-attention to the source sits in the global layers only.
* With one latent per patch, that cross-attention is a projection.
* A surprisal cut is only known one byte later, so it runs one byte behind.
* The tiered exact window holds between R and R+c-1 patches; the retrieval loss compares tiered with full
  attention outputs.
* The 8-bit cache applies while writing; reading a whole sequence uses full precision.

## Not in the paper (additions)

Task heads, the byte encoder's extra both-direction byte layers, mixture of experts, LoRA, int8 weights,
DPO, chat format, beam search, every non-text model type, composed models, the `1t` size, deployment tools.
Mixture of experts replaces the gated feed-forward layer, so leave `num_experts=0` for paper experiments.

## Not built

BLT and MambaByte baselines; patch-length regulariser; safety evaluation; few-shot, reasoning,
distribution-shift and energy measurements; length bucketing (padding waste is only reported); compressed
memory over sources; tiered memory with MLA, the 8-bit cache or the encoder-decoder; a tiered training path
that avoids O(T²) memory.
