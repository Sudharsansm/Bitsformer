# Glossary

| Word | Plain meaning | Setting |
|---|---|---|
| byte | one raw unit of text; an English letter is 1, a Tamil letter 3 | |
| patch | a short run of neighbouring bytes treated as one position | |
| patcher | small model that decides where patches end | `patcher_hidden_size` |
| entropy | how unsure the patcher is about the next byte | `patcher_type="entropy"` |
| surprisal | how unexpected the byte just read was | `patcher_type="surprisal"` |
| threshold (tau) | level above which a patch is cut | `entropy_threshold` |
| patch size (rho) | average bytes per patch | `calibrate` |
| latent | the vector that summarises one patch | `latents_per_patch` |
| local encoder / decoder | small models going from bytes to latents and back | `local_hidden_size` |
| global model | the large attention stack over patches | `num_hidden_layers` |
| window (w) | patches a local layer can see | `attention_window` |
| global every G | one all-seeing layer per G layers; the last is always global | `global_every` |
| KV cache | stored memory of earlier positions while writing | |
| MHA / GQA / MLA | full / shared / compressed cache | `kv_mode` |
| tier 1, 2, 3 | exact recent patches, summaries, fetched-back exact chunks | `memory_*` |
| causal | never uses future bytes | |
| bits per byte | loss in bits; lower is better | |
| ablation A0-A11 | experiments changing one thing at a time | `bitsformer ablations` |
| speculative decoding | a cheap drafter guesses, the main model checks | `speculative_generate` |
