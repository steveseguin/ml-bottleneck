# Checkpoint inventory

[Compare models](https://mlbottleneck.com/checkpoints.html) · [Machine-readable catalog](catalog.json) · [Six-card measurements](ep6.json)

The explorer starts with the tensor directories of individual GGUF releases. Select a format to transfer the checkpoint, device, precision, KV setting and context to the planner. For example, [Qwen4 UD-Q4_K_XL](https://mlbottleneck.com/?from=value&model=qwen4_35b_a3b&hardware=Intel+Arc+Pro+B70&quant=q4&format=UD-Q4_K_XL&lookup=ram&runtime=llama_cpp&kv=none&prompt=32640&output=128&batch=1#plan) has 24.708 GB of core tensors and a separate 11.520 GB lookup table. It needs enough host RAM and a runtime that can offload that table. The weights alone exceed 32 GB if everything stays on the card.

## December 28, 2026 UTC snapshot

The scan covers 439 planner presets, 1,629 community records and 198 distinct trending coding repositories. These sets overlap. It found 784 distinct complete Safetensors inventories across 8,631 shards and validated 37 GGUF variants across ten target models. Of the trending repositories, 81 had complete Safetensors inventories, 90 had GGUF listings and 40 mapped directly to planner presets. The scan resolved 1,865 of 1,887 source IDs to public revisions.

[GGUF file sizes](https://mlbottleneck.com/checkpoints.html?view=files) lists 5,066 downloads across 582 repositories, including 657 split downloads. Each row of [files.json](files.json) contains the repository, revision and a list of triples giving the first file path, total bytes and number of parts. The scanner filters common sidecar names and requires a contiguous, complete set of numbered parts. A listing alone cannot establish the contents or compatibility of the file.

Across the 37 verified formats, the median absolute percentage difference from published file lengths was 4.386% with generic precision families and 0.084% with header-based payload sizes. The 90th percentile moved from 14.406% to 0.314%. This checks byte accounting on the same files. It does not assess model speed or generalization to unseen checkpoints.

## Reading the numbers

- **Tensor payload** is the sum of stored bytes. File length adds metadata and padding. The file hashes in `profiles[].files` are LFS identifiers from the Hub. This scan never reads the weight payload to recompute them.
- **Active weight traffic** is an estimate for a cold, batch-one target pass. `packed` lists all routed experts, shared tensors and the output matrix in bytes. Scale the first by active experts divided by expert count. Count a tied output once. Count sparse lookup rows separately. Untied input embeddings, extra prediction layers and optional draft or vision files do not stream in full on every target token. These estimates do not measure physical DRAM transactions.
- **KV** comes from the planner's attention layout and context. The explorer reserves 128 tokens for generation within the requested context. It hides speed for plans that exceed memory or the model limit. The engine does not test whether a particular runtime can load a model.
- **Estimated throughput** uses the existing engine. A catalog entry or a successful header read is no evidence of a speedup. The separate B70 table shows measured unprofiled medians. The replay budgets in the download were reconstructed from observed schedules. Exclude those budgets from independent forecast scoring.
- **Provenance** comes from the named publisher and revision. A bare verified format selects the listed release for that preset. Other quantizers may use a different tensor mix under the same label. Importing a Hub file checks the checkpoint repository and file name. Do not infer a conversion's tensor sizes from its base or from a draft file.

## Coverage

Each scan combines planner presets, the community snapshot, selected conversion publishers and three Hugging Face text-generation queries. The queries take up to 80 results each by trending score for [code](https://huggingface.co/models?pipeline_tag=text-generation&other=code&sort=trending), [coding](https://huggingface.co/models?pipeline_tag=text-generation&other=coding&sort=trending) and [coder](https://huggingface.co/models?pipeline_tag=text-generation&search=coder&sort=trending). Ranks are per list at discovery time. Tags can be noisy. The sample does not rank coding ability.

`rows` records each repository once. `keys` links matching planner entries, `community` denotes community membership, and `ranks` records query positions. `canonical` preserves Hub redirects. A source can have several roles. The `source` field describes Safetensors coverage independently of the GGUF list.

| Source | What was available |
| --- | --- |
| headers | All eligible root model shards, validated offsets, shapes, types and file lengths |
| hub | Publisher or Hub tensor summary only |
| config | Public configuration without a verified tensor directory |
| listing | File listing only, including many GGUF repositories |
| unavailable | No public revision was resolved |

`unresolved` contains presets with no reliable repository mapping. Synthetic sizes and other modalities remain usable in the planner. An element count in a packed integer tensor is not necessarily a parameter count. New presets require a supported decoder config and a complete unpacked inventory that reconciles with the Hub parameter count. The scan keeps adapters, packed weights and unsupported layouts visible without guessing their architecture.

## Reproduce a review

Use Node 22+, Python 3.10+ and requests. Choose a temporary cache outside the checkout. These commands can take several Hub rate-limit windows. Run from the ML Bottleneck repository. The first three steps need the network. The remaining steps use local metadata.

```sh
cache="$(mktemp -d)"
python -B scripts/scan-checkpoints.py "$cache"
python -B scripts/header_inventory.py "$cache"
python -B scripts/gguf_ranges.py "$cache"
node scripts/build-checkpoint-catalog.mjs "$cache"
python -B scripts/test_checkpoint_ranges.py
npm test
node scripts/audit-checkpoints.mjs
npm run audit:gold
npm run test:playwright
```

Pass `--refresh` on the first command for fresh ranks and revisions. Completed directories and shards are reusable at the same revision. The scanner accepts exact HTTP 206 ranges only. It reads the Safetensors length prefix followed by the declared JSON header. For GGUF it walks typed metadata and tensor records, then runs the same directory reader as the offline profiler. It skips gated files and unsupported layouts. One read is bounded to 32 MiB and a GGUF directory to 64 MiB. The primary pass accepts up to 2,048 shards per model. The additional pass over community-only conversions accepts up to eight. A conversion without a verified profile never inherits the base checkpoint's sizes.

The [weekly workflow](../../.github/workflows/checkpoint-catalog.yml) produces review artifacts with read-only repository access. Review changes before publication. Missing presets or previously verified formats fail the build. Keep raw metadata, tokenizers and cache files outside Git. When new model aliases appear, use `npm run refresh:localmaxxing -- --catalog-only` to preserve the published calibration cases.

To refresh the lab data, regenerate [the validated EP6 export](https://github.com/steveseguin/b70-optimization-lab/tree/main/data/inference-results) and copy its `ep6/catalog.json` to `data/checkpoints/ep6.json`. Run the lab's `kernel-coverage/summarize.py` with the same cache and this catalog for a projection census.
