# B70 hardware validation plan

Start with the frozen workloads, predictions and ranked uncertainties from [PLAN.md](PLAN.md). Use a machine with an Intel Arc Pro B70 for device measurements. Prefer the lab's existing checkpoints and send compact results back to the offline profiler. No local weight download is needed for the offline sprint.

## 1. Check storage and hardware before staging anything

The Windows development machine had about 23.1 GiB free on C: and 84.3 GiB on E: on 2026-12-26, with 96 GiB of system RAM and an 8 GiB GTX 1070. Use it for metadata, simulation, report generation and replay. Recheck available space on the actual destination and temporary volumes before any transfer.

| Files for the pinned Qwen4 case | Approximate disk use |
| --- | ---: |
| XeBit4 target, six shards | 20.08 GiB |
| Target and INT8 lookup | 39.45 GiB |
| Target, INT8 lookup and BF16 DFlash-2 checkpoint | 40.19 GiB |
| Target, BF16 lookup and BF16 DFlash-2 checkpoint | 58.96 GiB |
| Target, both lookup variants and draft | 78.34 GiB |

These estimates use the [pinned file sizes](PLAN.md#2-reconstruct-the-model-from-metadata) and the BF16 lookup payload. Allow additional space for metadata, container overhead, temporary copies, conversions, builds and traces. C: cannot hold the reference set. E: could hold one complete set, but storing both variants leaves about 6 GiB before those costs.

- [ ] Inventory existing files and revisions on the selected host. Reuse matching files. Check table identity, draft revision and tokenizer explicitly.
- [ ] Estimate peak extra bytes per volume for missing files, concurrent staging, loader conversions, scratch and retained results. Include the system temporary directory and any download cache. Avoid duplicate copies. If space is short, use a host with the assets already present or split the captures.
- [ ] Check available host RAM, usable VRAM and negotiated links separately. For a mapped lookup table measure resident pages, page faults, storage reads and host-to-device copies. Record allocation peaks during loading and steady execution.
- [ ] Run a short capture first to estimate trace size and collection overhead. Limit detailed captures to the relevant phases, stream reductions and retain enough raw data to replay each claim.

## 2. Characterize one B70

Measure the largest sources of uncertainty first. Reuse a lab measurement when its device, instruction path, shape, precision and timing method match. Save a versioned profile with units, run conditions, raw samples, variation and scope of reuse.

- [ ] Measure launch, synchronization and transfer latency. Measure sustained reads, writes and mixed traffic for cache-resident and streaming working sets. Use counters where available to separate cache hits from DRAM transactions.
- [ ] Measure vector and XMX throughput using the actual projection and expert shapes. Include unpacking, conversions, reductions and partial tiles. Cover single-row decode, 8, 9, 16, 32 and 64 verification rows, and representative prefill chunks. Record occupancy, spills and scratch.
- [ ] Measure concurrent compute and memory traffic, host transfers and waits. Characterize overlap and contention by comparing isolated and concurrent work.
- [ ] Separate device characteristics from runtime overhead and host topology. Record device, clocks, power conditions, driver, compiler, runtime and build IDs. Retest affected entries when these change. Preserve the original prediction before recalculating with the new profile.

## 3. Validate the first real workload

- [ ] Verify the selected runtime can execute the exact control and reference formats. Use a compatible runtime for the dense control if needed. Record any unsupported case explicitly.
- [ ] Run the dense control, then single-slot Qwen4 without drafting, then the same Qwen4 target with DFlash-2. Start with 4,096 input and 128 output tokens, FP16 KV, greedy decoding, no prefix reuse and explicit INT8 lookup. Verify the actual settings from the run.
- [ ] Use identical inputs and stopping rules for each comparison. Separate cold loading, warm model with fresh prompts, and intentional prefix reuse. Preserve code, math and prose results individually.
- [ ] Measure unprofiled wall time first. Compare baseline and candidate in alternating order (A, B, B, A), repeat and report raw samples and variation. Collect device events and counters in separate matched runs. Record failures, incomplete requests and faults.
- [ ] Compare committed tokens against the unchanged target for every lossless case. Check logits or intermediate state where bit-exact results are claimed. Exercise rejection, rollback, early stopping and partial final steps. Test stacked changes together.
- [ ] Compare predicted and measured prefill, TTFT, decode, peak memory, routing, actual proposal lengths, acceptance and traffic. Preserve the original forecast alongside a replay conditioned on observed choices. Investigate any valid measurement above the claimed ceiling.
- [ ] Map kernel launches back to logical operations, including fused and split operations. Reconcile overlapping device time, host waits and unattributed time with wall time. Record coverage and unknown counters.

## 4. Test the highest-value changes

Use the offline ranking to choose the first experiment. For each candidate, change one factor, verify the actual dispatch and compare the full request against its baseline.

- [ ] **Expert traffic.** Compare route reuse, fusion and placement of intermediate buffers. Check cache misses, writes and rereads before attributing a slowdown to weight bandwidth.
- [ ] **Speculation.** Compare draft depths and runtime weight layouts. Measure proposals, accepted prefixes, rejected work, target verification rows and committed tokens per second. Track remaining context and peak scratch.
- [ ] **Concurrency.** Test 1, 2, 4 and 8 requests with explicit slot capacity. Compare independent and shared-prefix workloads separately. Report fresh work, aggregate throughput, per-user output, median and p95 TTFT and inter-token latency.
- [ ] **Long context.** Exercise the draft window, the 2,051 to 2,052 sparse transition and the longest predicted fit. Check allocated pages, KV growth and selected reads. Separate dense multi-slot runs from sparse single-slot runs.
- [ ] **Decision.** Keep a gain only when the end-to-end improvement is distinguishable from run variation and passes the declared quality, memory and latency criteria. Record failed and inconclusive trials with a specific condition for reopening them.

## 5. Expand when more hardware is available

- [ ] Measure [directional peer links and host staging][topology] at the relevant message sizes. Compare shared-link contention and overlap on two, four and six B70s where available.
- [ ] Validate replicas separately from tensor, pipeline and expert splits. Measure uneven expert loads, per-rank memory, replicated state, communication and synchronization. Compare against the corresponding offline placement.
- [ ] Test larger checkpoints, host or storage offload and another hardware family when their required assets and devices are available. Reuse the same workload and result formats.

**Complete** when each hardware comparison can be replayed from the workload, device profile, build, measurements and quality results. Recalculate the optimization ranking from accepted evidence. Keep the original prediction and validation cases separate from calibration data.

[topology]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/docs/pcie-topology-and-llm-inference.md#L83-L110
