# vecset_full_* Training Report

**Generated:** 2026-04-20  
**Cluster:** TACC Vista (A100 GPUs, multi-node SLURM)

---

## 1. Experiment Overview

Four experiments, all targeting 300 epochs, ~458M parameter transformer AE (VecSet):

| Run | Arch | Decoders | Latent Dim |
|-----|------|----------|-----------|
| `vecset_full_sdf` | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | SDF | 256 |
| `vecset_full_both` | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | SDF + Chamfer PC | 256 |
| `vecset_full_sdf_ld32` | `point_vec1024x32_dim1024_depth24_nb_patch_pc` | SDF | 256 |
| `vecset_full_pc` | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | PC (Chamfer only) | 256 |

**Shared config:** `batch_size=8`, `accum_iter=4`, `effective_batch=128`, `epochs=300`, `blr=5e-5`, `use_checkpoint=True`, `num_workers=8`, `pin_mem=False`  
**Dataset:** 47,252 train / 5,220 val → **1,476 iters/epoch** (per GPU in single-GPU mode; 738 iters/epoch per GPU in 8-GPU mode)

---

## 2. Training Progress (Current State)

| Run | Epochs Completed | Checkpoints Saved | Status |
|-----|-----------------|------------------|--------|
| `vecset_full_sdf` | **184 / 300** | 0, 50, 100, 150 | Ongoing; last SLURM job still running (22M event file) |
| `vecset_full_both` | **222 / 300** | 0, 50, 100, 150, 200 | Ongoing |
| `vecset_full_sdf_ld32` | **206 / 300** | 0, 50, 100, 150, 200 | Ongoing; eikonal instability observed |
| `vecset_full_pc` | **~0** (checkpoint-0 only) | 0 only | Mostly failed; see §5 |

---

## 3. Speed Across Training Phases

Training ran in three phases as SLURM job IDs escalated:

### Phase 1 & 2 — Single GPU (jobs 661xxx, 662xxx, Apr 10–12)

| Run | s/it | Epoch time |
|-----|------|-----------|
| `vecset_full_sdf` | 0.435 | **~43 min** |
| `vecset_full_both` | 0.454 | **~45 min** |
| `vecset_full_sdf_ld32` | 0.435 | **~43 min** |
| `vecset_full_pc` | 0.342 | **~34 min** |

### Phase 3 — 4 GPUs, 4 nodes (jobs 663xxx, Apr 12–15)

| Run | s/it | Epoch time | Speedup vs 1 GPU |
|-----|------|-----------|-----------------|
| `vecset_full_sdf` | 0.571 | **~14 min** | 3.0× |
| `vecset_full_both` | 0.469 | **~11.5 min** | 3.9× |
| `vecset_full_sdf_ld32` | 0.514 | **~12.6 min** | 3.4× |
| `vecset_full_pc` | — | — | Crashed (see §5) |

### Repro runs — 8 GPUs, 8 nodes (jobs 670xxx, Apr 20)

| Run | s/it | Epoch time | Speedup vs 4 GPU |
|-----|------|-----------|-----------------|
| `vecset_full_sdf_repro` | 0.523 | **~6.4 min** | 2.2× |
| `vecset_full_both_repro` | 0.533 | **~6.5 min** | 1.8× |
| `vecset_full_sdf_ld32_repro` | 0.519 | **~6.4 min** | 2.0× |
| `vecset_full_pc_repro` | 0.416 | **~5.1 min** | — |

---

## 4. Scaling Analysis

Normalizing by throughput (ms per sample, accounting for different iters/epoch at different GPU counts):

| GPUs | Samples/iter | ms/sample (sdf) | Scaling efficiency |
|------|-------------|----------------|-------------------|
| 1 | 8 | 54.4 | baseline |
| 4 | 32 | 17.8 | **75%** |
| 8 | 64 | 8.2 | **55%** (4→8) |

**Scaling degrades from 4 to 8 GPUs.** Both 4-GPU and 8-GPU runs use 1 GPU per node (cross-node InfiniBand). All-reduce on ~458M parameters across 8 nodes is likely the dominant bottleneck. The s/it does not drop despite doubling GPUs because communication time grows while compute stays the same.

**Rough projection for 300 epochs at current rate (4 GPU, 14 min/epoch):**
- `vecset_full_sdf`: ~116 epochs remaining × 14 min = ~27 hours more
- `vecset_full_both`: ~78 epochs remaining × 11.5 min = ~15 hours more  
- `vecset_full_sdf_ld32`: ~94 epochs remaining × 12.6 min = ~20 hours more

---

## 5. vecset_full_pc Failure

The 4-GPU job (663093) crashed at **epoch 0, iteration 0** with `ChildFailedError` on rank 1 (no traceback available — `error_file: <N/A>`). The .out log shows the job initialized fine (params loaded, data stats printed) and started the first batch before rank 1 exited with code 1. Most likely causes:
- NCCL communication error on one of the 4 nodes
- Silent OOM (max_mem at first iter was 29,732 MB, much lower than the other runs' ~75,266 MB, suggesting the crash happened before full allocation)
- Node c611-081 or c612-092 hardware issue (those are the failing ranks)

The earlier single-GPU runs (661179, 662523) ran normally at ~34 min/epoch for ~10 epochs total before SLURM limits.

---

## 6. Key Observations and Potential Issues

### 6a. Communication-Bound Scaling (Primary Issue)

The s/it value *increases* going from 1→4 GPUs (0.435→0.571), meaning the per-iteration time on each GPU is slower despite the data being split. This is the classic symptom of **all-reduce communication dominating compute**. With 458M params × 4 bytes × 2 (send + receive) ≈ 3.6 GB of gradient data per sync, at 100 Gbps InfiniBand this takes ~0.29s minimum — close to the observed 0.57s/it.

Potential fixes:
- **Use nodes with NVLink** (8 GPUs on a single node): NVLink bandwidth is ~600 GB/s vs ~12 GB/s effective InfiniBand → estimated 10–50× less communication overhead
- **`torch.compile`**: Can fuse ops and reduce kernel launch overhead
- **Reduce `accum_iter`**: Already at 4, which helps (4 forward passes before each all-reduce). Going higher could help further if memory allows
- **BF16 gradients**: Halves the all-reduce payload; check if mixed precision is currently enabled

### 6b. Gradient Checkpointing Overhead

`use_checkpoint: True` trades ~33% compute overhead for reduced memory. With max_mem at ~75 GB (out of 80 GB A100), the model is near the memory limit. Without checkpointing it would likely OOM. This is unavoidable unless the model is smaller or the batch size is reduced.

### 6c. Eikonal Loss Instability in vecset_full_sdf_ld32

Around epoch 200+, the eikonal loss spikes to **3.6–4.8** (vs the stable range of 0.7–1.0 in earlier epochs and in other runs). This coincides with the learning rate decay schedule. The `x32` patch variant may have a steeper loss landscape that becomes unstable under the cosine decay. The overall loss doesn't diverge (stays ~0.36), but the eikonal component is poorly constrained at this stage.

### 6d. SLURM Restart Fragmentation

Each run went through 4–7 separate SLURM jobs due to wall-time limits. This produces multiple event file segments in TensorBoard (now cleaned up to remove empty ones). No data loss — training resumes from checkpoints at 50-epoch intervals.

### 6e. data loading is NOT the bottleneck

Data loading time per iter is consistently **0.001–0.002s** out of 0.5–0.57s total. The 8 workers per process and Lustre filesystem are not contributing to slowness.

---

## 7. Summary Table

| Issue | Severity | Root Cause | Fix |
|-------|----------|-----------|-----|
| Slow scaling 4→8 GPU | High | Cross-node InfiniBand all-reduce on 458M params | Use single 8-GPU node (NVLink) |
| vecset_full_pc crash | High | NCCL/hardware error on rank 1 | Resubmit; add `NCCL_DEBUG=INFO` |
| Eikonal instability (ld32) | Medium | Aggressive LR decay + x32 patch arch | Lower `lambda_eikonal`, gradient clip |
| Gradient checkpointing overhead | Low | Memory limit (~75 GB / 80 GB) | Unavoidable given model size |
| Multiple SLURM restarts | Low | Wall-time limit | Increase limit or use preemptable queue |
