# NOTES.md — Engineering Decisions & Lessons Learned

Written for slightly technical humans who want to understand *why* Arocea is built the way it is and what tricky bugs we caught while building it.

---

## 1. Why a Sidecar Process Beat `cgo`

Ceraa already uses `cgo` for storage, so our first instinct was a shared `.so` library. We switched to a tiny Unix socket sidecar (`ceraa-embedd`) for two very practical reasons:

1. **If C++ crashes, Go stays alive.** An out-of-memory error or segfault inside ONNX Runtime in a `.so` brings down the whole Go daemon. Over a Unix socket, Go simply sees a broken pipe and silently falls back to BM25-only search.
2. **Go timeouts actually work.** In Go, cancelling a `context.WithTimeout` cannot interrupt a C function that is mid-way through a 100 ms matrix multiply. On a socket, `conn.SetDeadline(...)` unblocks Go immediately when time is up, while the sidecar drops stale queued work via `--queue-timeout-ms`.

The extra cost of talking over a local Unix socket instead of a function call is under **0.3 milliseconds**.

---

## 2. Why HuggingFace's Prebuilt Quantized Model Failed Our Accuracy Check

Our acceptance bar requires the compressed `int8` model to stay above **0.99 mean cosine similarity** compared to the full `fp32` model.

When we tested HuggingFace's ready-made quantized files out of the box:
* `onnx/model_quint8_avx2.onnx` scored **0.972 mean** (and dropped to `0.863` on long repeated inputs).
* `onnx/model_qint8_avx512_vnni.onnx` scored **0.967 mean**.

Both failed the `0.99` bar.

**What fixed it:**
Transformer feed-forward down-projections (`/output/dense/MatMul` in each of the 6 layers) have occasional large numerical spikes ("activation outliers"). Quantizing *those* 6 layers crushes accuracy, while keeping those 6 matrices in `fp32` and quantizing everything else (attention Q/K/V/O, FFN up-projections, and the 30,522-word embedding lookup table) to per-channel `QInt8` keeps the model compact (**32 MB** vs **87 MB** fp32) and lifts mean cosine accuracy to **0.9957** (`0.9907` worst case).

---

## 3. Two Subtle Bugs We Caught in Testing

### Bug A: Padding Short Queries With Long Notes Ruins `int8` Determinism
Originally, `embed(["So the patch?", "<long 500-token note>"])` padded both rows to 500 tokens in one batch. With dynamic `int8` quantization, ONNX Runtime computes one activation scale across the whole tensor—including `[PAD]` positions—which shifted `"So the patch?"` by ~2% (`0.9799` cosine vs running it alone!).

**Fix:** Run each non-empty text unpadded (`batch=1` per ORT call). Now `"So the patch?"` produces the exact same 384 floats (`1.00000` cosine) whether sent alone or in a batch, and short texts don't waste time running `512`-token attention.

### Bug B: ONNX Runtime's Default Memory Arena Leaks Past 150 MB RSS
With ONNX Runtime's default CPU memory arena enabled, steady-state RAM was `104 MB` at idle—until the first 500-token query arrived, at which point ORT grew its arena to `173 MB` and **never gave the memory back**.

**Fix:** Calling `DisableCpuMemArena()` (now the default) lets standard Linux `malloc`/`free` handle temporary inference buffers. Peak `VmRSS` under 20-caller load dropped to **121.6 MB**, safely under the 150 MB ceiling.

---

## 4. What to Check Next on Your Real Host

1. **Supply your real 17-note / 8-query corpus & fp32 reference set:** The current `7/8 hits@1` (`8/8 recall@3`) dense score was measured on a third-party 17-note demo corpus. Re-run `scripts/eval_m1_m2.py` with your real notes and fuse with Ceraa's Go BM25 ranker.
2. **Benchmark 500-token p95 on native Linux x64:** In our cloud gVisor test container, short queries take `~5 ms`, while 500-token queries take `~133–157 ms` due to gVisor virtualization overhead. Run `python3 scripts/load_test.py` on your production 2-core KVM/bare-metal host to measure true native latency.
3. **Optional `--max-seq-len 256`:** `all-MiniLM-L6-v2` was trained with a 256-token window (`128` during sentence-transformer pretraining). If 500-token queries ever exceed 50 ms on a slow CPU, setting `--max-seq-len 256` cuts attention cost roughly in half.
