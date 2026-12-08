# Arocea — Fast Local Embeddings for Ceraa

Arocea is a small, fast C++ helper service ("sidecar") and Go client that gives the Ceraa daemon semantic search without needing Python, PyTorch, GPUs, or any internet calls at runtime.

---

## Why This Exists (In Plain English)

Today, Ceraa matches notes using **BM25** (keyword matching) plus an exact entity index. That is awesome when you search for an exact session ID like `sess_9f8a7b2c` or an exact error like `ECONNREFUSED`.

Where keyword matching struggles is when you ask a short question using **different words** than the note itself—for example:
* You ask: `"So the patch?"`
* Your note says: `"Deployed hotfix commit a1b2c3d to production; memory leak resolved."`

There are zero shared words between `"patch"` and `"hotfix"`, so keyword search misses it. Arocea solves that by turning any note or question into a **384-number fingerprint** (an embedding vector) using a compact AI model (`all-MiniLM-L6-v2`) running locally on your CPU. Ceraa then blends keyword scores with fingerprint similarity so exact IDs stay at #1 **and** paraphrased questions still find the right note.

---

## How the Pieces Fit Together

Instead of gluing C++ directly inside the Go daemon (where a C++ crash could take down Go), Arocea runs as a tiny sibling binary (`ceraa-embedd`) listening on a local **Unix domain socket** (a fast in-memory file pipe, like `/tmp/ceraa-embed.sock`):

```text
+-----------------------+      Unix Socket      +------------------------------+
|   Ceraa Go Daemon     |  (length + JSON)      |  ceraa-embedd (C++20)        |
|                       | --------------------> |  1. WordPiece Tokenizer      |
|  - BM25 + Entity Index|                       |  2. ONNX Runtime (int8 CPU)  |
|  - Timeout (e.g. 50ms)| <-------------------- |  3. 384-dim Unit Vector      |
|  - Silent BM25 Fallback   384 float32 numbers +------------------------------+
+-----------------------+
```

**Why a Unix socket sidecar instead of `cgo`?**
1. **Crash safety:** If the embedding engine ever dies or isn't running, Go gets a socket error and silently falls back to BM25-only search. Ceraa never crashes.
2. **Real timeouts:** Go puts a hard clock deadline on the socket. If a turn takes too long, Go stops waiting immediately instead of blocking the user.
3. **Clear memory numbers:** You can inspect `ceraa-embedd` directly in Linux `/proc/<pid>/status` and see its exact RAM usage separate from Go.

---

## Quick Start

### 1. Download Pinned Dependencies & Verify Checksums
```bash
./scripts/fetch_deps.sh
```
This downloads ONNX Runtime `v1.32.0`, `nlohmann/json.hpp`, and `all-MiniLM-L6-v2`, generates the `int8` quantized model, and checks every SHA-256 hash against `models/SHA256SUMS`.

### 2. Build & Run C++ Unit Tests
```bash
./scripts/build.sh
```
Or build cleanly inside Docker:
```bash
docker build -t arocea-embed .
```

### 3. Start the Sidecar
```bash
./build/ceraa-embedd \
  --model models/model_int8.onnx \
  --vocab models/vocab.txt \
  --socket /tmp/ceraa-embed.sock \
  --workers 2 \
  --intra-threads 1
```

### 4. Call It From Go
See `go/embedclient.go` and run the Go integration tests:
```bash
cd go && go test -v ./...
```
The Go client gives you:
* `Embed(ctx, texts)` -> returns `[][]float32` (384 floats per text, unit length).
* `Health(ctx)` -> returns model name, SHA-256 hash, ONNX Runtime version, and vector size (`384`).
* `EmbedOrDegrade(ctx, text, onWarn)` -> returns `(nil, false)` on timeout or missing/crashed sidecar so Ceraa falls back to BM25 silently.

---

## How It Behaves Under Load & Weird Inputs

* **2-Core CPU Friendly:** Thread counts are strictly capped (`--workers` and `--intra-threads`), inter-op threading is fixed to `1`, and ONNX busy-spinning is turned **off** (`allow_spinning=0`) so it doesn't starve Ceraa's Go goroutines.
* **Memory Stay-Under-150MB:** ONNX Runtime's default memory arena hoards ~70 MB of temporary buffers after long inputs (`~173 MB` RSS). Arocea disables that arena by default (`DisableCpuMemArena`), keeping measured RSS at **~122 MB** under load.
* **Weird / Bad Inputs:**
  * Empty list `[]` -> returns `[]` immediately.
  * Empty / whitespace-only text `""` -> returns an all-zero `384`-dim vector (so cosine similarity is `0.0`, never `NaN`).
  * Broken UTF-8 bytes -> invalid bytes are replaced cleanly without crashing.
  * Huge text -> capped at `64 KB` raw bytes and truncated cleanly at `512` WordPiece tokens.
  * Bad JSON or huge socket frames (`> 2 MB`) -> rejected with a clean JSON error response; the server stays up.

---

## Measured Numbers (2-vCPU Linux x86_64 Test Container)

| Check | Result | Target |
| --- | --- | --- |
| Startup to ready | `456–469 ms` | `< 2,000 ms` |
| Resident RAM (`VmRSS` under 20-caller load) | `121.6 MB` (`workers=2, intra=1`) / `129.0 MB` (`workers=1, intra=2`) | `< 150 MB` |
| Accuracy: C++ fp32 vs Python reference | `1.0000000` mean cosine | `> 0.9999` |
| Accuracy: `int8` vs `fp32` (20 diverse texts) | `0.995681` mean (`0.9907` min) | `> 0.99` |
| 20 concurrent callers (200 requests) | `0` errors, `319.9 req/s` | No errors / unbounded queue |
| Typical short query latency | `4.96 ms` p50 / `6.15 ms` p95 | `< 50 ms` |
| 500-token query latency (gVisor container)* | `132.85 ms` p50 / `156.79 ms` p95 | `< 50 ms` on native 2-core host |

*\*Note: This test sandbox runs inside gVisor (`4.19.0-gvisor`), which adds syscall overhead on virtualized CPUs. Re-run `python3 scripts/load_test.py` on your production Linux x64 host to verify bare-metal/KVM 500-token p95.*

---

## Pinned Versions & Licenses

| Component | Version | License | SHA-256 |
| --- | --- | --- | --- |
| ONNX Runtime (Linux x64) | `1.32.0` | MIT | `bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503` |
| `nlohmann/json.hpp` | `3.11.3` | MIT | `9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6` |
| `all-MiniLM-L6-v2` (`vocab.txt`) | main | Apache-2.0 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `model_fp32.onnx` | main | Apache-2.0 | `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452` |
| `model_int8.onnx` | derived QInt8 | Apache-2.0 | `9f0b5b2168d90f80ab84d49c4d98a81f8e455ce7ef32ee69f0645638e4dbcb9e` |
