# AGENTS.md — Working Guide for Humans & Coding Agents

This file explains how the **Arocea** codebase is organized and what rules you must follow so nothing breaks memory, accuracy, or Ceraa's 2-core production budget.

---

## 1. What Each Folder Does

* `include/ceraa_embed/` & `src/` — The C++20 core:
  * `tokenizer.cpp`: Pure C++ UTF-8 sanitizer + BERT WordPiece tokenizer (`512` token limit). Uses `unicode_tables.hpp` (auto-generated from `scripts/gen_unicode_tables.py` during CMake configure).
  * `engine.cpp`: Loads the ONNX model, checks its SHA-256 hash, runs inference, averages token vectors, and L2-normalizes to length `1.0`.
  * `server.cpp`: Non-blocking `epoll` Unix socket server with a fixed worker pool and bounded request queue.
  * `main.cpp` (`ceraa-embedd`): The sidecar executable.
  * `cli_eval.cpp` (`ceraa-eval`): Batch CLI tool used by accuracy evaluation scripts.
* `go/` — Go Unix socket client (`embedclient.go`) and integration tests (`embedclient_test.go`).
* `tests/` — C++ unit tests (`test_engine.cpp`) covering tokenization edge cases, determinism, concurrency, and socket framing.
* `scripts/` — Setup (`fetch_deps.sh`), build/test (`build.sh`), accuracy check (`eval_m1_m2.py`), and load benchmark (`load_test.py`).
* `models/SHA256SUMS` — Pinned hashes for ONNX Runtime, JSON header, vocabulary, and ONNX models.

---

## 2. Build & Verify Commands

Always run commands from the repository root (`Arocea/`):

```bash
# 1. Fetch pinned binary dependencies & models (first time only)
./scripts/fetch_deps.sh

# 2. Build C++ binaries + run C++ unit tests
./scripts/build.sh

# 3. Run Go client + crash/timeout degradation tests
(cd go && go test -count=1 -v ./...)

# 4. Run startup, RSS (/proc), latency, and 20-concurrency load test
python3 scripts/load_test.py --quick
```

---

## 3. Non-Negotiable Rules (Read Before Changing Code)

1. **Keep `Ort::Env` as a single process-wide singleton.**
   Never create one `Ort::Env` per `EmbeddingEngine` instance. ONNX Runtime uses a global environment/thread-pool state and deadlocks if multiple `Ort::Env` objects exist in one process.
2. **Never use `assert(side_effect)` in tests.**
   Release builds pass `-DNDEBUG`, which strips `assert(...)` completely. Always use `REQUIRE(...)` in `tests/test_engine.cpp`.
3. **Never batch-pad dynamic-quantized `int8` inputs together.**
   `EmbeddingEngine::embed` runs each non-empty text unpadded (`batch=1` per ORT call). Padding a short 6-token query alongside a 500-token note shifts dynamic activation min/max scales across `[PAD]` tokens and drops cosine accuracy by ~2%.
4. **Leave CPU memory arena OFF by default.**
   `EngineConfig::enable_cpu_mem_arena` defaults to `false`. Enabling ORT's arena causes `VmRSS` to climb past the `150 MB` limit (`~173 MB`) after 500-token queries.
5. **Respect 2-core thread limits.**
   Keep `inter_op_threads = 1`, `allow_spinning = false`, and `workers * intra_op_threads <= 2` by default so Ceraa's Go daemon is never starved.
6. **Never commit generated or downloaded files.**
   Do not commit `build/`, `dist/`, `third_party/`, `models/*.onnx`, `models/vocab.txt`, or `include/ceraa_embed/unicode_tables.hpp`. If you change the model or runtime version, update `scripts/fetch_deps.sh` and `models/SHA256SUMS` together.
7. **Preserve silent degradation.**
   The Go client must always return `(nil, false)` on socket errors, missing sockets, or timeouts—never panic, retry indefinitely, or block a user turn.
