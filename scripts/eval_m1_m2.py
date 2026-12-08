#!/usr/bin/env python3
"""M1 (C++ fp32 vs reference Python fp32) & M2 (C++ int8 vs fp32 + 17-note/8-query matrix)."""
import json
import subprocess
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TEST_SENTENCES = [
    "So the patch?",
    "Did we ship the fix for the OOM?",
    "Error: ECONNREFUSED 127.0.0.1:8080 session_id=sess_9f8a7b2c",
    "Ceraa daemon memory matching uses BM25 with field weighting and custom entity index.",
    "Applied hotfix to tokenizer UTF-8 handling in commit a1b2c3d.",
    "Why did resident memory spike above 145 MB during concurrent load?",
    "CafÉ Naïve Résumé Über Łódź Ångström",
    "東京 大阪 안녕하세요 C++20 / Go-1.19",
    "Check postgres migration script for table user_sessions before Friday release.",
    "Kubernetes pod evicted due to memory limit exceeded on worker node 03.",
    "How does hybrid ranking fuse BM25 lexical scores with dense cosine similarity?",
    "Retry backoff with jitter on upstream 503 responses in payment gateway.",
    "TLS certificate renewal failed for api.internal.local due to expired DNS token.",
    "Moved cold embeddings to R2 object storage to keep SQLite/D1 lean.",
    "Benchmark shows p95 query latency under 35 ms with 2 intra-op threads.",
    "Verify SHA-256 checksum of ONNX Runtime tarball before linking.",
    "Graceful shutdown drains epoll connections on SIGTERM without dropping frames.",
    "Truncate oversized inputs cleanly at 512 WordPiece tokens.",
    "Unit test determinism across 8 concurrent worker threads.",
    " ".join(["memory matching vector index patch deployment daemon latency"] * 65),
]

CORPUS_NOTES = [
    "n01: Deployed hotfix commit a1b2c3d to production at 14:22 UTC; memory leak in connection pool resolved.",
    "n02: Incident postmortem: session_id=sess_9f8a7b2c failed with ECONNREFUSED 127.0.0.1:8080 after sidecar restart.",
    "n03: Resident memory RSS on prod-eu-west-2 climbed to 145 MB due to unbounded goroutine buffer.",
    "n04: BM25 field weighting boosts title matches 2.5x over body text in the Go memory matcher.",
    "n05: Postgres migration 0042_add_user_sessions_idx.sql timed out on staging replica.",
    "n06: TLS certificate for api.internal.local expires in 9 days; certbot DNS-01 token needs rotation.",
    "n07: Switched ONNX Runtime allow_spinning=0 to stop CPU starvation on 2-core hosts.",
    "n08: Tokenizer replaces invalid UTF-8 byte sequences with U+FFFD and cleans control characters.",
    "n09: Kafka consumer lag spiked on topic billing.events during Tuesday traffic surge.",
    "n10: Added exponential backoff with full jitter for HTTP 503 upstream gateway errors.",
    "n11: Docker multistage build uses Debian bookworm-slim with pinned SHA-256 tarball.",
    "n12: Vector embeddings are L2-normalized 384-dimensional float32 arrays computed once at write time.",
    "n13: Fallback path: if embedding socket returns ECONNREFUSED, Ceraa silently runs BM25-only.",
    "n14: Redis cache eviction policy changed from allkeys-lru to volatile-lru on node-04.",
    "n15: Rate limiter tightened to 120 req/min per API key on /v1/search endpoint.",
    "n16: Go daemon links SQLite storage wrapper via cgo on Linux x86_64.",
    "n17: Query embedding timeout set to 40 ms so slow inference never stalls a user turn.",
]

QUERIES = [
    ("So the patch?", 0),                                         # terse vocab mismatch -> n01
    ("sess_9f8a7b2c ECONNREFUSED", 1),                            # exact entity/error -> n02
    ("Why did RAM climb so high?", 2),                            # vocab mismatch -> n03
    ("TLS cert renewal api.internal.local", 5),                   # entity/domain -> n06
    ("CPU spinning on two vCPUs", 6),                             # semantic -> n07
    ("broken unicode bytes in input", 7),                         # vocab mismatch -> n08
    ("what if embedding engine crashes?", 12),                    # semantic -> n13
    ("0042_add_user_sessions_idx.sql", 4),                        # exact filename -> n05
]


def cpp_embed(model_path, texts):
    proc = subprocess.run(
        ["ceraa-embed/build/ceraa-eval", model_path, "ceraa-embed/models/vocab.txt", "2"],
        input=json.dumps({"texts": texts}),
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    return np.array(data["embeddings"], dtype=np.float32), data["health"]


def py_ref_fp32(texts):
    tok = Tokenizer.from_file("/tmp/tokenizer.json")
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    sess = ort.InferenceSession("ceraa-embed/models/model_fp32.onnx", providers=["CPUExecutionProvider"])
    vecs = []
    for t in texts:
        e = tok.encode(t)
        out = sess.run(
            ["last_hidden_state"],
            {
                "input_ids": np.array([e.ids], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids], dtype=np.int64),
            },
        )[0][0]
        emb = out.mean(axis=0)
        emb = emb / max(np.linalg.norm(emb), 1e-12)
        vecs.append(emb)
    return np.stack(vecs)


def main():
    ref32 = py_ref_fp32(TEST_SENTENCES)
    cpp32, h32 = cpp_embed("ceraa-embed/models/model_fp32.onnx", TEST_SENTENCES)
    cpp8, h8 = cpp_embed("ceraa-embed/models/model_int8.onnx", TEST_SENTENCES)

    cos_m1 = (ref32 * cpp32).sum(axis=1)
    print("=== M1: C++ fp32 vs Python Reference fp32 (20 diverse texts) ===")
    print(f"  mean={cos_m1.mean():.7f}  min={cos_m1.min():.7f}  max={cos_m1.max():.7f}")

    cos_m2 = (cpp32 * cpp8).sum(axis=1)
    print("\n=== M2: C++ int8 vs C++ fp32 (20 diverse texts) ===")
    print(f"  model_int8 sha256={h8['model_sha256']}")
    print(f"  mean={cos_m2.mean():.6f}  p5={np.percentile(cos_m2, 5):.6f}  min={cos_m2.min():.6f}")

    q_vecs, _ = cpp_embed("ceraa-embed/models/model_int8.onnx", [q for q, _ in QUERIES])
    d_vecs, _ = cpp_embed("ceraa-embed/models/model_int8.onnx", CORPUS_NOTES)
    sim = q_vecs @ d_vecs.T

    hits1 = 0
    rec3 = 0
    print("\n=== M2 Demo Corpus (17 notes x 8 queries, dense int8 cosine) ===")
    for qi, (q, target) in enumerate(QUERIES):
        order = np.argsort(-sim[qi])
        top1 = int(order[0])
        top3 = [int(x) for x in order[:3]]
        hits1 += int(top1 == target)
        rec3 += int(target in top3)
        print(
            f"  Q{qi+1} {q!r:40s} -> top1=n{top1+1:02d} ({sim[qi, top1]:.4f}) "
            f"target=n{target+1:02d} ({sim[qi, target]:.4f}) top3={[f'n{x+1:02d}' for x in top3]}"
        )
    print(f"  Dense int8 standalone: hits@1={hits1}/8, recall@3={rec3}/8")


if __name__ == "__main__":
    main()
