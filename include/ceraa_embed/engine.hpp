#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "ceraa_embed/tokenizer.hpp"

namespace Ort {
struct Env;
struct Session;
struct SessionOptions;
}  // namespace Ort

namespace ceraa {

struct EngineConfig {
  std::string model_path;
  std::string vocab_path;
  std::string model_name = "sentence-transformers/all-MiniLM-L6-v2";
  std::string expected_model_sha256;
  int intra_op_threads = 1;
  int inter_op_threads = 1;
  bool allow_spinning = false;
  bool enable_cpu_mem_arena = false;
  size_t max_seq_len = 512;
  size_t max_input_bytes = 65536;
  size_t max_batch_size = 64;
};

struct HealthInfo {
  std::string model_name;
  std::string model_sha256;
  std::string vocab_sha256;
  std::string runtime_version;
  size_t dimension = 384;
  size_t max_seq_len = 512;
};

class EmbeddingEngine {
 public:
  static constexpr size_t kEmbeddingDim = 384;

  explicit EmbeddingEngine(EngineConfig cfg);
  ~EmbeddingEngine();

  EmbeddingEngine(const EmbeddingEngine&) = delete;
  EmbeddingEngine& operator=(const EmbeddingEngine&) = delete;

  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts) const;
  const HealthInfo& health() const noexcept { return health_; }
  const EngineConfig& config() const noexcept { return cfg_; }

 private:
  void warmup();

  EngineConfig cfg_;
  HealthInfo health_;
  WordPieceTokenizer tokenizer_;
  std::unique_ptr<Ort::SessionOptions> session_opts_;
  std::unique_ptr<Ort::Session> session_;
};

}  // namespace ceraa
