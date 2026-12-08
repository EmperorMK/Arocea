#include "ceraa_embed/engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "sha256.hpp"

namespace ceraa {
namespace {
Ort::Env& shared_ort_env() {
  static Ort::Env env = []() {
    Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "ceraa_embed");
    Ort::MemoryInfo cpu_mem = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
    // max_mem=0 (unlimited within OS, bounded by kSameAsRequested), strategy=1 (kSameAsRequested),
    // initial_chunk=2MB, max_dead_bytes=2MB
    Ort::ArenaCfg arena_cfg(0, 1, 2 * 1024 * 1024, 2 * 1024 * 1024);
    e.CreateAndRegisterAllocator(cpu_mem, arena_cfg);
    return e;
  }();
  return env;
}
}  // namespace

EmbeddingEngine::EmbeddingEngine(EngineConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.model_path.empty() || cfg_.vocab_path.empty()) {
    throw std::invalid_argument("model_path and vocab_path must be non-empty");
  }
  if (cfg_.max_seq_len < 2 || cfg_.max_seq_len > 512) {
    throw std::invalid_argument("max_seq_len must be between 2 and 512");
  }
  if (cfg_.intra_op_threads < 1) cfg_.intra_op_threads = 1;
  if (cfg_.inter_op_threads < 1) cfg_.inter_op_threads = 1;

  health_.model_name = cfg_.model_name;
  health_.model_sha256 = crypto::sha256_file(cfg_.model_path);
  health_.vocab_sha256 = crypto::sha256_file(cfg_.vocab_path);
  health_.runtime_version = OrtGetApiBase()->GetVersionString();
  health_.dimension = kEmbeddingDim;
  health_.max_seq_len = cfg_.max_seq_len;

  if (!cfg_.expected_model_sha256.empty() &&
      health_.model_sha256 != cfg_.expected_model_sha256) {
    throw std::runtime_error("Model SHA-256 mismatch: expected " +
                             cfg_.expected_model_sha256 + ", got " +
                             health_.model_sha256);
  }

  tokenizer_.load_vocab(cfg_.vocab_path);

  session_opts_ = std::make_unique<Ort::SessionOptions>();
  session_opts_->SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  session_opts_->SetIntraOpNumThreads(cfg_.intra_op_threads);
  session_opts_->SetInterOpNumThreads(cfg_.inter_op_threads);
  session_opts_->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_opts_->AddConfigEntry("session.intra_op.allow_spinning",
                                cfg_.allow_spinning ? "1" : "0");
  session_opts_->AddConfigEntry("session.inter_op.allow_spinning", "0");
  if (cfg_.enable_cpu_mem_arena) {
    session_opts_->AddConfigEntry("session.use_env_allocators", "1");
  } else {
    session_opts_->DisableCpuMemArena();
  }

  session_ = std::make_unique<Ort::Session>(
      shared_ort_env(), cfg_.model_path.c_str(), *session_opts_);
  warmup();
}

EmbeddingEngine::~EmbeddingEngine() = default;

void EmbeddingEngine::warmup() {
  std::vector<std::string> probe = {"warmup"};
  (void)embed(probe);
}

std::vector<std::vector<float>> EmbeddingEngine::embed(
    const std::vector<std::string>& texts) const {
  if (texts.empty()) {
    return {};
  }
  if (texts.size() > cfg_.max_batch_size) {
    throw std::invalid_argument("batch size exceeds max_batch_size");
  }

  const size_t n = texts.size();
  std::vector<std::vector<float>> results(n, std::vector<float>(kEmbeddingDim, 0.0f));

  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
      OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
  static constexpr std::array<const char*, 3> input_names = {
      "input_ids", "attention_mask", "token_type_ids"};
  static constexpr std::array<const char*, 1> output_names = {"last_hidden_state"};

  for (size_t i = 0; i < n; ++i) {
    auto enc = tokenizer_.encode(texts[i], cfg_.max_seq_len, cfg_.max_input_bytes);
    if (enc.empty_content) {
      continue;
    }

    const size_t seq_len = enc.input_ids.size();
    const std::array<int64_t, 2> shape = {1, static_cast<int64_t>(seq_len)};

    std::array<Ort::Value, 3> input_tensors = {
        Ort::Value::CreateTensor<int64_t>(mem_info, enc.input_ids.data(), seq_len,
                                          shape.data(), shape.size()),
        Ort::Value::CreateTensor<int64_t>(mem_info, enc.attention_mask.data(), seq_len,
                                          shape.data(), shape.size()),
        Ort::Value::CreateTensor<int64_t>(mem_info, enc.token_type_ids.data(), seq_len,
                                          shape.data(), shape.size())};

    auto outputs = session_->Run(
        Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(),
        input_tensors.size(), output_names.data(), output_names.size());

    const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 3 || out_shape[0] != 1 ||
        out_shape[1] != static_cast<int64_t>(seq_len) ||
        out_shape[2] != static_cast<int64_t>(kEmbeddingDim)) {
      throw std::runtime_error("Unexpected ONNX output tensor shape");
    }

    const float* hidden = outputs[0].GetTensorData<float>();
    auto& out_vec = results[i];

    for (size_t t = 0; t < seq_len; ++t) {
      const float* tok_vec = hidden + t * kEmbeddingDim;
      for (size_t d = 0; d < kEmbeddingDim; ++d) {
        out_vec[d] += tok_vec[d];
      }
    }

    const float inv_count = 1.0f / static_cast<float>(seq_len);
    double norm_sq = 0.0;
    for (size_t d = 0; d < kEmbeddingDim; ++d) {
      out_vec[d] *= inv_count;
      norm_sq += static_cast<double>(out_vec[d]) * static_cast<double>(out_vec[d]);
    }
    const double norm = std::sqrt(norm_sq);
    if (norm > 1e-12) {
      const float inv_norm = static_cast<float>(1.0 / norm);
      for (size_t d = 0; d < kEmbeddingDim; ++d) {
        out_vec[d] *= inv_norm;
      }
    } else {
      std::fill(out_vec.begin(), out_vec.end(), 0.0f);
    }
  }

  return results;
}

}  // namespace ceraa
