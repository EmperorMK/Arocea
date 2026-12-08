#include <iostream>
#include <string>
#include <vector>

#include "ceraa_embed/engine.hpp"
#include "json.hpp"

// Reads JSON {"texts": [...]} from stdin and writes {"health": ..., "embeddings": [[...]]} to stdout.
int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <model.onnx> <vocab.txt> [intra_threads]\n";
    return 2;
  }
  ceraa::EngineConfig cfg;
  cfg.model_path = argv[1];
  cfg.vocab_path = argv[2];
  if (argc >= 4) {
    cfg.intra_op_threads = std::stoi(argv[3]);
  }
  cfg.max_batch_size = 512;

  ceraa::EmbeddingEngine engine(cfg);
  std::string raw((std::istreambuf_iterator<char>(std::cin)),
                  std::istreambuf_iterator<char>());
  auto j = nlohmann::json::parse(raw);
  std::vector<std::string> texts = j.at("texts").get<std::vector<std::string>>();
  auto vecs = engine.embed(texts);
  const auto& h = engine.health();

  nlohmann::json out = {
      {"health",
       {{"model_name", h.model_name},
        {"model_sha256", h.model_sha256},
        {"vocab_sha256", h.vocab_sha256},
        {"runtime_version", h.runtime_version},
        {"dimension", h.dimension}}},
      {"embeddings", vecs}};
  std::cout << out.dump() << "\n";
  return 0;
}
