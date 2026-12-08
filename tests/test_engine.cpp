#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ceraa_embed/engine.hpp"
#include "ceraa_embed/server.hpp"
#include "ceraa_embed/tokenizer.hpp"
#include "json.hpp"

#define REQUIRE(cond)                                                     \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::cerr << "FAILED: " << #cond << " at " << __FILE__ << ":"       \
                << __LINE__ << std::endl;                                 \
      std::abort();                                                       \
    }                                                                     \
  } while (0)

namespace {

float l2_norm(const std::vector<float>& v) {
  double s = 0.0;
  for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
  return static_cast<float>(std::sqrt(s));
}

float cosine(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  double dot = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(dot);
}

std::string uds_roundtrip(const std::string& sock_path, const std::string& req_json) {
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(fd >= 0);

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size());
  int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  REQUIRE(rc == 0);

  uint32_t len = static_cast<uint32_t>(req_json.size());
  uint8_t hdr[4] = {
      static_cast<uint8_t>((len >> 24) & 0xffu),
      static_cast<uint8_t>((len >> 16) & 0xffu),
      static_cast<uint8_t>((len >> 8) & 0xffu),
      static_cast<uint8_t>(len & 0xffu),
  };
  ssize_t s1 = ::send(fd, hdr, 4, 0);
  REQUIRE(s1 == 4);
  ssize_t s2 = ::send(fd, req_json.data(), req_json.size(), 0);
  REQUIRE(s2 == static_cast<ssize_t>(req_json.size()));

  uint8_t rhdr[4]{};
  size_t got = 0;
  while (got < 4) {
    ssize_t n = ::recv(fd, rhdr + got, 4 - got, 0);
    REQUIRE(n > 0);
    got += static_cast<size_t>(n);
  }
  uint32_t rlen = (static_cast<uint32_t>(rhdr[0]) << 24) |
                  (static_cast<uint32_t>(rhdr[1]) << 16) |
                  (static_cast<uint32_t>(rhdr[2]) << 8) |
                  static_cast<uint32_t>(rhdr[3]);
  std::string resp(rlen, '\0');
  got = 0;
  while (got < rlen) {
    ssize_t n = ::recv(fd, resp.data() + got, rlen - got, 0);
    REQUIRE(n > 0);
    got += static_cast<size_t>(n);
  }
  ::close(fd);
  return resp;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <int8.onnx> <vocab.txt> [fp32.onnx]\n";
    return 2;
  }

  const std::string int8_path = argv[1];
  const std::string vocab_path = argv[2];
  const std::string fp32_path = argc >= 4 ? argv[3] : "";

  // 1. Tokenizer edge cases
  ceraa::WordPieceTokenizer tok;
  tok.load_vocab(vocab_path);
  REQUIRE(tok.vocab_size() == 30522);

  {
    auto t_empty = tok.encode("");
    REQUIRE(t_empty.empty_content);
    auto t_ws = tok.encode("   \t\r\n  ");
    REQUIRE(t_ws.empty_content);

    auto t_bad = tok.encode(std::string("\xff\xfe\x80\xc0\xaf", 5));
    REQUIRE(t_bad.empty_content);

    auto t_mix = tok.encode(std::string("hello \xff\xfe world"));
    auto t_clean = tok.encode("hello world");
    REQUIRE(t_mix.input_ids == t_clean.input_ids);

    std::string huge;
    for (int i = 0; i < 2000; ++i) huge += "token ";
    auto t_huge = tok.encode(huge);
    REQUIRE(t_huge.input_ids.size() == 512);
    REQUIRE(t_huge.input_ids.front() == tok.cls_id());
    REQUIRE(t_huge.input_ids.back() == tok.sep_id());
  }

  // 2. Engine initialization & health
  ceraa::EngineConfig cfg;
  cfg.model_path = int8_path;
  cfg.vocab_path = vocab_path;
  cfg.intra_op_threads = 2;
  auto engine = std::make_shared<ceraa::EmbeddingEngine>(cfg);

  const auto& h = engine->health();
  REQUIRE(h.dimension == 384);
  REQUIRE(h.model_sha256.size() == 64);
  REQUIRE(h.vocab_sha256.size() == 64);
  REQUIRE(!h.runtime_version.empty());

  // 3. Empty batch & empty/unicode/long inputs
  REQUIRE(engine->embed({}).empty());
  {
    auto vecs = engine->embed({"", "   \n\t ", std::string("\xff\xfe", 2)});
    REQUIRE(vecs.size() == 3);
    for (const auto& v : vecs) {
      REQUIRE(v.size() == 384);
      REQUIRE(l2_norm(v) == 0.0f);
    }
  }

  // 4. Determinism & normalization
  const std::vector<std::string> samples = {
      "So the patch?",
      "CafÉ Naïve Résumé Über Łódź 東京 안녕하세요 C++20/Go",
      "Error: ECONNREFUSED 127.0.0.1:8080 session_id=sess_9f8a7b2c",
      std::string(700, 'a'),
  };
  auto run1 = engine->embed(samples);
  auto run2 = engine->embed(samples);
  REQUIRE(run1.size() == samples.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    REQUIRE(run1[i].size() == 384);
    float n = l2_norm(run1[i]);
    REQUIRE(std::abs(n - 1.0f) < 1e-4f);
    REQUIRE(run1[i] == run2[i]);

    auto single = engine->embed({samples[i]});
    float cos = cosine(single[0], run1[i]);
    REQUIRE(cos > 0.99999f);
  }

  // 5. Concurrent calls determinism
  {
    constexpr int kThreads = 8;
    std::vector<std::thread> threads;
    std::vector<std::vector<std::vector<float>>> outputs(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t]() {
        for (int iter = 0; iter < 3; ++iter) {
          outputs[t] = engine->embed(samples);
        }
      });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < kThreads; ++t) {
      REQUIRE(outputs[t] == run1);
    }
  }

  // 6. Optional fp32 vs int8 accuracy check
  if (!fp32_path.empty()) {
    ceraa::EngineConfig fcfg = cfg;
    fcfg.model_path = fp32_path;
    ceraa::EmbeddingEngine fp32_engine(fcfg);
    std::string long_note;
    for (int i = 0; i < 65; ++i) {
      long_note += "memory matching vector index patch deployment daemon latency ";
    }
    const std::vector<std::string> acc_samples = {
        "So the patch?",
        "CafÉ Naïve Résumé Über Łódź 東京 안녕하세요 C++20/Go",
        "Error: ECONNREFUSED 127.0.0.1:8080 session_id=sess_9f8a7b2c",
        "Ceraa daemon memory matching uses BM25 with field weighting and custom entity index.",
        long_note,
    };
    auto fvecs = fp32_engine.embed(acc_samples);
    auto qvecs = engine->embed(acc_samples);
    double sum_cos = 0.0;
    for (size_t i = 0; i < acc_samples.size(); ++i) {
      sum_cos += cosine(fvecs[i], qvecs[i]);
    }
    double mean_cos = sum_cos / static_cast<double>(acc_samples.size());
    std::cout << "Unit test int8 vs fp32 mean cosine=" << mean_cos << std::endl;
    REQUIRE(mean_cos > 0.99);
  }

  // 7. UDS server roundtrip & malformed request handling
  {
    const std::string sock = "/tmp/ceraa_unit_test.sock";
    ceraa::ServerConfig scfg;
    scfg.socket_path = sock;
    scfg.workers = 2;
    scfg.max_queue_depth = 16;
    scfg.queue_timeout_ms = 500;
    ceraa::UdsServer srv(engine, scfg);
    srv.start();
    std::thread srv_thread([&]() { srv.run(); });

    auto hres = nlohmann::json::parse(uds_roundtrip(sock, R"({"op":"health"})"));
    REQUIRE(hres.at("ok").get<bool>() == true);
    REQUIRE(hres.at("dimension").get<int>() == 384);
    REQUIRE(hres.at("model_sha256").get<std::string>() == h.model_sha256);

    auto eres = nlohmann::json::parse(
        uds_roundtrip(sock, R"({"op":"embed","texts":["So the patch?",""]})"));
    REQUIRE(eres.at("ok").get<bool>() == true);
    auto embs = eres.at("embeddings").get<std::vector<std::vector<float>>>();
    REQUIRE(embs.size() == 2);
    REQUIRE(std::abs(l2_norm(embs[0]) - 1.0f) < 1e-4f);
    REQUIRE(l2_norm(embs[1]) == 0.0f);

    auto bad = nlohmann::json::parse(uds_roundtrip(sock, "{not-valid-json"));
    REQUIRE(bad.at("ok").get<bool>() == false);

    auto bad2 = nlohmann::json::parse(uds_roundtrip(sock, R"({"op":"embed","texts":123})"));
    REQUIRE(bad2.at("ok").get<bool>() == false);

    srv.stop();
    srv_thread.join();
  }

  std::cout << "All C++ unit tests passed." << std::endl;
  return 0;
}
