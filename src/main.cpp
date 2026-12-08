#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "ceraa_embed/engine.hpp"
#include "ceraa_embed/server.hpp"

namespace {
ceraa::UdsServer* g_server = nullptr;

void handle_signal(int) {
  if (g_server) {
    g_server->stop();
  }
}

void print_usage(const char* prog) {
  std::cerr << "Usage: " << prog
            << " --model <path> --vocab <path> [--socket <path>] "
               "[--workers <n>] [--intra-threads <n>] [--max-queue <n>] "
               "[--queue-timeout-ms <ms>] [--expected-sha256 <hex>] "
               "[--no-arena] [--allow-spinning]\n";
}
}  // namespace

int main(int argc, char** argv) {
  ceraa::EngineConfig ecfg;
  ceraa::ServerConfig scfg;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for ") + flag);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      ecfg.model_path = need_val("--model");
    } else if (arg == "--vocab") {
      ecfg.vocab_path = need_val("--vocab");
    } else if (arg == "--model-name") {
      ecfg.model_name = need_val("--model-name");
    } else if (arg == "--expected-sha256") {
      ecfg.expected_model_sha256 = need_val("--expected-sha256");
    } else if (arg == "--socket") {
      scfg.socket_path = need_val("--socket");
    } else if (arg == "--workers") {
      scfg.workers = std::stoul(need_val("--workers"));
    } else if (arg == "--intra-threads") {
      ecfg.intra_op_threads = std::stoi(need_val("--intra-threads"));
    } else if (arg == "--inter-threads") {
      ecfg.inter_op_threads = std::stoi(need_val("--inter-threads"));
    } else if (arg == "--max-queue") {
      scfg.max_queue_depth = std::stoul(need_val("--max-queue"));
    } else if (arg == "--queue-timeout-ms") {
      scfg.queue_timeout_ms = std::stoi(need_val("--queue-timeout-ms"));
    } else if (arg == "--max-seq-len") {
      ecfg.max_seq_len = std::stoul(need_val("--max-seq-len"));
    } else if (arg == "--enable-arena") {
      ecfg.enable_cpu_mem_arena = true;
    } else if (arg == "--no-arena") {
      ecfg.enable_cpu_mem_arena = false;
    } else if (arg == "--allow-spinning") {
      ecfg.allow_spinning = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (ecfg.model_path.empty() || ecfg.vocab_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }

  try {
    auto engine = std::make_shared<ceraa::EmbeddingEngine>(ecfg);
    ceraa::UdsServer server(engine, scfg);
    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    server.start();
    const auto& h = engine->health();
    std::cout << "ceraa-embedd ready socket=" << scfg.socket_path
              << " model_sha256=" << h.model_sha256
              << " ort=" << h.runtime_version
              << " workers=" << scfg.workers
              << " intra_threads=" << ecfg.intra_op_threads << std::endl;
    server.run();
    g_server = nullptr;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Fatal error: " << e.what() << "\n";
    return 1;
  }
}
