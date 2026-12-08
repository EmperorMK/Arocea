#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ceraa_embed/engine.hpp"

namespace ceraa {

struct ServerConfig {
  std::string socket_path = "/tmp/ceraa-embed.sock";
  size_t workers = 2;
  size_t max_queue_depth = 64;
  int queue_timeout_ms = 40;
  uint32_t max_frame_bytes = 2u * 1024u * 1024u;
};

class UdsServer {
 public:
  UdsServer(std::shared_ptr<EmbeddingEngine> engine, ServerConfig cfg);
  ~UdsServer();

  UdsServer(const UdsServer&) = delete;
  UdsServer& operator=(const UdsServer&) = delete;

  // Starts listening socket and worker threads (non-blocking).
  void start();
  // Blocks in epoll loop until stop() is called.
  void run();
  void stop();

  const ServerConfig& config() const noexcept { return cfg_; }

 private:
  struct PendingTask;
  struct ConnState;

  void worker_loop();
  void cleanup_fds();
  std::string process_request(const std::string& payload);
  void enqueue_response(int fd, std::string frame);
  void notify_writer();
  void handle_readable(ConnState& conn);
  void handle_writable(ConnState& conn);
  void close_conn(int fd);

  std::shared_ptr<EmbeddingEngine> engine_;
  ServerConfig cfg_;

  int listen_fd_ = -1;
  int epoll_fd_ = -1;
  int wakeup_fd_ = -1;
  std::atomic<bool> running_{false};

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::deque<PendingTask> task_queue_;
  std::vector<std::thread> worker_threads_;

  std::mutex resp_mu_;
  std::deque<std::pair<int, std::string>> ready_responses_;
  std::unordered_map<int, std::unique_ptr<ConnState>> conns_;
};

}  // namespace ceraa
