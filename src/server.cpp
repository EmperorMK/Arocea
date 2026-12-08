#include "ceraa_embed/server.hpp"

#include <fcntl.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "json.hpp"

namespace ceraa {
namespace {

std::string make_frame(const std::string& body) {
  uint32_t len = static_cast<uint32_t>(body.size());
  std::string frame;
  frame.resize(4 + body.size());
  frame[0] = static_cast<char>((len >> 24) & 0xffu);
  frame[1] = static_cast<char>((len >> 16) & 0xffu);
  frame[2] = static_cast<char>((len >> 8) & 0xffu);
  frame[3] = static_cast<char>(len & 0xffu);
  std::memcpy(frame.data() + 4, body.data(), body.size());
  return frame;
}

std::string error_json(const std::string& msg) {
  nlohmann::json j = {{"ok", false}, {"error", msg}};
  return j.dump();
}

}  // namespace

struct UdsServer::PendingTask {
  int fd;
  std::string payload;
  std::chrono::steady_clock::time_point enqueued_at;
};

struct UdsServer::ConnState {
  int fd = -1;
  std::string read_buf;
  uint32_t expected_len = 0;
  bool reading_header = true;

  std::deque<std::string> write_queue;
  size_t write_offset = 0;
  bool closed = false;
};

UdsServer::UdsServer(std::shared_ptr<EmbeddingEngine> engine, ServerConfig cfg)
    : engine_(std::move(engine)), cfg_(std::move(cfg)) {
  if (!engine_) throw std::invalid_argument("engine cannot be null");
  if (cfg_.workers < 1) cfg_.workers = 1;
  if (cfg_.max_queue_depth < 1) cfg_.max_queue_depth = 1;
}

UdsServer::~UdsServer() {
  stop();
  cleanup_fds();
}

void UdsServer::start() {
  if (running_.exchange(true)) return;

  ::unlink(cfg_.socket_path.c_str());

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) {
    running_ = false;
    throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
  }

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (cfg_.socket_path.size() >= sizeof(addr.sun_path)) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    running_ = false;
    throw std::invalid_argument("socket_path too long");
  }
  std::memcpy(addr.sun_path, cfg_.socket_path.data(), cfg_.socket_path.size());

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    int err = errno;
    ::close(listen_fd_);
    listen_fd_ = -1;
    running_ = false;
    throw std::runtime_error("bind() failed: " + std::string(std::strerror(err)));
  }

  if (::listen(listen_fd_, 128) != 0) {
    int err = errno;
    ::close(listen_fd_);
    listen_fd_ = -1;
    running_ = false;
    throw std::runtime_error("listen() failed: " + std::string(std::strerror(err)));
  }

  wakeup_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
  if (wakeup_fd_ < 0 || epoll_fd_ < 0) {
    stop();
    throw std::runtime_error("epoll/eventfd initialization failed");
  }

  auto add_fd = [&](int fd, uint32_t events) {
    epoll_event ev{};
    ev.events = events;
    ev.data.fd = fd;
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev) != 0) {
      throw std::runtime_error("epoll_ctl ADD failed");
    }
  };

  add_fd(listen_fd_, EPOLLIN);
  add_fd(wakeup_fd_, EPOLLIN);

  worker_threads_.reserve(cfg_.workers);
  for (size_t i = 0; i < cfg_.workers; ++i) {
    worker_threads_.emplace_back(&UdsServer::worker_loop, this);
  }
}

void UdsServer::run() {
  std::array<epoll_event, 64> events{};
  while (running_.load(std::memory_order_acquire)) {
    int nfds = ::epoll_wait(epoll_fd_, events.data(), static_cast<int>(events.size()), 100);
    if (nfds < 0) {
      if (errno == EINTR) continue;
      break;
    }

    for (int i = 0; i < nfds; ++i) {
      int fd = events[i].data.fd;
      uint32_t ev = events[i].events;

      if (fd == listen_fd_) {
        while (true) {
          int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
          if (cfd < 0) break;
          auto conn = std::make_unique<ConnState>();
          conn->fd = cfd;
          epoll_event cev{};
          cev.events = EPOLLIN | EPOLLRDHUP;
          cev.data.fd = cfd;
          if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, cfd, &cev) == 0) {
            conns_.emplace(cfd, std::move(conn));
          } else {
            ::close(cfd);
          }
        }
      } else if (fd == wakeup_fd_) {
        uint64_t val = 0;
        while (::read(wakeup_fd_, &val, sizeof(val)) > 0) {}

        std::deque<std::pair<int, std::string>> local;
        {
          std::lock_guard<std::mutex> lk(resp_mu_);
          local.swap(ready_responses_);
        }
        for (auto& [target_fd, frame] : local) {
          auto it = conns_.find(target_fd);
          if (it == conns_.end() || it->second->closed) continue;
          it->second->write_queue.push_back(std::move(frame));
          epoll_event mod{};
          mod.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP;
          mod.data.fd = target_fd;
          ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, target_fd, &mod);
        }
      } else {
        auto it = conns_.find(fd);
        if (it == conns_.end()) continue;
        if (ev & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) {
          close_conn(fd);
          continue;
        }
        if (ev & EPOLLIN) {
          handle_readable(*it->second);
          if (it->second->closed) {
            close_conn(fd);
            continue;
          }
        }
        if (ev & EPOLLOUT) {
          handle_writable(*it->second);
          if (it->second->closed) {
            close_conn(fd);
            continue;
          }
        }
      }
    }
  }
  cleanup_fds();
}

void UdsServer::handle_readable(ConnState& conn) {
  std::array<char, 8192> buf{};
  while (true) {
    ssize_t n = ::recv(conn.fd, buf.data(), buf.size(), 0);
    if (n > 0) {
      conn.read_buf.append(buf.data(), static_cast<size_t>(n));
    } else if (n == 0) {
      conn.closed = true;
      return;
    } else {
      if (errno == EAGAIN || errno == EWOULDBLOCK) break;
      if (errno == EINTR) continue;
      conn.closed = true;
      return;
    }
  }

  while (true) {
    if (conn.reading_header) {
      if (conn.read_buf.size() < 4) break;
      const auto* p = reinterpret_cast<const uint8_t*>(conn.read_buf.data());
      uint32_t len = (static_cast<uint32_t>(p[0]) << 24) |
                     (static_cast<uint32_t>(p[1]) << 16) |
                     (static_cast<uint32_t>(p[2]) << 8) |
                     static_cast<uint32_t>(p[3]);
      if (len == 0 || len > cfg_.max_frame_bytes) {
        enqueue_response(conn.fd, make_frame(error_json("invalid or oversized frame")));
        conn.closed = true;
        return;
      }
      conn.expected_len = len;
      conn.read_buf.erase(0, 4);
      conn.reading_header = false;
    }

    if (!conn.reading_header) {
      if (conn.read_buf.size() < conn.expected_len) break;
      std::string payload = conn.read_buf.substr(0, conn.expected_len);
      conn.read_buf.erase(0, conn.expected_len);
      conn.reading_header = true;

      bool dropped = false;
      {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (task_queue_.size() >= cfg_.max_queue_depth) {
          dropped = true;
        } else {
          task_queue_.push_back(PendingTask{
              conn.fd, std::move(payload), std::chrono::steady_clock::now()});
        }
      }
      if (dropped) {
        enqueue_response(conn.fd, make_frame(error_json("server busy: queue full")));
      } else {
        queue_cv_.notify_one();
      }
    }
  }
}

void UdsServer::handle_writable(ConnState& conn) {
  while (!conn.write_queue.empty()) {
    const std::string& front = conn.write_queue.front();
    const char* ptr = front.data() + conn.write_offset;
    const size_t rem = front.size() - conn.write_offset;
    ssize_t n = ::send(conn.fd, ptr, rem, MSG_NOSIGNAL);
    if (n > 0) {
      conn.write_offset += static_cast<size_t>(n);
      if (conn.write_offset == front.size()) {
        conn.write_queue.pop_front();
        conn.write_offset = 0;
      }
    } else {
      if (errno == EAGAIN || errno == EWOULDBLOCK) return;
      if (errno == EINTR) continue;
      conn.closed = true;
      return;
    }
  }

  epoll_event mod{};
  mod.events = EPOLLIN | EPOLLRDHUP;
  mod.data.fd = conn.fd;
  ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, conn.fd, &mod);
}

void UdsServer::close_conn(int fd) {
  ::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
  ::close(fd);
  conns_.erase(fd);
}

void UdsServer::enqueue_response(int fd, std::string frame) {
  {
    std::lock_guard<std::mutex> lk(resp_mu_);
    ready_responses_.emplace_back(fd, std::move(frame));
  }
  notify_writer();
}

void UdsServer::notify_writer() {
  if (wakeup_fd_ >= 0) {
    uint64_t one = 1;
    (void)::write(wakeup_fd_, &one, sizeof(one));
  }
}

void UdsServer::worker_loop() {
  while (true) {
    PendingTask task;
    {
      std::unique_lock<std::mutex> lk(queue_mu_);
      queue_cv_.wait(lk, [&] {
        return !running_.load(std::memory_order_acquire) || !task_queue_.empty();
      });
      if (!running_.load(std::memory_order_acquire) && task_queue_.empty()) {
        return;
      }
      task = std::move(task_queue_.front());
      task_queue_.pop_front();
    }

    if (cfg_.queue_timeout_ms > 0) {
      auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - task.enqueued_at)
                        .count();
      if (waited > cfg_.queue_timeout_ms) {
        enqueue_response(task.fd, make_frame(error_json("queue timeout exceeded")));
        continue;
      }
    }

    std::string resp = process_request(task.payload);
    enqueue_response(task.fd, make_frame(resp));
  }
}

std::string UdsServer::process_request(const std::string& payload) {
  try {
    auto req = nlohmann::json::parse(payload);
    if (!req.is_object() || !req.contains("op") || !req["op"].is_string()) {
      return error_json("missing string 'op' field");
    }
    const std::string op = req["op"].get<std::string>();
    if (op == "health") {
      const auto& h = engine_->health();
      nlohmann::json res = {
          {"ok", true},
          {"model_name", h.model_name},
          {"model_sha256", h.model_sha256},
          {"vocab_sha256", h.vocab_sha256},
          {"runtime_version", h.runtime_version},
          {"dimension", h.dimension},
          {"max_seq_len", h.max_seq_len},
      };
      return res.dump();
    }
    if (op == "embed") {
      if (!req.contains("texts") || !req["texts"].is_array()) {
        return error_json("missing array 'texts' field");
      }
      std::vector<std::string> texts;
      texts.reserve(req["texts"].size());
      for (const auto& item : req["texts"]) {
        if (!item.is_string()) {
          return error_json("all 'texts' elements must be strings");
        }
        texts.push_back(item.get<std::string>());
      }
      auto vecs = engine_->embed(texts);
      nlohmann::json res = {{"ok", true}, {"embeddings", std::move(vecs)}};
      return res.dump();
    }
    return error_json("unknown op: " + op);
  } catch (const std::exception& e) {
    return error_json(e.what());
  }
}

void UdsServer::cleanup_fds() {
  for (auto& [fd, _] : conns_) {
    ::close(fd);
  }
  conns_.clear();

  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    ::unlink(cfg_.socket_path.c_str());
  }
  if (wakeup_fd_ >= 0) {
    ::close(wakeup_fd_);
    wakeup_fd_ = -1;
  }
  if (epoll_fd_ >= 0) {
    ::close(epoll_fd_);
    epoll_fd_ = -1;
  }
}

void UdsServer::stop() {
  if (!running_.exchange(false)) return;
  queue_cv_.notify_all();
  notify_writer();
  for (auto& t : worker_threads_) {
    if (t.joinable()) t.join();
  }
  worker_threads_.clear();
}

}  // namespace ceraa
