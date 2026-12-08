#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ceraa {

struct TokenizedInput {
  std::vector<int64_t> input_ids;
  std::vector<int64_t> attention_mask;
  std::vector<int64_t> token_type_ids;
  bool empty_content = false;
};

class WordPieceTokenizer {
 public:
  static constexpr size_t kDefaultMaxSeqLen = 512;
  static constexpr size_t kDefaultMaxInputBytes = 65536;
  static constexpr size_t kMaxWordCodepoints = 100;

  WordPieceTokenizer() = default;

  void load_vocab(const std::string& vocab_path);

  TokenizedInput encode(
      std::string_view text,
      size_t max_seq_len = kDefaultMaxSeqLen,
      size_t max_input_bytes = kDefaultMaxInputBytes) const;

  size_t vocab_size() const noexcept { return vocab_.size(); }
  int64_t pad_id() const noexcept { return pad_id_; }
  int64_t cls_id() const noexcept { return cls_id_; }
  int64_t sep_id() const noexcept { return sep_id_; }
  int64_t unk_id() const noexcept { return unk_id_; }

 private:
  std::vector<uint32_t> decode_utf8_safe(std::string_view text, size_t max_bytes) const;
  std::vector<std::string> basic_tokenize(const std::vector<uint32_t>& codepoints) const;
  void wordpiece_tokenize(const std::string& token, std::vector<int64_t>& out_ids) const;

  std::unordered_map<std::string, int64_t> vocab_;
  int64_t pad_id_ = 0;
  int64_t unk_id_ = 100;
  int64_t cls_id_ = 101;
  int64_t sep_id_ = 102;
};

}  // namespace ceraa
