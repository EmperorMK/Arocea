#include "ceraa_embed/tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "ceraa_embed/unicode_tables.hpp"

namespace ceraa {
namespace {

template <typename Array>
bool in_ranges(const Array& ranges, uint32_t cp) {
  auto it = std::upper_bound(
      ranges.begin(), ranges.end(), cp,
      [](uint32_t val, const unicode::Range& r) { return val < r.first; });
  if (it == ranges.begin()) return false;
  --it;
  return cp <= it->last;
}

bool is_cjk(uint32_t cp) {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
         (cp >= 0x3400u && cp <= 0x4DBFu) ||
         (cp >= 0x20000u && cp <= 0x2A6DFu) ||
         (cp >= 0x2A700u && cp <= 0x2B73Fu) ||
         (cp >= 0x2B740u && cp <= 0x2B81Fu) ||
         (cp >= 0x2B820u && cp <= 0x2CEAFu) ||
         (cp >= 0xF900u && cp <= 0xFAFFu) ||
         (cp >= 0x2F800u && cp <= 0x2FA1Fu);
}

bool is_whitespace(uint32_t cp) {
  return in_ranges(unicode::kWhitespaceRanges, cp);
}

bool is_control(uint32_t cp) {
  return in_ranges(unicode::kControlRanges, cp);
}

bool is_punctuation(uint32_t cp) {
  return in_ranges(unicode::kPunctRanges, cp);
}

void append_utf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

size_t utf8_codepoint_len(std::string_view s) {
  size_t count = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0u) != 0x80u) ++count;
  }
  return count;
}

void normalize_codepoint(uint32_t cp, std::vector<uint32_t>& out) {
  if (cp < 0x80u) {
    if (cp >= 'A' && cp <= 'Z') cp += 32u;
    out.push_back(cp);
    return;
  }
  // Hangul syllable algorithmic NFD decomposition (0xAC00..0xD7A3)
  if (cp >= 0xAC00u && cp <= 0xD7A3u) {
    uint32_t s_index = cp - 0xAC00u;
    uint32_t l = 0x1100u + s_index / 588u;
    uint32_t v = 0x1161u + (s_index % 588u) / 28u;
    uint32_t t = s_index % 28u;
    out.push_back(l);
    out.push_back(v);
    if (t > 0) out.push_back(0x11A7u + t);
    return;
  }

  const auto& tbl = unicode::kLowerNfdStripMn;
  auto it = std::lower_bound(
      tbl.begin(), tbl.end(), cp,
      [](const unicode::NfdEntry& e, uint32_t key) { return e.cp < key; });
  if (it != tbl.end() && it->cp == cp) {
    if (it->out0 != 0) out.push_back(it->out0);
    if (it->out1 != 0) out.push_back(it->out1);
    if (it->out2 != 0) out.push_back(it->out2);
    return;
  }
  out.push_back(cp);
}

}  // namespace

void WordPieceTokenizer::load_vocab(const std::string& vocab_path) {
  std::ifstream ifs(vocab_path);
  if (!ifs) {
    throw std::runtime_error("Failed to open vocab.txt: " + vocab_path);
  }
  vocab_.clear();
  std::string line;
  int64_t idx = 0;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    vocab_.emplace(std::move(line), idx++);
  }
  if (vocab_.empty()) {
    throw std::runtime_error("Loaded empty vocabulary from: " + vocab_path);
  }
  auto find_or = [&](const char* tok, int64_t fallback) {
    auto it = vocab_.find(tok);
    return it != vocab_.end() ? it->second : fallback;
  };
  pad_id_ = find_or("[PAD]", 0);
  unk_id_ = find_or("[UNK]", 100);
  cls_id_ = find_or("[CLS]", 101);
  sep_id_ = find_or("[SEP]", 102);
}

std::vector<uint32_t> WordPieceTokenizer::decode_utf8_safe(
    std::string_view text, size_t max_bytes) const {
  const size_t limit = std::min(text.size(), max_bytes);
  std::vector<uint32_t> cps;
  cps.reserve(limit);

  size_t i = 0;
  while (i < limit) {
    uint8_t b0 = static_cast<uint8_t>(text[i]);
    if (b0 < 0x80u) {
      cps.push_back(b0);
      ++i;
      continue;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
      if (i + 1 < limit) {
        uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
          uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
          if (cp >= 0x80u) {
            cps.push_back(cp);
            i += 2;
            continue;
          }
        }
      }
      cps.push_back(0xFFFDu);
      ++i;
      continue;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
      if (i + 2 < limit) {
        uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
        uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
          uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
          if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
            cps.push_back(cp);
            i += 3;
            continue;
          }
        }
      }
      cps.push_back(0xFFFDu);
      ++i;
      continue;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
      if (i + 3 < limit) {
        uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
        uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
        uint8_t b3 = static_cast<uint8_t>(text[i + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
          uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                        ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
          if (cp >= 0x10000u && cp <= 0x10FFFFu) {
            cps.push_back(cp);
            i += 4;
            continue;
          }
        }
      }
      cps.push_back(0xFFFDu);
      ++i;
      continue;
    }
    // Invalid leading UTF-8 byte
    cps.push_back(0xFFFDu);
    ++i;
  }
  return cps;
}

std::vector<std::string> WordPieceTokenizer::basic_tokenize(
    const std::vector<uint32_t>& raw_cps) const {
  // 1. clean_text + handle_chinese_chars
  std::vector<uint32_t> cleaned;
  cleaned.reserve(raw_cps.size() * 2);
  for (uint32_t cp : raw_cps) {
    if (cp == 0u || cp == 0xFFFDu || is_control(cp)) {
      continue;
    }
    if (is_whitespace(cp)) {
      cleaned.push_back(' ');
    } else if (is_cjk(cp)) {
      cleaned.push_back(' ');
      cleaned.push_back(cp);
      cleaned.push_back(' ');
    } else {
      cleaned.push_back(cp);
    }
  }

  // 2. Whitespace split -> lowercase + NFD + strip Mn -> punctuation split
  std::vector<std::string> tokens;
  std::vector<uint32_t> norm_buf;
  norm_buf.reserve(64);

  auto flush_word = [&](const std::vector<uint32_t>& word_cps) {
    norm_buf.clear();
    for (uint32_t cp : word_cps) {
      normalize_codepoint(cp, norm_buf);
    }
    std::string cur;
    for (uint32_t cp : norm_buf) {
      if (is_punctuation(cp)) {
        if (!cur.empty()) {
          tokens.push_back(std::move(cur));
          cur.clear();
        }
        std::string p;
        append_utf8(cp, p);
        tokens.push_back(std::move(p));
      } else if (!is_whitespace(cp) && !is_control(cp) && cp != 0u && cp != 0xFFFDu) {
        append_utf8(cp, cur);
      }
    }
    if (!cur.empty()) {
      tokens.push_back(std::move(cur));
    }
  };

  std::vector<uint32_t> word;
  for (uint32_t cp : cleaned) {
    if (cp == ' ') {
      if (!word.empty()) {
        flush_word(word);
        word.clear();
      }
    } else {
      word.push_back(cp);
    }
  }
  if (!word.empty()) {
    flush_word(word);
  }
  return tokens;
}

void WordPieceTokenizer::wordpiece_tokenize(
    const std::string& token, std::vector<int64_t>& out_ids) const {
  if (utf8_codepoint_len(token) > kMaxWordCodepoints) {
    out_ids.push_back(unk_id_);
    return;
  }

  // Build UTF-8 byte boundary offsets so substrings always align on codepoints.
  std::vector<size_t> boundaries;
  boundaries.reserve(token.size() + 1);
  for (size_t i = 0; i < token.size(); ++i) {
    if ((static_cast<uint8_t>(token[i]) & 0xC0u) != 0x80u) {
      boundaries.push_back(i);
    }
  }
  boundaries.push_back(token.size());

  std::vector<int64_t> sub_ids;
  size_t start_cp = 0;
  const size_t total_cps = boundaries.size() - 1;
  std::string candidate;

  while (start_cp < total_cps) {
    size_t end_cp = total_cps;
    int64_t matched_id = -1;

    while (start_cp < end_cp) {
      size_t byte_start = boundaries[start_cp];
      size_t byte_end = boundaries[end_cp];
      candidate.clear();
      if (start_cp > 0) {
        candidate.append("##");
      }
      candidate.append(token.data() + byte_start, byte_end - byte_start);
      auto it = vocab_.find(candidate);
      if (it != vocab_.end()) {
        matched_id = it->second;
        break;
      }
      --end_cp;
    }

    if (matched_id < 0) {
      out_ids.push_back(unk_id_);
      return;
    }
    sub_ids.push_back(matched_id);
    start_cp = end_cp;
  }

  out_ids.insert(out_ids.end(), sub_ids.begin(), sub_ids.end());
}

TokenizedInput WordPieceTokenizer::encode(
    std::string_view text, size_t max_seq_len, size_t max_input_bytes) const {
  if (max_seq_len < 2) {
    throw std::invalid_argument("max_seq_len must be >= 2");
  }
  const size_t max_content_tokens = max_seq_len - 2;

  auto raw_cps = decode_utf8_safe(text, max_input_bytes);
  auto basic = basic_tokenize(raw_cps);

  std::vector<int64_t> content_ids;
  content_ids.reserve(std::min<size_t>(basic.size() * 2, max_content_tokens));
  for (const auto& tok : basic) {
    wordpiece_tokenize(tok, content_ids);
    if (content_ids.size() >= max_content_tokens) {
      content_ids.resize(max_content_tokens);
      break;
    }
  }

  TokenizedInput out;
  if (content_ids.empty()) {
    out.empty_content = true;
    return out;
  }

  const size_t seq_len = content_ids.size() + 2;
  out.input_ids.reserve(seq_len);
  out.attention_mask.assign(seq_len, 1);
  out.token_type_ids.assign(seq_len, 0);

  out.input_ids.push_back(cls_id_);
  out.input_ids.insert(out.input_ids.end(), content_ids.begin(), content_ids.end());
  out.input_ids.push_back(sep_id_);
  return out;
}

}  // namespace ceraa
