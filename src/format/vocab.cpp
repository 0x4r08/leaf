#include "format/vocab.h"

#include <algorithm>
#include <climits>
#include <cstring>

#include "format/gguf.h"
#include "format/unicode.h"

namespace leaf::format {

namespace {

constexpr uint8_t kTokenNormal = 1;
constexpr uint8_t kTokenUnknown = 2;
constexpr uint8_t kTokenControl = 3;
constexpr uint8_t kTokenUserDefined = 4;
constexpr uint8_t kTokenUnused = 5;
constexpr uint8_t kTokenByte = 6;

std::string merge_key(const std::string & a, const std::string & b) {
    std::string key;
    key.reserve(a.size() + b.size() + 1);
    key += a;
    key.push_back('\x1f');
    key += b;
    return key;
}

}  // namespace

bool Vocab::load(const GgufFile & file, std::string & error) {
    const MetaValue * tokens = file.find("tokenizer.ggml.tokens");
    const MetaValue * types = file.find("tokenizer.ggml.token_type");
    const MetaValue * merges = file.find("tokenizer.ggml.merges");
    if (!tokens || tokens->kind != MetaValue::Kind::Array) {
        error = "model has no tokenizer.ggml.tokens array";
        return false;
    }
    if (!merges || merges->kind != MetaValue::Kind::Array) {
        error = "model has no tokenizer.ggml.merges array";
        return false;
    }

    tokens_.reserve(tokens->array.size());
    for (const MetaValue & v : tokens->array) {
        tokens_.push_back(v.str);
    }
    if (types && types->kind == MetaValue::Kind::Array && types->array.size() == tokens_.size()) {
        types_.reserve(types->array.size());
        for (const MetaValue & v : types->array) {
            types_.push_back(uint8_t(v.as_u64(kTokenNormal)));
        }
    } else {
        types_.assign(tokens_.size(), kTokenNormal);
    }

    ids_.reserve(tokens_.size() * 2);
    for (size_t i = 0; i < tokens_.size(); ++i) {
        ids_.emplace(tokens_[i], int32_t(i));
        if (types_[i] == kTokenControl || types_[i] == kTokenUserDefined) {
            specials_.emplace_back(tokens_[i], int32_t(i));
        }
    }
    std::sort(specials_.begin(), specials_.end(), [](const auto & a, const auto & b) {
        return a.first.size() > b.first.size();
    });

    merges_.reserve(merges->array.size() * 2);
    for (size_t i = 0; i < merges->array.size(); ++i) {
        const std::string & text = merges->array[i].str;
        const size_t space = text.find(' ');
        if (space == std::string::npos) {
            continue;
        }
        const std::string key = merge_key(text.substr(0, space), text.substr(space + 1));
        merges_.emplace(key, int32_t(i));
    }

    auto read_id = [&](const char * key, int32_t & out) {
        int64_t v = 0;
        if (file.get_i64(key, v)) {
            out = int32_t(v);
        }
    };
    read_id("tokenizer.ggml.bos_token_id", bos_);
    read_id("tokenizer.ggml.eos_token_id", eos_);
    read_id("tokenizer.ggml.padding_token_id", pad_);
    read_id("tokenizer.ggml.unknown_token_id", unk_);
    if (bos_ < 0) bos_ = eos_;
    if (eos_ < 0) eos_ = int32_t(tokens_.size()) - 1;

    if (tokens_.empty()) {
        error = "empty vocabulary";
        return false;
    }
    return true;
}

std::string Vocab::token_text(int32_t id) const {
    if (id < 0 || size_t(id) >= tokens_.size()) {
        return {};
    }
    return tokens_[size_t(id)];
}

std::string Vocab::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || size_t(id) >= tokens_.size()) {
            continue;
        }
        out += unicode_to_bytes(tokens_[size_t(id)]);
    }
    return out;
}

std::vector<int32_t> Vocab::encode_segment(std::string_view bytes) const {
    if (bytes.empty()) {
        return {};
    }
    const std::string word = bytes_to_unicode(bytes);
    const auto cpts = utf8_decode(word);

    std::vector<std::string> syms;
    syms.reserve(cpts.size());
    for (uint32_t cp : cpts) {
        syms.push_back(utf8_encode(cp));
    }

    while (syms.size() > 1) {
        int32_t best_rank = INT32_MAX;
        size_t best_at = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const auto it = merges_.find(merge_key(syms[i], syms[i + 1]));
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_at = i;
            }
        }
        if (best_rank == INT32_MAX) {
            break;
        }
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size()) {
                const auto it = merges_.find(merge_key(syms[i], syms[i + 1]));
                if (it != merges_.end() && it->second == best_rank) {
                    next.push_back(syms[i] + syms[i + 1]);
                    i += 2;
                    continue;
                }
            }
            next.push_back(std::move(syms[i]));
            ++i;
        }
        syms = std::move(next);
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const std::string & sym : syms) {
        const auto it = ids_.find(sym);
        if (it != ids_.end()) {
            ids.push_back(it->second);
            continue;
        }
        // Fall back to individual bytes of this symbol.
        const std::string raw = unicode_to_bytes(sym);
        for (unsigned char b : raw) {
            const char bc = char(b);
            const std::string single = bytes_to_unicode(std::string_view(&bc, 1));
            const auto bit = ids_.find(single);
            if (bit != ids_.end()) {
                ids.push_back(bit->second);
            }
        }
    }
    return ids;
}

std::vector<int32_t> Vocab::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos && bos_ >= 0) {
        out.push_back(bos_);
    }

    size_t pos = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (parse_special) {
            for (const auto & [tok, id] : specials_) {
                if (tok.size() <= text.size() - pos &&
                    std::memcmp(text.data() + pos, tok.data(), tok.size()) == 0) {
                    out.push_back(id);
                    pos += tok.size();
                    matched = true;
                    break;
                }
            }
        }
        if (matched) {
            continue;
        }

        // Find the next special token, then encode the plain run before it.
        size_t next_special = text.size();
        if (parse_special) {
            for (const auto & [tok, id] : specials_) {
                const size_t at = text.find(tok, pos);
                if (at != std::string_view::npos && at < next_special) {
                    next_special = at;
                }
            }
        }

        const std::string_view run = text.substr(pos, next_special - pos);
        const auto spans = pretokenize_qwen35(run);
        for (const auto & [begin, end] : spans) {
            const std::string_view piece = run.substr(begin, end - begin);
            const std::string cache_key(piece);
            auto it = cache_.find(cache_key);
            if (it != cache_.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                continue;
            }
            std::vector<int32_t> ids = encode_segment(piece);
            if (ids.empty()) {
                // Last resort: emit one token per byte from the byte alphabet.
                for (unsigned char b : piece) {
                    const std::string sym = bytes_to_unicode(std::string_view(reinterpret_cast<const char *>(&b), 1));
                    const auto bit = ids_.find(sym);
                    if (bit != ids_.end()) {
                        ids.push_back(bit->second);
                    }
                }
            }
            if (cache_.size() > 65536) {
                cache_.clear();
            }
            cache_.emplace(cache_key, ids);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        pos = next_special;
    }

    return out;
}

}  // namespace leaf::format
