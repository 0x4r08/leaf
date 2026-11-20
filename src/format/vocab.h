#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace leaf::format {

class GgufFile;

class Vocab {
public:
    bool load(const GgufFile & file, std::string & error);

    std::vector<int32_t> encode(std::string_view text, bool add_bos, bool parse_special) const;
    std::string decode(const std::vector<int32_t> & ids) const;
    std::string token_text(int32_t id) const;

    int32_t n_vocab() const { return int32_t(tokens_.size()); }
    int32_t bos_id() const { return bos_; }
    int32_t eos_id() const { return eos_; }
    int32_t pad_id() const { return pad_; }
    int32_t unk_id() const { return unk_; }

private:
    std::vector<int32_t> encode_segment(std::string_view bytes) const;
    std::vector<std::pair<std::string, int32_t>> specials_;

    std::vector<std::string> tokens_;
    std::vector<uint8_t> types_;
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<std::string, int32_t> merges_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;

    int32_t bos_ = -1;
    int32_t eos_ = -1;
    int32_t pad_ = -1;
    int32_t unk_ = -1;
};

}  // namespace leaf::format
