#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace leaf::format {

struct CptFlags {
    uint16_t raw = 0;

    bool is_number() const { return (raw & 0x0002) != 0; }
    bool is_letter() const { return (raw & 0x0004) != 0; }
    bool is_separator() const { return (raw & 0x0008) != 0; }
    bool is_accent_mark() const { return (raw & 0x0010) != 0; }
    bool is_punctuation() const { return (raw & 0x0020) != 0; }
    bool is_symbol() const { return (raw & 0x0040) != 0; }
    bool is_control() const { return (raw & 0x0080) != 0; }
    bool is_whitespace() const { return (raw & 0x0100) != 0; }
    bool is_lowercase() const { return (raw & 0x0200) != 0; }
    bool is_uppercase() const { return (raw & 0x0400) != 0; }
};

CptFlags codepoint_flags(uint32_t cp);
uint32_t codepoint_to_lower(uint32_t cp);

std::string utf8_encode(uint32_t cp);
std::vector<uint32_t> utf8_decode(std::string_view text);
size_t utf8_codepoint_length(uint8_t lead);

// Split a plain text segment with the tokenizer pre-tokenization rules.
// Returns byte ranges into the original text.
std::vector<std::pair<size_t, size_t>> pretokenize_qwen35(std::string_view text);

// Byte-level BPE alphabet mapping, standard GPT-2 construction.
std::string bytes_to_unicode(std::string_view bytes);
std::string unicode_to_bytes(std::string_view text);

}  // namespace leaf::format
