#include "format/unicode.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace leaf::format {

namespace {

struct UnicodeRange {
    uint32_t first;
    uint16_t flags;
};

#include "format/unicode_tables.inc"

uint32_t lower_ascii_or_self(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') {
        return cp + 32;
    }
    return cp;
}

std::array<uint32_t, 256> make_byte_to_cp() {
    std::array<uint32_t, 256> table{};
    std::array<bool, 256> used{};
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (printable) {
            table[size_t(b)] = uint32_t(b);
            used[size_t(b)] = true;
        }
    }
    for (int b = 0; b < 256; ++b) {
        if (!used[size_t(b)]) {
            table[size_t(b)] = next++;
        }
    }
    return table;
}

const std::array<uint32_t, 256> & byte_to_cp() {
    static const std::array<uint32_t, 256> table = make_byte_to_cp();
    return table;
}

}  // namespace

CptFlags codepoint_flags(uint32_t cp) {
    if (cp >= 0x110000) {
        return {};
    }
    size_t lo = 0;
    size_t hi = kUnicodeFlagRangeCount;
    while (lo + 1 < hi) {
        const size_t mid = (lo + hi) / 2;
        if (kUnicodeFlagRanges[mid].first <= cp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return CptFlags{kUnicodeFlagRanges[lo].flags};
}

uint32_t codepoint_to_lower(uint32_t cp) {
    return lower_ascii_or_self(cp);
}

std::string utf8_encode(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(char(cp));
    } else if (cp < 0x800) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
    return out;
}

size_t utf8_codepoint_length(uint8_t lead) {
    if (lead < 0x80) return 1;
    if ((lead >> 5) == 0x6) return 2;
    if ((lead >> 4) == 0xE) return 3;
    if ((lead >> 3) == 0x1E) return 4;
    return 1;
}

std::vector<uint32_t> utf8_decode(std::string_view text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const uint8_t c = uint8_t(text[i]);
        const size_t n = utf8_codepoint_length(c);
        if (i + n > text.size()) {
            out.push_back(0xFFFD);
            break;
        }
        uint32_t cp = 0;
        if (n == 1) {
            cp = c;
        } else if (n == 2) {
            cp = (uint32_t(c & 0x1F) << 6) | uint32_t(uint8_t(text[i + 1]) & 0x3F);
        } else if (n == 3) {
            cp = (uint32_t(c & 0x0F) << 12) | (uint32_t(uint8_t(text[i + 1]) & 0x3F) << 6) |
                 uint32_t(uint8_t(text[i + 2]) & 0x3F);
        } else {
            cp = (uint32_t(c & 0x07) << 18) | (uint32_t(uint8_t(text[i + 1]) & 0x3F) << 12) |
                 (uint32_t(uint8_t(text[i + 2]) & 0x3F) << 6) | uint32_t(uint8_t(text[i + 3]) & 0x3F);
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string bytes_to_unicode(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size() * 2);
    const auto & table = byte_to_cp();
    for (unsigned char b : bytes) {
        out += utf8_encode(table[b]);
    }
    return out;
}

std::string unicode_to_bytes(std::string_view text) {
    static const std::array<int16_t, 0x110000> reverse = [] {
        std::array<int16_t, 0x110000> map{};
        map.fill(-1);
        const auto & table = byte_to_cp();
        for (int b = 0; b < 256; ++b) {
            map[table[size_t(b)]] = int16_t(b);
        }
        return map;
    }();

    std::string out;
    const auto cpts = utf8_decode(text);
    for (uint32_t cp : cpts) {
        if (cp < reverse.size() && reverse[cp] >= 0) {
            out.push_back(char(reverse[cp]));
        } else {
            out += utf8_encode(cp);
        }
    }
    return out;
}

std::vector<std::pair<size_t, size_t>> pretokenize_qwen35(std::string_view text) {
    const auto cpts = utf8_decode(text);
    const size_t n = cpts.size();

    // Byte offset of every codepoint, plus one past the end.
    std::vector<size_t> byte_at(n + 1, text.size());
    {
        size_t off = 0;
        for (size_t i = 0; i < n; ++i) {
            byte_at[i] = off;
            off += utf8_encode(cpts[i]).size();
        }
        byte_at[n] = text.size();
    }

    constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;
    auto get_cpt = [&](size_t pos) -> uint32_t {
        return pos < n ? cpts[pos] : kOutOfRange;
    };
    auto get_flags = [&](size_t pos) -> CptFlags {
        return pos < n ? codepoint_flags(cpts[pos]) : CptFlags{};
    };

    std::vector<std::pair<size_t, size_t>> spans;
    size_t prev_end = 0;
    auto add_token = [&](size_t end) {
        if (end > prev_end) {
            spans.emplace_back(byte_at[prev_end], byte_at[end]);
        }
        prev_end = end;
    };

    for (size_t pos = 0; pos < n;) {
        const uint32_t cpt = get_cpt(pos);
        const CptFlags flags = get_flags(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < n) {
            const uint32_t c1 = codepoint_to_lower(get_cpt(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                add_token(pos);
                continue;
            }
            if (pos + 2 < n) {
                const uint32_t c2 = codepoint_to_lower(get_cpt(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    add_token(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || flags.is_number())) {
            const CptFlags next = get_flags(pos + 1);
            if (flags.is_letter() || flags.is_accent_mark() || next.is_accent_mark() || next.is_letter()) {
                ++pos;
                while (get_flags(pos).is_letter() || get_flags(pos).is_accent_mark()) {
                    ++pos;
                }
                add_token(pos);
                continue;
            }
        }

        // \p{N}
        if (flags.is_number()) {
            ++pos;
            add_token(pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        CptFlags f2 = (cpt == ' ') ? get_flags(pos + 1) : flags;
        auto is_wordish = [](const CptFlags & f) {
            return f.is_whitespace() || f.is_letter() || f.is_accent_mark() || f.is_number();
        };
        if (!is_wordish(f2) && f2.raw != 0) {
            pos += (cpt == ' ') ? 1 : 0;
            while (!is_wordish(f2) && f2.raw != 0) {
                f2 = get_flags(++pos);
            }
            uint32_t c2 = get_cpt(pos);
            while (c2 == '\r' || c2 == '\n') {
                c2 = get_cpt(++pos);
            }
            add_token(pos);
            continue;
        }

        size_t n_ws = 0;
        size_t last_end_r_or_n = 0;
        while (get_flags(pos + n_ws).is_whitespace()) {
            const uint32_t c2 = get_cpt(pos + n_ws);
            if (c2 == '\r' || c2 == '\n') {
                last_end_r_or_n = pos + n_ws + 1;
            }
            ++n_ws;
        }

        // \s*[\r\n]+
        if (last_end_r_or_n > 0) {
            pos = last_end_r_or_n;
            add_token(pos);
            continue;
        }

        // \s+(?!\S)
        if (n_ws > 1 && get_cpt(pos + n_ws) != kOutOfRange) {
            pos += n_ws - 1;
            add_token(pos);
            continue;
        }

        // \s+
        if (n_ws > 0) {
            pos += n_ws;
            add_token(pos);
            continue;
        }

        ++pos;
        add_token(pos);
    }

    return spans;
}

}  // namespace leaf::format
