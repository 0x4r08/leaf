#include "memory/expert_cache.h"

#include <algorithm>
#include <cstring>

namespace leaf::memory {

bool ExpertCache::init(size_t bytes, size_t gate_bytes, size_t up_bytes, size_t down_bytes,
                       std::string & error) {
    gate_bytes_ = gate_bytes;
    up_bytes_ = up_bytes;
    down_bytes_ = down_bytes;
    slot_bytes_ = gate_bytes + up_bytes + down_bytes;
    if (slot_bytes_ == 0 || bytes < slot_bytes_) {
        error = "expert cache budget is smaller than one expert";
        return false;
    }
    size_t count = bytes / slot_bytes_;
    count = std::max<size_t>(1, std::min<size_t>(count, 16384));
    pool_.assign(count * slot_bytes_, 0);
    slots_.assign(count, Slot{});
    index_.reserve(count * 2);
    return true;
}

ExpertCache::Entry ExpertCache::get(int layer, int expert,
                                    const uint8_t * gate, size_t gate_n,
                                    const uint8_t * up, size_t up_n,
                                    const uint8_t * down, size_t down_n) {
    const int key = layer * 4096 + expert;
    const auto it = index_.find(key);
    if (it != index_.end()) {
        Slot & s = slots_[it->second];
        if (s.freq < 0xFFFFFFFFu) ++s.freq;
        ++hits_;
        const uint8_t * base = pool_.data() + it->second * slot_bytes_;
        return {base + s.gate_off, base + s.up_off, base + s.down_off};
    }

    ++misses_;
    size_t victim = 0;
    uint32_t best = 0xFFFFFFFFu;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i].used) {
            victim = i;
            best = 0;
            break;
        }
        if (slots_[i].freq < best) {
            best = slots_[i].freq;
            victim = i;
        }
    }
    Slot & s = slots_[victim];
    if (s.used && s.key >= 0) {
        index_.erase(s.key);
    }
    s.used = true;
    s.key = key;
    s.freq = 1;
    s.gate_off = 0;
    s.up_off = gate_bytes_;
    s.down_off = gate_bytes_ + up_bytes_;
    uint8_t * base = pool_.data() + victim * slot_bytes_;
    std::memcpy(base + s.gate_off, gate, std::min(gate_n, gate_bytes_));
    std::memcpy(base + s.up_off, up, std::min(up_n, up_bytes_));
    std::memcpy(base + s.down_off, down, std::min(down_n, down_bytes_));
    index_[key] = victim;
    return {base + s.gate_off, base + s.up_off, base + s.down_off};
}

}  // namespace leaf::memory
