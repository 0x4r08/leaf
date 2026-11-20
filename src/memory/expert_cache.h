#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace leaf::memory {

// Bounded host cache for routed expert tensors. Slots hold a copy of the
// gate/up/down triplet for one (layer, expert) pair and are evicted by
// frequency, which keeps the routing hot set resident between tokens.
class ExpertCache {
public:
    struct Entry {
        const uint8_t * gate = nullptr;
        const uint8_t * up = nullptr;
        const uint8_t * down = nullptr;
    };

    bool init(size_t bytes, size_t gate_bytes, size_t up_bytes, size_t down_bytes, std::string & error);
    Entry get(int layer, int expert,
              const uint8_t * gate, size_t gate_n,
              const uint8_t * up, size_t up_n,
              const uint8_t * down, size_t down_n);

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t slots() const { return slots_.size(); }
    size_t bytes() const { return pool_.size(); }
    bool enabled() const { return !slots_.empty(); }

private:
    struct Slot {
        bool used = false;
        int key = -1;
        uint32_t freq = 0;
        size_t gate_off = 0;
        size_t up_off = 0;
        size_t down_off = 0;
    };

    std::vector<uint8_t> pool_;
    std::vector<Slot> slots_;
    std::unordered_map<int, size_t> index_;
    size_t gate_bytes_ = 0;
    size_t up_bytes_ = 0;
    size_t down_bytes_ = 0;
    size_t slot_bytes_ = 0;
    size_t hits_ = 0;
    size_t misses_ = 0;
};

}  // namespace leaf::memory
