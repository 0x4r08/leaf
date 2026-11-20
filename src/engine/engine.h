#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "engine/state.h"

namespace leaf::engine {

class Engine {
public:
    static std::unique_ptr<Engine> create(const format::Model & model, const Config & config,
                                          std::string & error);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // Runs one token through the trunk and returns the logits.
    const float * eval(int32_t token, int32_t pos);

    // Runs a prompt chunk in one pass and returns logits for the last token.
    const float * prefill(const int32_t * tokens, int count, int start_pos);
    const std::vector<float> & logits() const;
    void reset();
    int32_t argmax() const;
    const Config & config() const;
    EngineState & state();

    struct Impl;

private:
    Engine();
    std::unique_ptr<Impl> impl_;
};

}  // namespace leaf::engine
