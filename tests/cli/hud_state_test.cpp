// Unit tests for the engine-native HUD state document: session
// classification, the live per-slot decode rates, and the baseline reset
// when a slot frees up (HudStateJson).
#include "src/cli/serve/hud_state.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "src/core/json.hpp"

namespace {

using gufo::json::Value;
using gufo::sampling::SamplingConfig;
using gufo::server::ChatRequest;
using gufo::server::HudStateJson;
using gufo::server::TextGenerationBackend;
using CancellationCheck = TextGenerationBackend::CancellationCheck;
using TokenCallback = TextGenerationBackend::TokenCallback;

/// Minimal backend: only the session pool carries live data.
class HudFakeBackend final : public TextGenerationBackend {
public:
  std::string model_id() const override { return "hud-fake"; }
  bool ready() const override { return true; }
  Result complete(std::string_view, std::size_t, const SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&, bool,
                  bool) override {
    return Result{};
  }
  Result chat(const ChatRequest&, std::size_t, const SamplingConfig&,
              const CancellationCheck&, const TokenCallback&) override {
    return Result{};
  }
  std::size_t count_tokens(std::string_view) const override { return 1; }
  std::uint32_t max_context() const override { return 4096; }
  std::vector<SessionState> session_states() const override { return slots; }
  std::vector<SessionState> slots;
};

TextGenerationBackend::SessionState MakeSlot(
    bool processing, std::size_t prompt, std::size_t processed,
    std::size_t cached, std::uint64_t generated, std::size_t remaining) {
  TextGenerationBackend::SessionState state;
  state.processing = processing;
  state.prompt_tokens = prompt;
  state.processed_prompt_tokens = processed;
  state.cached_prompt_tokens = cached;
  state.generated_tokens = generated;
  state.remaining_tokens = remaining;
  return state;
}

const Value* Slot(const Value& root, int index) {
  const Value* prom = root.find("prom");
  const Value* slots = prom != nullptr ? prom->find("sessions") : nullptr;
  if (slots == nullptr || !slots->is_array() ||
      slots->size() < static_cast<std::size_t>(index + 1)) {
    return nullptr;
  }
  return &slots->items()[static_cast<std::size_t>(index)];
}

bool NoRate(const Value* slot) {
  const Value* rate = slot->find("decode_tps");
  return rate == nullptr || rate->is_null();
}

void CheckBaselineAndStates(const HudFakeBackend& backend) {
  const auto state = HudStateJson(backend);
  const Value* model = state.find("model");
  const Value* prom = state.find("prom");
  assert(model != nullptr && prom != nullptr);
  assert(model->member_size("sessions", 0) == 3);
  assert(prom->member_size("reading", 0) == 1);
  assert(prom->member_size("generating", 0) == 1);
  const Value* s0 = Slot(state, 0);
  const Value* s1 = Slot(state, 1);
  const Value* s2 = Slot(state, 2);
  assert(s0 != nullptr && s1 != nullptr && s2 != nullptr);
  assert(s0->member_str("state") == "generating");
  assert(NoRate(s0));
  assert(s0->member_size("tokens", 0) == 100);
  assert(s1->member_str("state") == "reading");
  assert(NoRate(s1));
  assert(s2->member_str("state") == "idle");
  assert(s2->member_size("tokens", 0) == 0);
}

void CheckLiveRate(HudFakeBackend& backend) {
  // Second poll: slot 0 generated 30 more tokens since the first baseline.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  backend.slots[0].generated_tokens = 130;
  backend.slots[0].remaining_tokens = 870;
  const auto state = HudStateJson(backend);
  const Value* s0 = Slot(state, 0);
  assert(s0 != nullptr);
  const Value* rate = s0->find("decode_tps");
  assert(rate != nullptr && rate->is_number());
  // 30 tokens over roughly the sleep interval; tolerate CI scheduling.
  assert(rate->as_double() >= 5.0 && rate->as_double() <= 300.0);
  assert(s0->member_size("tokens", 0) == 130);
  const Value* s1 = Slot(state, 1);
  const Value* s2 = Slot(state, 2);
  assert(s1 != nullptr && s2 != nullptr);
  assert(NoRate(s1));
  assert(NoRate(s2));
}

void CheckIdleBaselineReset(HudFakeBackend& backend) {
  // Slot 0 frees up; the baseline must clear with it.
  backend.slots[0] = MakeSlot(false, 0, 0, 0, 0, 0);
  auto state = HudStateJson(backend);
  const Value* s0 = Slot(state, 0);
  assert(s0 != nullptr && s0->member_str("state") == "idle");

  // A new request on the same slot starts from a clean baseline: the first
  // tick reports no rate, the next diffs against its own counter only.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  backend.slots[0] = MakeSlot(true, 100, 100, 0, 5, 995);
  state = HudStateJson(backend);
  s0 = Slot(state, 0);
  assert(s0 != nullptr);
  assert(s0->member_str("state") == "generating");
  assert(NoRate(s0));

  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  backend.slots[0].generated_tokens = 25;
  backend.slots[0].remaining_tokens = 975;
  state = HudStateJson(backend);
  s0 = Slot(state, 0);
  assert(s0 != nullptr);
  const Value* rate = s0->find("decode_tps");
  assert(rate != nullptr && rate->is_number());
  // 20 tokens over roughly the sleep interval.
  assert(rate->as_double() >= 5.0 && rate->as_double() <= 200.0);
}

}  // namespace

int main() {
  HudFakeBackend backend;
  backend.slots = {
      MakeSlot(true, 100, 100, 0, 100, 900),  // generating
      MakeSlot(true, 500, 100, 0, 0, 400),    // reading: prefill in flight
      MakeSlot(false, 0, 0, 0, 0, 0),         // idle
  };
  CheckBaselineAndStates(backend);
  CheckLiveRate(backend);
  CheckIdleBaselineReset(backend);
  std::cout << "hud_state_test: all assertions passed\n";
  return 0;
}
