#pragma once

#include "models/common/qwen/vision/parameters.h"
#include "models/load_options.h"
#include "models/common/dflash/config.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <optional>
#include <vector>
#include <variant>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::qwen4 {

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max()))
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    return static_cast<std::int32_t>(value);
}

enum class MixerKind { Gdn, Qsa };

struct LayerConfig {
    MixerKind mixer;
    std::uint32_t state_index;
};

struct HcConfig {
    std::uint32_t streams, lowrank;
};

enum class GdnOutputGate { Sigmoid, Silu };

struct GdnConfig {
    std::uint32_t key_heads, value_heads, key_dim, value_dim, conv_width;
    GdnOutputGate output_gate_type;

    [[nodiscard]] std::uint64_t key_width() const { return std::uint64_t(key_heads) * key_dim; }

    [[nodiscard]] std::uint64_t value_width() const {
        return std::uint64_t(value_heads) * value_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct QsaConfig {
    std::uint32_t query_heads, kv_heads, head_dim;
    std::uint32_t index_heads, index_dim, compression, block_budget;
    float rope_theta;
    std::uint32_t index_kv_heads, rotary_dim;
    std::array<std::uint32_t, 3> rope_sections;
    bool rope_interleaved;

    [[nodiscard]] std::uint64_t query_width() const {
        return std::uint64_t(query_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t kv_width() const { return std::uint64_t(kv_heads) * head_dim; }

    [[nodiscard]] std::uint64_t index_query_width() const {
        return std::uint64_t(index_heads) * index_dim;
    }

    [[nodiscard]] std::uint64_t index_key_width() const {
        return std::uint64_t(index_kv_heads) * index_dim;
    }
};

struct DenseFfnConfig {
    std::uint32_t intermediate;
};

struct MoeConfig {
    std::uint32_t experts, top_k, intermediate, shared_intermediate;
};

struct PleConfig {
    std::uint32_t layer, shards, rows_per_shard;
    std::uint32_t embedding, ngram_size, heads_per_ngram, row_width, conv_width, dilation;

    [[nodiscard]] std::uint64_t history_columns() const {
        return std::uint64_t(conv_width - 1) * dilation;
    }
};

struct TextConfig {
    std::uint32_t hidden, vocabulary, max_context;
    float norm_epsilon;
    HcConfig hc;
    GdnConfig gdn;
    QsaConfig qsa;
    std::variant<DenseFfnConfig, MoeConfig> ffn;
    std::int32_t eos = 0;
    std::optional<PleConfig> ple;

    [[nodiscard]] bool is_moe() const { return std::holds_alternative<MoeConfig>(ffn); }

    [[nodiscard]] const DenseFfnConfig& dense_ffn() const { return std::get<DenseFfnConfig>(ffn); }

    [[nodiscard]] const MoeConfig& moe_ffn() const { return std::get<MoeConfig>(ffn); }

    [[nodiscard]] std::uint32_t sp_start_layer() const { return ple ? ple->layer : 0; }

    std::vector<LayerConfig> layers;
    std::uint32_t gdn_layers = 0, qsa_layers = 0;

    [[nodiscard]] std::uint64_t residual_width() const {
        return std::uint64_t(hidden) * hc.streams;
    }
};

struct LoopConfig {
    std::uint32_t core_begin, core_end, passes;
    std::vector<std::uint32_t> mixer_layers;
    std::uint32_t entry_rank, mixer_rank;
    // LoopEntryScale / LoopDeltaScale are ops enums; stored as bools to keep config free of ops.
    bool entry_rms_match = true; // false = ReferenceRms
    bool delta_rms_match = true; // false = Raw
    // Rows of the per-pass gate tables, and the pass counts the adapter trained with and allows.
    std::uint32_t gate_slots = 0, trained_passes = 0, max_passes = 0;
    // LoopCD-Hidden: weight (0: off), reference, RMS match and scope (stack or each stream).
    float cd_omega             = 0.0F;
    bool cd_reference_first    = true;
    bool cd_rms_match          = true;
    bool cd_per_stream         = true;
    // Per-visit state pools: the core layers carry one state per kind in pass 0 and one extra
    // state per kind and pass for every later pass of the looped run.
    std::uint32_t core_gdn = 0, core_qsa = 0;
    std::uint32_t gdn_visit_base = 0, qsa_visit_base = 0;
    // Per model layer: ordinal of its state within its kind in the core (no visit: 0).
    std::vector<std::uint32_t> visit_ordinal;

    [[nodiscard]] bool looping() const noexcept { return passes > 1; }
    [[nodiscard]] bool core(std::uint32_t layer) const noexcept {
        return layer >= core_begin && layer < core_end;
    }
    // The row of the pass and remaining-pass gate tables pass p (1..passes-1) reads.
    [[nodiscard]] std::uint32_t pass_slot(std::uint32_t pass) const noexcept {
        return slot(pass - 1);
    }
    [[nodiscard]] std::uint32_t remaining_slot(std::uint32_t pass) const noexcept {
        return slot(passes - 1 - pass);
    }

private:
    [[nodiscard]] std::uint32_t slot(std::uint32_t index) const noexcept {
        return std::min(index, std::min(gate_slots - 1, trained_passes - 2));
    }
};

struct Config {
    TextConfig text;
    std::optional<qwen::VisionConfig> vision;
    bool mtp = false;
    std::optional<dflash::Config> draft;
    std::optional<LoopConfig> loop;
};

[[nodiscard]] Config parse_config(const artifact::Directory&, const LoadOptions&);

} // namespace ninfer::models::qwen4
