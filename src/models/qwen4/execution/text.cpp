#include "models/qwen4/execution/text.h"
#include <cstdio>
#include <cstdlib>
#include "models/qwen4/execution/ffn.h"
#include "models/qwen4/execution/gdn.h"
#include "models/qwen4/execution/qsa.h"
#include "models/qwen4/execution/ple.h"
#include "core/transfer.h"
#include "core/nvtx.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/loop.h"
#include "ninfer/ops/cast.h"
#include <array>

namespace ninfer::models::qwen4::execution {

TextRun::TextRun(const Parameters& p, TextExecution execution, BatchView batch, StateUpdate update,
                 CudaExecutionView cuda)
    : parameters_(p), execution_(execution), batch_(batch), update_(update), cuda_(cuda),
      partition_(sequence_update(update) ? sequence_parallel_policy(p.profile->local.size)
                                               .partition(batch.tokens, p.profile->local.rank)
                                         : TokenPartition(batch.tokens * batch.batch)),
      scope_(execution.workspace.scope()),
      roots_(workspace::roots(execution.workspace, p.profile->config.text,
                              batch.tokens * batch.batch, partition_.padded,
                              p.profile->config.loop ? &*p.profile->config.loop : nullptr)),
      expert_activity_(execution.experts ? execution.experts->begin(batch.tokens * batch.batch,
                                                                    batch.active_tokens)
                                         : std::nullopt) {
    if (batch.tokens <= 0 || batch.batch < 1 || (sequence_update(update) && batch.batch != 1) ||
        (std::holds_alternative<StepUpdate>(update) && batch.tokens != 1) ||
        (std::holds_alternative<VerifyRecords>(update) && batch.tokens < 2))
        throw std::invalid_argument("invalid Qwen4 sequence/step window");
    if (partition_.split() && !execution_.parallel)
        throw std::invalid_argument("Qwen4 sequence partition requires its parallel group");
    partition_.clear_padding(roots_.exchange_input, 1, cuda_);
    partition_.clear_padding(roots_.exchange_output, 1, cuda_);
}

bool TextRun::needs_attention_mix(std::uint32_t i) const {
    const auto& config = parameters_.profile->config.text;
    return i == 0 || (config.ple && i == config.ple->layer);
}

void TextRun::mix(const HcParameters& p, Tensor& injection) {
    auto input = partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
    {
        auto scratch = execution_.workspace.scope();
        ops::hc_mix(roots_.normalized, p.mix, execution_.workspace, input, injection, cuda_);
    }
    if (partitioned_) {
        const auto local = partition_.exchange(roots_.exchange_input, 1);
        execution_.parallel->gather(local, roots_.exchange_input, cuda_);
    }
}

void TextRun::combine_mix(const Tensor& output, const Tensor& previous_injection,
                          const HcParameters& next, Tensor& next_injection) {
    auto input = partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
    {
        auto scratch = execution_.workspace.scope();
        ops::hc_combine_norm_mix(roots_.residual, output, previous_injection, next.norm,
                                 parameters_.profile->config.text.norm_epsilon, next.mix,
                                 execution_.workspace, roots_.residual, input, next_injection,
                                 cuda_);
    }
    if (partitioned_) {
        const auto local = partition_.exchange(roots_.exchange_input, 1);
        execution_.parallel->gather(local, roots_.exchange_input, cuda_);
    }
}

Tensor TextRun::reduce_output() {
    if (partitioned_) {
        auto local = partition_.exchange(roots_.exchange_output, 1);
        execution_.parallel->sum_scatter(roots_.exchange_output, local, cuda_);
        return partition_.local(roots_.exchange_output, 1);
    }
    if (execution_.parallel) execution_.parallel->sum(roots_.output, cuda_);
    return roots_.output;
}

void TextRun::stem(std::optional<models::vision::EmbeddingView> visual) {
    const auto& p = parameters_.text;
    ops::embedding(batch_.ids.view({batch_.tokens * batch_.batch}), p.embedding, roots_.input,
                   cuda_);
    if (visual)
        for (const auto& slice : visual->slices)
            ops::scatter(slice.features, slice.columns, roots_.input, cuda_);
    ops::hc_expand_norm(roots_.input, p.layers.front().attention_hc.norm,
                        parameters_.profile->config.text.norm_epsilon, roots_.residual,
                        roots_.normalized, cuda_);
}

bool TextRun::advance_layer(std::uint32_t i) {
    const nvtx::ScopedRange range(nvtx::Name::TextLayer, nvtx::Category::Runtime, i);
    const auto& p = parameters_.text.layers[i];
    if (waiting_moe_) {
        if (!execution_.experts->poll()) return false;
        waiting_moe_ = false;
    } else {
        if (execution_.experts &&
            !execution_.experts->try_before_layer(std::get<moe::Parameters>(p.ffn).bank))
            return false;
        mixer(i);
        if (execution_.experts) {
            const auto valid = std::holds_alternative<PackedPrefillState>(update_)
                                   ? Tensor{}
                                   : batch_.valid_columns;
            if (!execution_.experts->start(std::get<moe::Parameters>(p.ffn).bank, roots_.input,
                                           roots_.output, {valid, batch_.tokens},
                                           execution_.workspace, {})) {
                waiting_moe_ = true;
                return false;
            }
        } else
            resident_ffn(i);
    }
    combine(i);
    return true;
}

QsaRun TextRun::local_qsa(std::uint32_t i) {
    const auto slot   = state_slot(i);
    const auto& p     = parameters_.text.layers[i];
    auto& arena       = execution_.workspace;
    ops::QsaRawRecordWriteView records;
    if (std::holds_alternative<VerifyRecords>(update_)) {
        records = {
            execution_.qsa_raw_records.slice(3, slot, 1).slice(2, 0, batch_.batch),
            execution_.qsa_coordinate_records.slice(3, slot, 1)
                .slice(2, 0, batch_.batch),
            batch_.record_offsets};
    }
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.main_tail(slot,
                                                                       batch_.destination_offsets)};
    return QsaRun(roots_.input, parameters_.profile->local.qsa, std::get<QsaParameters>(p.mixer),
                  batch_, execution_.states.main_tail(slot, batch_.source_offsets),
                  after, execution_.cache.layer(slot), records, roots_.output, arena,
                  cuda_, std::get_if<PackedPrefillState>(&update_));
}

void TextRun::mixer(std::uint32_t i, const QsaSubmit& submit) {
    const auto& config = parameters_.profile->config.text;
    const auto& p      = parameters_.text.layers[i];
    if (needs_attention_mix(i)) mix(p.attention_hc, roots_.attention_injection);
    if (execution_.features.data) {
        const auto slot = parameters_.profile->text.feature_slots[i];
        if (slot >= 0) {
            const auto width = std::size_t(roots_.input.ne[0]) * sizeof(std::uint16_t);
            const auto rows  = static_cast<std::size_t>(roots_.input.ne[1]);
            auto dest        = execution_.features.view({execution_.features.ne[0], roots_.input.ne[1]})
                            .slice(0, slot * roots_.input.ne[0], roots_.input.ne[0]);
            const auto pitch      = static_cast<std::size_t>(dest.nb[1]);
            const auto dest_bytes = (rows - 1) * pitch + width;
            copy_rows_async({dest.data, dest_bytes, dest.device}, pitch,
                            {roots_.input.data, roots_.input.bytes(), roots_.input.device},
                            static_cast<std::size_t>(roots_.input.nb[1]), width, rows, cuda_);
        }
    }
    if (const auto* g = std::get_if<GdnParameters>(&p.mixer)) {
        gdn(roots_.input, parameters_.profile->local.gdn, *g, batch_, execution_.states.gdn(),
            state_slot(i), update_, config.norm_epsilon, roots_.output, execution_.workspace,
            cuda_);
    } else {
        local_qsa(i).execute(submit);
    }
    if (i == 0 && execution_.first_collective_ready)
        execution_.first_collective_ready->wait(cuda_.stream());
    combine_mix(reduce_output(), roots_.attention_injection, p.ffn_hc, roots_.ffn_injection);
}

void TextRun::resident_ffn(std::uint32_t i) {
    const auto valid =
        std::holds_alternative<PackedPrefillState>(update_) ? Tensor{} : batch_.valid_columns;
    feed_forward(roots_.input, parameters_.text.layers[i], roots_.output, {valid, batch_.tokens},
                 execution_.workspace, cuda_);
}

void TextRun::gpu_moe(const moe::GpuCall& call) {
    auto scratch = execution_.workspace.scope();
    call(roots_.input, roots_.output, {batch_.valid_columns, batch_.tokens}, execution_.workspace,
         {});
}

void TextRun::combine(std::uint32_t i) {
    const auto output  = reduce_output();
    const auto& config = parameters_.profile->config.text;
    if (config.ple && i + 1 == config.ple->layer) {
        ops::hc_combine(roots_.residual, output, roots_.ffn_injection, roots_.residual, cuda_);
    } else if (i + 1 < config.layers.size()) {
        combine_mix(output, roots_.ffn_injection, parameters_.text.layers[i + 1].attention_hc,
                    roots_.attention_injection);
    } else {
        auto dest = roots_.residual;
        if (execution_.conditioning.data)
            dest = execution_.conditioning.view({dest.ne[0], dest.ne[1], dest.ne[2]});
        ops::hc_combine_norm(roots_.residual, output, roots_.ffn_injection,
                             parameters_.text.final_hc.norm, config.norm_epsilon, dest,
                             roots_.normalized, cuda_);
    }
}

void TextRun::consume_ple(const Tensor& embedding) {
    const auto& p    = parameters_.text;
    const auto start = parameters_.profile->config.text.ple->layer;
    ops::PleConvRecordWindowView records;
    if (std::holds_alternative<VerifyRecords>(update_))
        records = {execution_.ple_records.slice(2, 0, batch_.batch), batch_.record_offsets};
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.ple(batch_.destination_offsets)};
    ple(embedding, parameters_.profile->config.text, *p.ple, batch_,
        execution_.states.ple(batch_.source_offsets), after, records, p.layers[start].attention_hc,
        roots_.residual, roots_.normalized, execution_.workspace, cuda_,
        std::get_if<PackedPrefillState>(&update_));
}

void TextRun::enter_sequence_parallel() {
    if (partition_.split()) {
        roots_.residual            = partition_.local(roots_.residual, 2);
        roots_.normalized          = partition_.local(roots_.normalized, 2);
        roots_.attention_injection = partition_.local(roots_.attention_injection, 1);
        roots_.ffn_injection       = partition_.local(roots_.ffn_injection, 1);
        partitioned_               = true;
    }
}

void TextRun::finish(Tensor sample, Tensor logits, std::span<const std::int32_t> columns) {
    const auto& p = parameters_.text;
    if (!columns.empty()) {
        for (std::size_t i = 0; i < columns.size(); ++i) {
            const auto column = columns[i];
            if (column < 0) continue; // The member resumes at a cached frontier.
            auto dest = sample.slice(1, i, 1);
            if (column >= partition_.begin && column < partition_.begin + partition_.count)
                ops::hc_mix(roots_.normalized.slice(2, column - partition_.begin, 1),
                            p.final_hc.mix, execution_.workspace, dest, cuda_);
            if (partitioned_)
                execution_.parallel->broadcast(dest, column / partition_.segment, cuda_);
        }
        return;
    }
    sample = sample.view({dimension(parameters_.profile->config.text.hidden), partition_.padded});
    auto local = partitioned_ ? partition_.local(sample, 1) : sample;
    ops::hc_mix(roots_.normalized, p.final_hc.mix, execution_.workspace, local, cuda_);
    if (partitioned_) {
        partition_.clear_padding(sample, 1, cuda_);
        execution_.parallel->gather(partition_.exchange(sample, 1), sample, cuda_);
    }
    sample = sample.slice(1, 0, partition_.columns);
    if (logits.data) {
        logits = logits.view({logits.ne[0], batch_.tokens * batch_.batch});
        project_head(sample, p.head, logits, execution_.workspace, cuda_);
    }
}

void project_head(const Tensor& sample, const LinearParameters& head, Tensor& logits,
                  MemoryArena& arena, CudaExecutionView cuda) {
    auto scope = arena.scope();
    ops::linear(sample, head.weight, logits, head.policy, arena, cuda);
}

bool TextRun::loop_active() const {
    const auto& loop = parameters_.profile->config.loop;
    return loop.has_value() && loop->looping();
}

std::uint32_t TextRun::state_slot(std::uint32_t layer) const {
    const auto& config = parameters_.profile->config;
    const auto& loop   = config.loop;
    if (!loop || !loop->looping() || !loop->core(layer))
        return config.text.layers[layer].state_index;
    const auto gdn = std::holds_alternative<GdnParameters>(parameters_.text.layers[layer].mixer);
    const auto base  = gdn ? loop->gdn_visit_base : loop->qsa_visit_base;
    const auto count = gdn ? loop->core_gdn : loop->core_qsa;
    return base + loop->visit_ordinal[layer] + loop_pass_ * count;
}

void TextRun::refresh_attention_input(std::uint32_t layer) {
    const auto& config = parameters_.profile->config.text;
    const auto& p      = parameters_.text.layers[layer];
    // The layer reads roots_.input: the HC-collapse of the residual the loop adapter just wrote.
    ops::hc_stream_mean(roots_.residual, roots_.input, cuda_);
    ops::hc_grouped_rmsnorm(roots_.residual, p.attention_hc.norm, config.norm_epsilon,
                            roots_.normalized, cuda_);
    if (needs_attention_mix(layer)) mix(p.attention_hc, roots_.attention_injection);
}

void TextRun::loop_enter(std::uint32_t pass) {
    const auto& loop = *parameters_.profile->config.loop;
    const auto& w    = *parameters_.model.definition().weights().loop;
    const auto W     = dimension(parameters_.profile->config.text.residual_width());
    const auto S     = dimension(parameters_.profile->config.text.hc.streams);
    const auto T     = batch_.tokens * batch_.batch;
    loop_pass_       = pass;
    auto residual    = roots_.residual.view({W, T});
    auto scope       = execution_.workspace.scope();
    // The anchor is the residual the core sees on this pass; the previous pass's stack is the
    // mixer's reference, and is zero on the first pass.
    ops::cast_bf16_to_fp32(residual, roots_.loop_anchor, cuda_);
    if (pass == 0)
        cudaMemsetAsync(roots_.loop_previous.data, 0, roots_.loop_previous.bytes(), cuda_.stream());
    const auto state_norm  = parameter_tensor(parameters_.model.weight(w.state_norm));
    const auto anchor_norm = parameter_tensor(parameters_.model.weight(w.anchor_norm));
    const auto down        = parameter_tensor(parameters_.model.weight(w.down));
    const auto up          = parameter_tensor(parameters_.model.weight(w.up));
    const auto gate_row    = [W, &loop, pass](const Tensor& base, const Tensor& table) {
        return ops::LoopGateRow{base, table.slice(1, loop.pass_slot(pass), 1).view({W}),
                                table.slice(1, loop.remaining_slot(pass), 1).view({W})};
    };
    ops::loop_stack_entry(roots_.loop_anchor, roots_.loop_previous, S, state_norm, anchor_norm,
                          down, up, gate_row(parameter_tensor(parameters_.model.weight(w.state_gate.base)),
                                             parameter_tensor(parameters_.model.weight(w.state_gate.pass))),
                          gate_row(parameter_tensor(parameters_.model.weight(w.mix_gate.base)),
                                   parameter_tensor(parameters_.model.weight(w.mix_gate.pass))),
                          loop.entry_rms_match ? ops::LoopEntryScale::RmsMatch
                                               : ops::LoopEntryScale::ReferenceRms,
                          loop.delta_rms_match ? ops::LoopDeltaScale::RmsMatch
                                               : ops::LoopDeltaScale::Raw,
                          roots_.loop_state, execution_.workspace, cuda_.stream());
    // The pass starts from the entry's stack: hand it to the BF16 residual the core reads.
    ops::cast_fp32_to_bf16(roots_.loop_state, residual, cuda_);
    refresh_attention_input(loop.core_begin);
}

void TextRun::loop_mixer(std::uint32_t layer, std::uint32_t pass) {
    const auto& loop = *parameters_.profile->config.loop;
    const auto& w    = *parameters_.model.definition().weights().loop;
    const auto W     = dimension(parameters_.profile->config.text.residual_width());
    const auto S     = dimension(parameters_.profile->config.text.hc.streams);
    const auto T     = batch_.tokens * batch_.batch;
    const auto it    = std::find(loop.mixer_layers.begin(), loop.mixer_layers.end(), layer);
    if (it == loop.mixer_layers.end()) return;
    const auto& m = w.mixers[std::distance(loop.mixer_layers.begin(), it)];
    auto residual = roots_.residual.view({W, T});
    auto scope    = execution_.workspace.scope();
    // The previous core layer wrote the residual; the stack is the mixer's working value.
    ops::cast_bf16_to_fp32(residual, roots_.loop_state, cuda_);
    const auto norm  = parameter_tensor(parameters_.model.weight(m.norm));
    const auto down  = parameter_tensor(parameters_.model.weight(m.down));
    const auto up    = parameter_tensor(parameters_.model.weight(m.up));
    const auto gate  = [W, &loop, pass](const Tensor& base, const Tensor& table) {
        return ops::LoopGateRow{base, table.slice(1, loop.pass_slot(pass), 1).view({W}),
                                table.slice(1, loop.remaining_slot(pass), 1).view({W})};
    };
    const std::array<ops::LoopMixDown, 1> mixers{ops::LoopMixDown{norm, down}};
    ops::loop_stack_mix_project(roots_.loop_previous, S, mixers,
                                roots_.loop_u, roots_.loop_stats, cuda_.stream());
    ops::loop_stack_mix_apply(roots_.loop_state, S, roots_.loop_u, 0, up,
                              gate(parameter_tensor(parameters_.model.weight(m.kappa.base)),
                                   parameter_tensor(parameters_.model.weight(m.kappa.pass))),
                              gate(parameter_tensor(parameters_.model.weight(m.gamma.base)),
                                   parameter_tensor(parameters_.model.weight(m.gamma.pass))),
                              loop.delta_rms_match ? ops::LoopDeltaScale::RmsMatch
                                                   : ops::LoopDeltaScale::Raw,
                              execution_.workspace, cuda_.stream());
    ops::cast_fp32_to_bf16(roots_.loop_state, residual, cuda_);
    refresh_attention_input(layer);
}

void TextRun::loop_exit(std::uint32_t pass) {
    const auto& loop = *parameters_.profile->config.loop;
    const auto W     = dimension(parameters_.profile->config.text.residual_width());
    const auto T     = batch_.tokens * batch_.batch;
    auto residual    = roots_.residual.view({W, T});
    auto scope       = execution_.workspace.scope();
    // The last core layer wrote the residual; the stack leaving the core is the next pass's
    // reference, and the residual the suffix layers read.
    ops::cast_bf16_to_fp32(residual, roots_.loop_state, cuda_);
    copy_bytes({roots_.loop_previous.data, roots_.loop_previous.bytes(), roots_.loop_previous.device},
               {roots_.loop_state.data, roots_.loop_state.bytes(), roots_.loop_state.device}, cuda_);
    ops::cast_fp32_to_bf16(roots_.loop_state, residual, cuda_);
    // The core's last layer already combined into the residual and prepared core_end's input;
    // the suffix reads that. No refresh here.
}

} // namespace ninfer::models::qwen4::execution
