#!/usr/bin/env bash
# Wrapper del motor drcain1-looped (V100 :8090). Generado por deploy-drcain1-looped.sh.
set -u
MODEL_ID=qwen4-35b-a3b
MAX_CONTEXT=300000
SERVE=/home/arkantu/modelos-local/nv-fork/build-v100/apps/ninfer-serve
ARTIFACT=/mnt/data/modelos/ninfer/qwen4-unbound-volta-v2/qwen4_35b_a3b_unbound.ninfer
ADAPTER=/home/arkantu/modelos-local/ninfer/looped-adapters/adapter.ninfer

# 1) nv-hold best-effort (espera al socket de docker hasta ~60 s)
for _ in $(seq 1 12); do
    docker info >/dev/null 2>&1 && break
    sleep 5
done
docker start nv-hold >/dev/null 2>&1 || true
sleep 3

# 2) redescubrimiento: cuando :8090 este operativo, reinicia neuralsplice
(
    for _ in $(seq 1 240); do
        body=$(curl -s -m 3 http://127.0.0.1:8090/v1/models 2>/dev/null || true)
        if echo "$body" | grep -q "\"id\":\"$MODEL_ID\""; then
            docker restart neuralsplice >/dev/null 2>&1 || true
            break
        fi
        sleep 5
    done
) &

# 3) motor (systemd gestiona el ciclo de vida)
exec "$SERVE" "$ARTIFACT" \
    --loop-adapter "$ADAPTER" \
    --loop-passes 3 \
    --host 0.0.0.0 --port 8090 \
    --model-id "$MODEL_ID" \
    --max-context "$MAX_CONTEXT" \
    --context-capacity auto \
    --kv-dtype fp8 \
    --linear-state-dtype fp32 \
    --ple-placement auto \
    --host-cache-capacity 0B \
    --memory-headroom 512MiB \
    --prefill-chunk 8192 \
    --max-concurrency 4 \
    --no-thinking \
    --vision \
    --vision-memory-budget 1GiB \
    --gpu-timing
