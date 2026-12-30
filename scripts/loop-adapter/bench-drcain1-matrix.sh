#!/usr/bin/env bash
# Benchmark matrix T=1 / T=3 / plain (mismo binario nativo) + stock container.
# Secuencial, paradas limpias (systemctl/docker stop), restaura el servicio T=3 al final.
set -u
BENCHDIR=/home/arkantu/workspace/gpu-benchmarks-khazad-dum/v100
WR=/home/arkantu/modelos-local/nv-fork/wrapper-ninfer-drcain1-looped.sh
TMP=/tmp/bench-drcain1
SVC=ninfer-drcain1-looped
mkdir -p "$TMP"

wait_free() {  # espera VRAM ocupada del proceso de inferencia < 2 GiB
    for _ in $(seq 1 60); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        [ "${used:-99999}" -lt 2048 ] && { echo "  VRAM libre (${used} MiB)"; return 0; }
        sleep 3
    done
    echo "  ERROR: VRAM no se libera (${used} MiB)"; return 1
}

wait_ready() {
    for _ in $(seq 1 120); do
        body=$(curl -s -m 3 http://127.0.0.1:8090/v1/models 2>/dev/null || true)
        if echo "$body" | grep -q '"id":"qwen4-35b-a3b"'; then echo "  :8090 listo"; return 0; fi
        sleep 3
    done
    echo "  ERROR: :8090 no responde"; return 1
}

run_native() {  # $1 tag  $2 wrapper
    local tag="$1" wrapper="$2"
    echo "=== [$tag] arrancando motor nativo ($wrapper)"
    systemctl --user stop "$SVC" 2>/dev/null || true
    wait_free || return 1
    docker stop ninfer-volta >/dev/null 2>&1 || true
    wait_free || return 1
    systemd-run --user --unit=bench-ninfer --collect \
        --service-type=simple --working-directory=/home/arkantu \
        /bin/bash "$wrapper" >/dev/null 2>&1 || return 1
    wait_ready || return 1
    ( cd "$BENCHDIR" && python3 bench.py "$tag" http://127.0.0.1:8090 ) || true
    echo "=== [$tag] parando"
    systemctl --user stop bench-ninfer 2>/dev/null || true
    systemctl --user reset-failed bench-ninfer 2>/dev/null || true
    wait_free || return 1
}

echo "########## MATRIX START $(date -Is)"
sed 's/--loop-passes 3/--loop-passes 1/' "$WR" > "$TMP/wrapper-t1.sh"
chmod +x "$TMP/wrapper-t1.sh"
grep -v -- '--loop-adapter "$ADAPTER" \\\|--loop-passes 3 \\' "$WR" > "$TMP/wrapper-plain.sh"
chmod +x "$TMP/wrapper-plain.sh"

run_native loop-t1-native-20261230 "$TMP/wrapper-t1.sh"
run_native stock-native-plain-20261230 "$TMP/wrapper-plain.sh"

echo "=== [stock-container] arrancando docker start ninfer-volta"
wait_free || true
docker start ninfer-volta >/dev/null 2>&1
wait_ready || true
( cd "$BENCHDIR" && python3 bench.py stock-container-20261230 http://127.0.0.1:8090 ) || true
echo "=== [stock-container] parando"
docker stop ninfer-volta >/dev/null 2>&1 || true
wait_free || true

echo "=== restaurando servicio T=3 ($SVC)"
systemctl --user reset-failed "$SVC" 2>/dev/null || true
systemctl --user start "$SVC"
wait_ready || true
echo "########## MATRIX DONE $(date -Is)"
