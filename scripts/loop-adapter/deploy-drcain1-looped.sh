#!/usr/bin/env bash
# ============================================================================
# deploy-drcain1-looped.sh  (v2)
# Despliega el port a drcain1/ninfer-volta (loop adapter, rama feat/loop-adapter,
# commit 6d374cd4d) como motor de la V100 en :8090:
#   Qwen4-35B-A3B Unbound (drcain1) + adapter.ninfer (loop T=3)
#   binario NATIVO: ~/modelos-local/nv-fork/build-v100/apps/ninfer-serve
#   model-id servido: qwen4-35b-a3b  (el que usan perfil Hermes, crons y el
#   alias de auto_router; no cambia respecto al motor anterior)
#
# !! PRERREQUISITO: cambia el motor de IA de esta sesion a OTRO (p.ej. deepseek
#    online) ANTES de ejecutar este script. El script PARA el motor actual de
#    :8090 (contenedor ninfer-volta-looped); si tu sesion corre sobre el, muere
#    a mitad. Ejecucion desatendida: solo con FORCE=1 (ver abajo).
#
# Rollback automatico en cualquier fallo: se reinicia el motor anterior
# (contenedor ninfer-volta-looped) y se reactiva la unidad vieja si se llego
# a desactivar. Rollback manual: al final del script.
#
# Uso:
#   interactivo:  bash /home/arkantu/workspace/deploy-drcain1-looped.sh
#   desatendido:  FORCE=1 nohup bash /home/arkantu/workspace/deploy-drcain1-looped.sh \
#                     > /home/arkantu/workspace/deploy-drcain1.log 2>&1 &
#
# Entorno:
#   SKIP_IDENTITY=1   omite la prueba de fidelidad T=1 (stock vs port)
#   SKIP_SMOKE=1      omite las pruebas CLI (no recomendado)
#   MAX_CONTEXT=300000  contexto del motor (fallback automatico a 131072)
#
# Notas de diseño verificadas 2026-12-29:
#   - La CLI stock NO corre en el host (linka libavformat.so.60; el host tiene
#     .62). Corre DENTRO del contenedor ninfer-volta:local con --gpus all.
#   - La CLI del port (build nativo) SI corre en el host (linka .62).
#   - Identidad: se compara SOLO stdout (generacion); stderr va a log.
#   - auto_router ya mapea qwen4-35b-a3b -> qwen4-35b-looped y el motor sirve
#     el mismo id que el contenedor viejo: no hay que tocar el router.
# ============================================================================
set -e
set -u

FORK_DIR=/home/arkantu/modelos-local/nv-fork
SERVE=$FORK_DIR/build-v100/apps/ninfer-serve
CLIFORK=$FORK_DIR/build-v100/apps/ninfer
WRAPPER=$FORK_DIR/wrapper-ninfer-drcain1-looped.sh
STOCK_CLI_DIR=/home/arkantu/modelos-local/ninfer-volta/current
STOCK_IMG=ninfer-volta:local
ARTIFACT=/mnt/data/modelos/ninfer/qwen4-unbound-volta-v2/qwen4_35b_a3b_unbound.ninfer
ADAPTER=/home/arkantu/modelos-local/ninfer/looped-adapters/adapter.ninfer
UNIT_DIR=/home/arkantu/.config/systemd/user
UNIT=$UNIT_DIR/ninfer-drcain1-looped.service
OLD_CONTAINER=ninfer-volta-looped
OLD_CONTAINER_RENAMED=${OLD_CONTAINER}-mizuno
OLD_UNIT=ninfer-looped.service
MODEL_ID=qwen4-35b-a3b
PROMPT="Escribe un poema corto de dos versos sobre el mar."
TMP=/tmp/deploy-drcain1-looped
mkdir -p "$TMP"

RENAMED=0
UNIT_CREATED=1   # la unidad no existe aun; se crea en el paso 4
DISABLED=0
ROLLBACK_RUNNING=0

# Cualquier fallo no previsto con set -e revierte en vez de dejar el motor caido.
on_err() {
    local rc=$?
    if [ "$ROLLBACK_RUNNING" = 1 ]; then return 0; fi
    ROLLBACK_RUNNING=1
    echo "  [!!] comando inesperado fallo (rc=$rc, linea $1)"
    rollback
}
trap 'on_err $LINENO' ERR

rollback() {
    ROLLBACK_RUNNING=1
    echo ""
    echo "[!!] FALLO durante el despliegue — revirtiendo al motor anterior..."
    systemctl --user stop ninfer-drcain1-looped 2>/dev/null || true
    systemctl --user disable ninfer-drcain1-looped 2>/dev/null || true
    if [ "$UNIT_CREATED" = 1 ] && [ -f "$UNIT" ]; then
        rm -f "$UNIT" "$WRAPPER"
        systemctl --user daemon-reload
    fi
    if [ "$RENAMED" = 1 ]; then
        docker rename "$OLD_CONTAINER_RENAMED" "$OLD_CONTAINER" 2>/dev/null || true
    fi
    if [ "$DISABLED" = 1 ]; then
        pkexec systemctl enable "$OLD_UNIT" >/dev/null 2>&1 || true
    fi
    docker start "$OLD_CONTAINER" >/dev/null 2>&1 || true
    echo "[rollback] esperando a que el motor anterior sirva :8090..."
    for i in $(seq 1 60); do
        code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8090/v1/models 2>/dev/null || true)
        if [ "$code" = "200" ]; then
            echo "[rollback] motor anterior sirviendo de nuevo en :8090"
            break
        fi
        sleep 5
    done
    docker restart neuralsplice >/dev/null 2>&1 || true
    echo "[rollback] completado. Estado anterior restaurado. Revisa el log para el diagnóstico."
    exit 1
}

echo "============================================================"
echo " Despliegue port drcain1/ninfer-volta (loop adapter) -> :8090"
echo " $(date '+%F %T')"
echo "============================================================"

# ---- 0. Guardas y precondiciones -------------------------------------------
echo "[0/8] Guardas y precondiciones..."
if [ ! -t 0 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "  Ejecucion desatendida sin FORCE=1: abortando."
    echo "  Este script PARA el motor actual de :8090. Asegurate de que esta"
    echo "  sesion NO depende de el (motor de IA cambiado a deepseek online)"
    echo "  y relanza así:"
    echo "    FORCE=1 nohup bash $0 > /home/arkantu/workspace/deploy-drcain1.log 2>&1 &"
    exit 1
fi
if [ -t 0 ]; then
    echo "  AVISO: el script parara el motor actual de :8090 ($OLD_CONTAINER)."
    echo "  Confirma que el motor de IA de esta sesion ya esta en deepseek online."
    ans=""
    read -r -p "  Continuar? [s/N] " ans || ans=""
    case "$ans" in s|S|si|sí|yes|y) ;; *) echo "  Cancelado."; exit 1;; esac
fi
for f in "$SERVE" "$CLIFORK" "$STOCK_CLI_DIR/apps/ninfer" "$ARTIFACT" "$ADAPTER"; do
    if [ ! -f "$f" ]; then echo "  FALTA: $f"; exit 1; fi
done
if ! docker image inspect "$STOCK_IMG" >/dev/null 2>&1; then
    echo "  FALTA la imagen $STOCK_IMG (necesaria para la prueba de identidad)"
    exit 1
fi
command -v nvidia-smi >/dev/null || { echo "  nvidia-smi no disponible"; exit 1; }
echo "  OK: binarios, artefacto, adapter e imagen stock presentes"

# ---- 1. Parar el motor actual y liberar VRAM --------------------------------
echo "[1/8] Parando motor actual ($OLD_CONTAINER)..."
docker stop "$OLD_CONTAINER" >/dev/null 2>&1 || true
echo "  esperando a que se libere VRAM..."
for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${used:-99999}" -lt 2000 ]; then echo "  VRAM liberada (${used} MiB)"; break; fi
    sleep 2
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${used:-99999}" -ge 2000 ]; then echo "  la VRAM sigue ocupada (${used} MiB)"; rollback; fi

# ---- 2. Prueba de fidelidad T=1 (perplejidad, tolerante al ruido) -----------
# El motor NO es determinista entre ejecuciones: dos corridas identicas con
# --temperature 0 --seed 0 dan textos distintos (tambien en stock; este CLI no
# tiene --greedy, que es de la imagen mizuno1982). Un cmp bit-a-bit no es util.
# Se compara la perplejidad media (ninfer-perplexity sobre un corpus fijo):
#   port T=1 (con adapter)  ~  port plain  ~  stock
# todas dentro del ruido de ejecucion. Ruido medido en este corpus (603 tok):
# rango 0.011 en mean_nll entre corridas identicas; umbral PPL_TOL=0.03 (~3x).
PPL_FORK=$FORK_DIR/build-v100/apps/ninfer-perplexity
PPL_TOL=${PPL_TOL:-0.03}
if [ "${SKIP_IDENTITY:-0}" != 1 ]; then
    echo "[2/8] Fidelidad T=1: perplejidad port T=1 vs port plain vs stock (tolerancia nll $PPL_TOL)..."
    if [ ! -f "$PPL_FORK" ]; then echo "  FALTA: $PPL_FORK"; exit 1; fi
    CORPUS=$TMP/ppl_text.txt
    cat > "$CORPUS" <<'EOF'
El mar ha sido desde siempre una de las obsesiones más antiguas de la humanidad. Los primeros navegantes lo contemplaban con temor y con respeto, porque no comprendían sus leyes y porque cada travesía podía ser la última. Con el tiempo, los mapas se fueron llenando de nombres, las rutas comerciales conectaron continentes enteros y el océano dejó de ser un abismo para convertirse en un camino. Aun así, nunca perdió del todo su misterio: todavía hoy desconocemos gran parte de lo que ocurre en sus profundidades.

La poesía del mar nace de esa mezcla de admiración y desconfianza. Los poetas han escrito sobre la espuma, las mareas, la sal y el silencio de las aguas porque en ellas encuentran una imagen de la condición humana. El mar es por momentos generoso y por momentos implacable; da peces a los pescadores y arranca barcos de sus amarras. Esa ambivalencia permite a los escritores hablar de la vida misma sin nombrarla directamente.

En la literatura española, el mar aparece una y otra vez como personaje. Desde las novelas de viajes hasta los versos más breves, la orilla funciona como frontera entre lo conocido y lo ignorado. El puerto es el lugar de la partida y del regreso, y cada muelle guarda la memoria de quienes partieron y nunca volvieron.

La ciencia también ha encontrado en el mar un territorio inmenso de preguntas. Las corrientes transportan calor y nutrientes, regulan el clima y sostienen ecosistemas de una riqueza extraordinaria. Los arrecifes de coral, las fosas abisales y las praderas submarinas albergan especies que apenas hemos empezado a describir. Comprender esos sistemas exige cooperación internacional, porque las aguas no respetan fronteras ni intereses particulares.

Hoy el mar enfrenta amenazas nuevas: la contaminación por plásticos, la sobrepesca, el calentamiento global y la acidificación de las aguas. Cada una de estas presiones altera equilibrios que tardaron milenios en formarse. Los científicos advierten de que las decisiones que tomemos en las próximas décadas determinarán el estado de los océanos durante generaciones.

Pese a todo, la relación entre las personas y el mar sigue siendo profundamente afectiva. Muchos recordan el olor a sal del primer verano, la sensación del agua fría en los tobillos y el sonido de las olas al romper contra las piedras. Esos recuerdos infantiles explican quizá por qué el mar ocupa un lugar tan especial en la memoria colectiva.

Por eso no es extraño que los poetas vuelvan una y otra vez a la orilla. Escribir sobre el mar es escribir sobre el paso del tiempo, sobre la pérdida y sobre la belleza frágil de lo que dura poco. El mar, que parece eterno, también cambia: se retira, vuelve, se calma y se enfurece.
EOF
    run_ppl() {   # $1 = etiqueta; resto = flags extra del port
        local tag=$1; shift
        rm -rf "$TMP/pplout-$tag" 2>/dev/null || true
        if ! timeout 900 "$PPL_FORK" "$ARTIFACT" --text "$CORPUS" --context 1024 \
            --stride 512 --max-context 1024 --output "$TMP/pplout-$tag" "$@" \
            > "$TMP/ppl-$tag.out" 2> "$TMP/ppl-$tag.err"; then
            echo "  [!!] ninfer-perplexity ($tag) fallo:"
            tail -12 "$TMP/ppl-$tag.err" | sed 's/^/      /'
            rollback
        fi
        awk '/^overall/{print $3}' "$TMP/ppl-$tag.out"
    }
    nll_plain=$(run_ppl plain)
    nll_t1=$(run_ppl t1 --loop-adapter "$ADAPTER" --loop-passes 1)
    echo "  mean_nll: port plain=$nll_plain  port T=1=$nll_t1"
    if ! awk -v a="$nll_plain" -v b="$nll_t1" -v tol="$PPL_TOL" \
        'BEGIN{ d=a-b; if(d<0)d=-d; exit !(d<=tol) }'; then
        echo "  [!!] T=1 con adapter NO coincide con plain (|d| > $PPL_TOL): el loop altera el modelo a 1 pasada"
        rollback
    fi
    # el contenedor escribe como root: se usa un directorio nuevo por corrida
    # (los de corridas previas quedan root-owned y no se pueden borrar)
    STOCKOUT=$(mktemp -d "$TMP/stockout.XXXXXX")
    if timeout 900 docker run --rm --gpus all \
        --entrypoint /opt/ninfer/apps/ninfer-perplexity \
        -v "$STOCK_CLI_DIR":/opt/ninfer:ro \
        -v "$(dirname "$ARTIFACT")":/models:ro \
        -v "$TMP":/work/ro:ro -v "$STOCKOUT":/work/out:rw \
        "$STOCK_IMG" /models/$(basename "$ARTIFACT") \
        --text /work/ro/ppl_text.txt --context 1024 --stride 512 --max-context 1024 \
        --output /work/out/r > "$TMP/ppl-stock.out" 2> "$TMP/ppl-stock.err"; then
        nll_stock=$(awk '/^overall/{print $3}' "$TMP/ppl-stock.out")
        echo "  mean_nll: stock=$nll_stock"
        if ! awk -v a="$nll_plain" -v b="$nll_stock" -v tol="$PPL_TOL" \
            'BEGIN{ d=a-b; if(d<0)d=-d; exit !(d<=tol) }'; then
            echo "  [!!] el port plain NO coincide con stock (|d| > $PPL_TOL)"
            rollback
        fi
    else
        echo "  [aviso] la CLI stock de perplejidad fallo; se omite la comparacion con stock"
        tail -6 "$TMP/ppl-stock.err" | sed 's/^/      /'
    fi
    echo "  OK: fidelidad T=1 dentro de tolerancia (ruido de ejecucion del motor)"
else
    echo "[2/8] Fidelidad T=1: OMITIDA (SKIP_IDENTITY=1)"
fi

# ---- 3. Smoke test T=3 (la configuracion real del loop) ---------------------
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
    echo "[3/8] Smoke test CLI T=3 (configuracion real del loop)..."
    if ! timeout 900 "$CLIFORK" "$ARTIFACT" --loop-adapter "$ADAPTER" --loop-passes 3 \
        --prompt "$PROMPT" --max-tokens 96 --temperature 0 --seed 0 --max-context 4096 --no-thinking --gpu-timing \
        > "$TMP/smoke-t3.txt" 2> "$TMP/smoke-t3.err"; then
        echo "  [!!] el smoke test T=3 fallo:"
        tail -15 "$TMP/smoke-t3.err" | sed 's/^/      /'
        rollback
    fi
    echo "  OK: generacion T=3 completada. Salida:"
    tail -6 "$TMP/smoke-t3.txt" | sed 's/^/      /'
else
    echo "[3/8] Smoke test: OMITIDO (SKIP_SMOKE=1)"
fi

# ---- 4. Wrapper + unidad systemd de usuario ----------------------------------
# El wrapper replica lo que hacia la unidad vieja ninfer-looped.service:
#   nv-hold -> motor -> (cuando :8090 responde) docker restart neuralsplice.
write_wrapper() {   # $1 = max-context
    cat > "$WRAPPER" <<'EOF'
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
EOF
    sed -i "s/^MAX_CONTEXT=.*/MAX_CONTEXT=$1/" "$WRAPPER"
    chmod +x "$WRAPPER"
}

write_unit() {
    cat > "$UNIT" <<EOF
[Unit]
Description=NInfer drcain1-looped Qwen4-35B-A3B Unbound (V100 :8090, loop adapter T=3)
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
WorkingDirectory=/home/arkantu
ExecStart=$WRAPPER
Restart=on-failure
RestartSec=5
Environment=CUDA_VISIBLE_DEVICES=0
Environment=NINFER_LOG_LEVEL=info

[Install]
WantedBy=default.target
EOF
}

echo "[4/8] Creando wrapper + unidad ninfer-drcain1-looped.service..."
MAX_CONTEXT=${MAX_CONTEXT:-300000}
write_wrapper "$MAX_CONTEXT"
write_unit
systemctl --user daemon-reload
systemctl --user enable ninfer-drcain1-looped >/dev/null 2>&1
systemctl --user restart ninfer-drcain1-looped
echo "  unidad creada e iniciada (max-context $MAX_CONTEXT)"

# ---- 5. Esperar a que :8090 responda -----------------------------------------
echo "[5/8] Esperando a que :8090 este operativo (carga de modelo + pool loop)..."
wait_for_8090() {
    for i in $(seq 1 120); do   # 120 x 5s = 600s
        body=$(curl -s -m 3 http://127.0.0.1:8090/v1/models 2>/dev/null || true)
        if echo "$body" | grep -q "\"id\":\"$MODEL_ID\""; then
            echo "  :8090 operativo con id $MODEL_ID"
            return 0
        fi
        sleep 5
    done
    return 1
}
if ! wait_for_8090; then
    echo "  [!!] timeout esperando :8090 con max-context $MAX_CONTEXT"
    echo "  --- ultimas lineas del journal ---"
    journalctl --user -u ninfer-drcain1-looped --no-pager -n 30 2>&1 | tail -30
    if [ "$MAX_CONTEXT" != "131072" ]; then
        echo "  reintentando con --max-context 131072 (presupuesto VRAM conservador)..."
        write_wrapper 131072
        MAX_CONTEXT=131072
        systemctl --user restart ninfer-drcain1-looped
        if ! wait_for_8090; then
            echo "  [!!] sigue fallando con 131072"; rollback
        fi
    else
        rollback
    fi
fi

# ---- 6. Verificacion funcional (chat completion) -----------------------------
echo "[6/8] Verificacion funcional: chat completion..."
resp=$(curl -s -m 180 http://127.0.0.1:8090/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Responde solo con la palabra OK.\"}],\"max_tokens\":16,\"temperature\":0}" 2>/dev/null || true)
if ! echo "$resp" | grep -q '"choices"'; then
    echo "  [!!] el chat completion fallo:"; echo "$resp" | head -5
    rollback
fi
echo "  OK: chat completion responde"

# ---- 7. Cadena de arranque vieja ---------------------------------------------
echo "[7/8] Gestionando la cadena de arranque vieja ($OLD_UNIT)..."
if systemctl disable "$OLD_UNIT" 2>/dev/null; then
    DISABLED=1
elif pkexec systemctl disable "$OLD_UNIT" 2>/dev/null; then
    DISABLED=1
fi
if [ "$DISABLED" = 1 ]; then
    echo "  $OLD_UNIT desactivada (el motor nativo arrancara por linger + wrapper)"
else
    echo "  [aviso] sin permiso para desactivar la unidad; renombrando el contenedor viejo"
    echo "  (asi su 'docker start' al arranque falla sin efecto)"
    if docker rename "$OLD_CONTAINER" "$OLD_CONTAINER_RENAMED"; then
        RENAMED=1
        echo "  contenedor renombrado a $OLD_CONTAINER_RENAMED (queda como rollback manual)"
    else
        echo "  [!!] no se pudo desactivar ni renombrar: al reiniciar couldrian competir"
        echo "      por la VRAM la unidad vieja y la nueva. Revisar manualmente."
    fi
fi

# ---- 8. Refrescar neuralsplice ------------------------------------------------
echo "[8/8] Refrescando neuralsplice..."
docker restart neuralsplice >/dev/null 2>&1 || true
sleep 15
route_file=/home/arkantu/produccion/ia/ia-services-stack/neuralsplice/state/route/route.json
if grep -q "$MODEL_ID" "$route_file" 2>/dev/null; then
    echo "  OK: route.json referencia $MODEL_ID"
else
    echo "  [aviso] route.json aun no muestra $MODEL_ID (puede tardar el redescubrimiento;"
    echo "          el wrapper lo reinicia solo cuando :8090 este listo en cada arranque)"
fi

echo ""
echo "============================================================"
echo " DESPLIEGUE COMPLETADO"
echo "============================================================"
echo " Motor   : drcain1/ninfer-volta port (feat/loop-adapter, 6d374cd4d)"
echo " Modelo  : Qwen4-35B-A3B Unbound + loop adapter T=3"
echo " Servido : $MODEL_ID en :8090 (max-context $MAX_CONTEXT)"
echo " Logs    : journalctl --user -u ninfer-drcain1-looped -f"
echo ""
if [ "$MAX_CONTEXT" = "131072" ]; then
    echo " OJO: el motor quedo con max-context 131072 (fallback)."
    echo "      Si usas el alias 'qwen4' de Hermes, ajusta su context_length a 131072."
    echo ""
fi
echo " ROLLBACK MANUAL (si hace falta):"
echo "   systemctl --user stop --disable ninfer-drcain1-looped"
if [ "$RENAMED" = 1 ]; then
    echo "   docker rename $OLD_CONTAINER_RENAMED $OLD_CONTAINER"
fi
if [ "$DISABLED" = 1 ]; then
    echo "   pkexec systemctl enable $OLD_UNIT   # si llego a desactivarse"
fi
echo "   docker start $OLD_CONTAINER"
echo "   docker restart neuralsplice"
echo ""
echo " Siguiente paso opcional: probar --spec dflash2 (componente del artefacto)"
echo " para throughput; el primer arranque va sin spec para no arriesgar el loop."
