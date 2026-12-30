# Port del loop adapter (T=3) en V100 — notas de despliegue y resultados

Resumen de la puesta en marcha de la rama `feat/loop-adapter` (port de `drcain1/ninfer-volta`)
sirviendo **Qwen4-35B-A3B Unbound + `adapter.ninfer`** en una Tesla V100-PCIE-32GB con binario
nativo (`build-v100`), sin imagen Docker.

## Correcciones necesarias en el código del fork

1. **`src/models/qwen4/config.cpp` — dimensionado del pool de estados por visita**
   El pool de estados recurrentes se extendía con `(loop.passes - 1) * core_*`, pero
   `state_slot()` indexa `base + visit_ordinal[layer] + loop_pass_ * count` con
   `loop_pass_ = 0..passes-1`, por lo que la última pasada se salía del pool
   (`State field layer is out of range: layer=54 layers=54`, `cycle=4`).
   Corregido a `loop.passes * core_gdn/qsa`.
2. **`src/models/qwen4/execution/text.cpp` — filas de gate**
   `gate` troceaba el eje equivocado de la tabla de slots: `slice(1, slot, 1).view({W})`
   (el eje de slots es la dim 1), no dim 0 (`slice range out of bounds`).
3. **`src/models/qwen4/execution/text.cpp` — `TextRun::loop_active()`**
   Debe exigir `loop->looping()` (si no, `cast_bf16_to_fp32` recibe operandos en dispositivos
   distintos).
4. **`src/models/qwen4/load/weights.cpp` — `bind_loop`**
   Formas espejo del artefacto (`{R,2W}` / `{W,R}`), sin reconvertir ni transponer el adapter
   (`error: loop/entry/down: logical shape differs from Binding coverage`).
5. **`src/core/record_view.h`** — el mensaje de error incluye `layer=` y `layers=` (diagnóstico).

Los cambios están en el commit `fix(loop): size per-visit state pools for all passes and fix gate row slicing`.

## Despliegue nativo

- Binarios: `build-v100/apps/{ninfer,ninfer-serve,ninfer-perplexity}`.
- Script: `scripts/deploy-drcain1-looped.sh` (desatendido sólo con `FORCE=1`; rollback automático
  por `trap ERR`). Puerta de fidelidad T=1 por perplejidad (`PPL_TOL=0.03`) y smoke T=3.
- Unidad de usuario: `ninfer-drcain1-looped.service` con `wrapper-ninfer-drcain1-looped.sh`.
- **`--max-context` máximo**: el planificador sólo deja todos los expertos en GPU si el contexto
  cabe en la capacidad KV `auto` (~400 000 tokens sin `--vision`, menos con
  `--vision --vision-memory-budget 1GiB`). Por encima pide offload al host y falla con
  `FATAL server failed during startup | routed_swiglu CPU: unsupported profile` (el fork no
  registra el perfil MoE CPU de Qwen4). Configuración desplegada: `--max-context 300000`.
- En esta V100, matar `ninfer-serve` con SIGTERM/SIGKILL durante la carga deja la GPU en wedge
  (`cudaSetDevice failed: cudaErrorDevicesUnavailable`, kernel `nvidia_rs: bringup note 53430001 dead0004`),
  que exige poweroff completo. Parar siempre con `systemctl stop` y esperar a que se libere la VRAM.

## Benchmark (V100, artefacto Unbound, :8090, `bench.py`)

¿Qué es T? Número de pasadas del loop adapter por token (`--loop-passes`). T=1 es control
(mismo camino que el modelo base); T=3 es la configuración de entrenamiento del adapter.

| Config | decode 512 (pred.) | decode con contexto 8,6k | prefill 35 134 tok | accept |
|---|---:|---:|---:|---:|
| T=3 nativo | 121,2 tok/s | 105,0 tok/s | 944 tok/s (37,2 s) | — |
| T=1 nativo | 121,8 | 108,9 | 5 549 tok/s | — |
| plain nativo (sin adapter) | 121,4 | 108,5 | 5 748 tok/s | — |
| stock contenedor (`--spec dflash2`) | 159,8 | 136,1 | 5 681 tok/s | ~0,32 |

- Con el fix del pool, T=3 **no pierde decode** frente a T=1/plain (en la imagen v0.1.6
  el arnés del loop costaba ~40 %).
- El coste del loop aparece en **prefill**: ~26 % del stock a 8,6k tokens y ~17 % a 35k.
- El stock contenedor gana en decode por `--spec dflash2`; el wrapper nativo T=3 va sin spec.
- Fidelidad T=1 (perplejidad, `--context 1024 --stride 512`): plain 1,5555 / T=1 1,5504 /
  stock 1,5605 nll — dentro de tolerancia (el motor no es determinista bit a bit).

JSON crudos: `bench/results/2026-12-30/`.

## Decisión de producción

Se deja en producción el **stock contenedor `ninfer-volta` con `--spec dflash2`**
(159,8 tok/s decode, 5 681 tok/s prefill, `max_model_len 800000`) porque el T=3 no aporta
decode y penaliza prefill. El motor nativo T=3 se conserva desplegable (unidad
`ninfer-drcain1-looped`, wrapper y script) para pruebas de calidad o futuras optimizaciones
(p. ej. añadir dflash2 al port nativo).
