# Telemetry validation

Validated on iQOO V2505A, Android 16, arm64-v8a, ADB shell UID 2000 without root.
Builds use Android NDK 26.1.10909125, API 29 and static libc++.
These checks validate collection and training instrumentation, not model quality
or performance claims. Raw phone history, model weights and device identifiers
are not included in this source change.

## Native execution

All seven example entrypoints compile for Android and were executed on the phone.

| Check | Input and model | Observed result |
|---|---|---|
| Qwen WikiText/JSONL | Qwen2.5-0.5B pretrained weights, fixed 8-token JSONL record | One optimizer step, finite loss, process RSS, embedded context, exit 0 |
| GPT-2 small LoRA | GPT-2 124M pretrained weights, fixed 8-token JSONL record | One optimizer step, finite loss, process RSS, embedded context, exit 0 |
| Gemma 270M LoRA | Gemma 270M pretrained weights, fixed 8-token JSONL record | One optimizer step, finite loss, process RSS, embedded context, exit 0 |
| Qwen MMLU | Pretrained weights, one CSV wiring fixture | One optimizer step, embedded context, exit 0 |
| GPT-2 full tuning | Pretrained 124M weights, short text fixture | One optimizer step, embedded context, exit 0; weight saving disabled |
| Five existing synthetic smoke entrypoints | Qwen, GPT-2 small/medium, Gemma 270M/1B with their existing tiny configurations | Two optimizer steps per entrypoint, native completion, embedded context, exit 0 |

The fixtures are deliberately small and are not accuracy evaluation datasets.
The medium GPT-2 and 1B Gemma checks use the existing synthetic smoke modes;
full-size training of those two weight sets is not claimed.

## Collection and control

- Periodic phone context is persisted locally, with explicit source/unit fields.
- Per-run native events are valid one-object-per-line JSON and carry process
  RSS/HWM/CPU counters and the context available on the phone at emission time.
- A three-step Qwen smoke run received explicit controller pause/resume requests;
  both matching acknowledgements were emitted at training boundaries, then all
  three steps completed with exit 0.
- Opening system Settings and returning generated activity candidates associated
  with that live training run. Candidates do not assert human attention or
  trigger an automatic training policy.
- Freshness was checked against sample-start BOOTTIME, independently of the
  suspend-excluding monotonic event clock. No forced deep-sleep campaign was run.
- A CLI startup failure from an unwritable working directory emitted `run_failed`
  with exit 1; the corrected writable-directory run completed normally.

## Power boundary

The live charging session produces battery-side signed net power and excludes
charging intervals from discharge energy. MF-exclusive power stays null.

A clearly synthetic CSV component replay through the Android publisher verified
an analytical 22 J result over 4 covered seconds. Charging, plug transitions,
missing power and an oversized sampling gap were excluded (26.001 seconds).
This is a software check, not a physical energy measurement or calibration.

Real unplugged sampling was observed: approximately 4.462 V and -0.196 A gave
-0.874552 W battery-side net power; one 22.172-second valid window accumulated
19.548849 J. These are internal gauge-based estimates, not externally calibrated
energy or MF attribution.

The first USB removal exposed a lifecycle failure: this iQOO restarted adbd and
killed the detached collector's service cgroup. That attempt remains an interrupted
trial, not a successful continuous charging-transition recording. Subsequent
trials used Android native Wireless debugging with USB debugging disabled.
A 12-second host disconnect then preserved both process identities and continued
sampling (14.567 seconds of sample timestamp progress).

A later unplugged session collected 3,763 samples over approximately 3 hours
49 minutes, then stopped without a cleanup marker. No charging transition was
recorded in that session. On reconnection the adbd identity and debugging settings
had changed; retained evidence does not establish the cause of termination.
This is an interrupted trial, not proof of unattended recording reliability.

A final bounded physical regression recorded charging, unplugged discharge and
reconnection within one 17-sample session. Both adbd and collector PIDs remained
unchanged; the largest sample gap was 3.564 seconds. Its valid unplugged window
covered 10.335 seconds and accumulated 14.015322835 J, matching an independent
recalculation from the saved CSV. Plug boundaries and connected intervals were
excluded even when battery current remained negative just after reconnection.
Collection was then stopped explicitly and its cleanup marker verified.
This short-cycle pass does not resolve the interrupted overnight trial above.

Charging current or a simulated
BatteryService unplug must never be presented as device discharge measurement.
Sensor calibration and cross-firmware behavior are not claimed.

## Repository checks

- Strict host build with `OPERATORS_WARNINGS_AS_ERRORS=ON` and all 28 existing
  core CTest cases passed.
- The optional runtime header passed a standalone `-Wall -Wextra -Werror` compile.
- Package installation includes the new runtime header.
- Python and shell syntax checks passed.
- Release audit and whitespace checks are run before publishing the PR.

Two pre-existing strict-check blockers are fixed in a separate preparatory commit:
an unused profiling counter annotation and release-audit-safe wording of an
existing negative performance disclaimer. Neither changes training math.
The CI runner is updated from the retired `macos-14` image to the supported
`macos-15-intel` label so the existing workflow can execute.
