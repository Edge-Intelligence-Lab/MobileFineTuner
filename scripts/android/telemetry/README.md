# On-device training telemetry

A shared ADB/shell collection and native training feedback pipeline. Collection,
association and storage run **on the phone**, without host polling. Validated on an iQOO V2505A with non-root ADB shell UID
2000. Other firmware may restrict
some reads; this is not a cross-device guarantee.

## Start, build, run, pull

For charging-transition experiments, first enable Android's **Wireless debugging**
in Developer options, pair/connect the computer, and verify that secure Wi-Fi ADB
works. Then disable **USB debugging** for the recording window and select the
Wi-Fi device with `--serial` or `ANDROID_SERIAL`. The legacy `adb tcpip 5555`
connection alone is not sufficient on the validated iQOO: unplugging USB restarted
adbd and the system killed its service cgroup despite `nohup`/`setsid`.
`start` reports an unsuitable transport configuration; it never changes debugging
settings automatically. Keep the Wi-Fi network/debugging service available.

From the repository root:

```sh
python3 scripts/android/telemetry/telemetry.py start
python3 scripts/android/telemetry/build_training.py --deploy
adb shell "cd /data/local/tmp && \
  /data/local/tmp/mft-context-history/run_training.sh \
  /data/local/tmp/mft-context-history/bin/train_wikitext \
  --model_dir /path/on/phone/model --jsonl_train /path/on/phone/train.jsonl \
  --output_dir /sdcard/Download/MobileFineTunerOutputs/job_001"
python3 scripts/android/telemetry/telemetry.py status
python3 scripts/android/telemetry/telemetry.py pull
python3 scripts/android/telemetry/telemetry.py stop
```

Pass the normal training arguments to the wrapper; it sets `MFT_LOG_DIR` to the
current phone session and preserves the CLI's exit status. Native telemetry is
otherwise opt-in via that environment variable. `start` starts collection only.
The wrapper preserves the caller's working directory. Use a writable directory
for CLIs that create relative log/output paths (the example above uses
`/data/local/tmp`), and supply explicit asset/output paths.
For detached training, wrap this command in the usual `nohup` launcher with all
file descriptors redirected. The existing Qwen Android launcher can opt in with
`PHONE_TELEMETRY=1`.

| Deployed binary | Native entrypoint |
|---|---|
| `train_mmlu` | Qwen MMLU CSV |
| `train_wikitext` | Qwen WikiText / masked JSONL |
| `train_gpt2_small`, `train_gpt2_medium` | GPT-2 small / medium LoRA |
| `train_gpt2_small_full` | GPT-2 small full tuning |
| `train_gemma_270m`, `train_gemma_1b` | Gemma 270M / 1B LoRA |

`--serial` selects an ADB device. ADB defaults to `ANDROID_SERIAL` or a single
connected device. SDK/NDK tools are
discovered from the environment or SDK installation; override with `ADB`,
`ANDROID_SDK_ROOT`, or `ANDROID_NDK_ROOT`. Starting an already-running collector preserves
its code/session. Stop then start to deploy collector changes. Old sessions are
never deleted. Reboot or system termination ends collection; no automatic boot
restart, App service or retention policy is added.
An adbd restart also terminates shell-hosted collection/training; this is not
recoverable by detaching a process session. Start a new recording afterward.
An overnight trial also ended without cleanup after approximately 3 hours
49 minutes; its cause could not be established from retained evidence. This
shell workflow therefore supports bounded experiments, not guaranteed unattended
daily history. Check freshness while using its output.
Restore normal USB debugging after stopping the recording if needed.

## Sources and timing

| Readings | Phone source | Recording frequency |
|---|---|---|
| Percentage, voltage, plugged source | `dumpsys battery` / BatteryService | Every 3 seconds plus collection time |
| Battery current | sysfs `current_now`, otherwise batteryproperties CURRENT_NOW Binder call | Same; converted to A; source recorded |
| Battery temperature | typed `battery` thermal node, otherwise BatteryService | Same; source recorded; °C |
| AP/compute temperature | type-discovered thermal node, preferring `ap_therm` / `ap_thermal` / `soc_thermal` | Same; sensor type recorded; °C |
| Thermal severity | `dumpsys thermalservice` | Same; system severity code |
| Available/free/total memory | `/proc/meminfo` | Same; separate kB fields |
| Screen interactive / foreground package | `dumpsys power`, `dumpsys activity activities` | Same; observed state |
| Activity/charging events | filtered `logcat -b events`, plus snapshot differences | Event-driven trace; processor checks files every 200 ms |
| MF RSS, HWM, CPU time | `/proc/<pid>/status`, `/proc/<pid>/stat` | Native phase/step events and periodic per-run samples |
| Phase, optimizer step, loss, duration | Native Qwen / GPT-2 / Gemma code | Actual native boundaries |
| Pause/resume acknowledgement | Native cooperative control | When an explicit request takes effect |

A sample does not force a new sensor measurement: firmware refresh rate,
BatteryService caching and sequential collection skew remain. CSV records sample
start wall/monotonic/BOOTTIME and sample end monotonic/BOOTTIME. BOOTTIME includes
suspend and drives freshness, step elapsed time and energy integration; boot IDs
prevent cross-reboot matching.
Missing values are `NA` in CSV and `null` in JSON, never guessed defaults.

AP temperature is the named sensor, not guaranteed CPU junction temperature.
RSS includes resident mappings of this process, including shared pages, and does
not automatically attribute children or accelerator memory. HWM is process-wide
lifetime peak. CPU time is cumulative across threads. Foreground/screen activity
is an **interruption candidate**, not proof of human attention. Rapid transitions
can be absent from snapshots; events exposed by Android remain in the trace.
Source event time and observation time are separate.
RSS/HWM use inexpensive kernel counters and can be approximate; they are not
a page-table scan or exclusive-memory measurement.

## Phone files and controller contract

Phone root: `/sdcard/Download/MobileFineTunerLogs/<session>/`.

```text
context.csv                    periodic samples, 27 columns in this version
latest_context.json            atomic context + discharge energy coverage
context_events.jsonl           normalized system events and state differences
system_events.log              raw filtered Android event trace
session.txt, boot_id            frequency, units, sources, boot identity
collector.log, processor.log    diagnostics
runs/<wall_ms>_<pid>/
  run.json                     model family, argv, PID identity, boot ID
  training.jsonl               native phase/step/control/completion events
  latest_feedback.json         atomic latest native event
  resource_samples.jsonl       periodic process/context readings + terminal state
  latest_resource.json         atomic latest resource or terminal state
  interruptions.jsonl          candidates observed while this run is live
  control.request              controller-owned atomic request mailbox
```

The controller polls the three latest JSON files, checking age, boot ID and
terminal state. Native events embed recent context with `context_age_ms` and
`context_stale` (unavailable or older than 10 seconds). Short steps can share one
sensor sample. A very short run can have no periodic process sample, while its
native events still read its memory directly. A killed process cannot report
successful completion; the monitor records disappearance with unknown exit
status when observed. No successful result is fabricated after process death.
The shared CSV's training PID/RSS is a single-run hint (newest live registered
run); use per-run resources to distinguish simultaneous training processes.

Controller requests are regular files, written via temporary file + atomic rename:
`pause <unique_request_id>` or `resume <unique_request_id>`. Host convenience:
set `RUN_ID` to the run directory name printed by the native CLI.

```sh
python3 scripts/android/telemetry/telemetry.py pause --run-id "$RUN_ID"
python3 scripts/android/telemetry/telemetry.py resume --run-id "$RUN_ID"
```

The command reports request submission. Actual `pause_ack` / `resume_ack` with the
matching ID appear in `training.jsonl`. Requests are checked before an optimizer
step, after any existing scheduler sleep. A late request after the final boundary
may receive no action before completion. Always use a new request ID. No activity
policy automatically pauses training. Pausing keeps the process/weights/optimizer
in RAM; it is **not** a persistent checkpoint or recovery from process death.
Scheduling policy and persistent checkpoint implementation are outside this telemetry module.

Pulling preserves raw files and also produces `readable_context.csv` and per-run
`training_context.csv`. These readable exports are conveniences; the original
phone records remain the source of truth.

## Power and energy meaning

`battery_net_power_w = BatteryService voltage (mV)/1000 × current (µA)/1e6`.
Positive is net battery charging, negative is discharge under the Android current
contract. Plugged-in readings are neither charger input nor whole-device load.

`device_discharge_energy_j` uses trapezoidal integration between consecutive
samples with all AC/USB/wireless/dock sources explicitly false, finite non-positive power and gaps at most 10 seconds.
Valid duration is `energy_covered_s`; other intervals are `energy_excluded_s`.
No valid window means energy `null`, not zero. Per-run integration covers monitored
intervals while that process lives, including pauses and other apps. Boundary
fragments/short runs are not extrapolated. Battery percentage change is a coarse
observed change, not MF attribution.

`mf_exclusive_power_w` is always `null`. Internal public/shell readings cannot
isolate precise MF-only power during arbitrary concurrent workloads. Root might
expose vendor counters but does not make battery current a process-only meter.
No baseline subtraction or power model is silently labeled a measurement.

## Validation and experiment comparability

All seven Android entrypoints compile and deploy. The end-to-end check uses a
random tiny Qwen fixture through the real `train_mmlu` loop: three optimizer steps,
explicit pause/resume, and foreground app changes. This checks recording, not
pretrained accuracy/performance or full training of all seven variants. See [validation notes](VALIDATION.md) for the exact hardware checks and limits. No meter calibration or arbitrary-firmware
reliability claim is made.

Training math, datasets, seeds and hyperparameters are preserved. Telemetry adds
file/system-query overhead: compared experiments must use the same telemetry
setup. Existing training metrics and CSV schemas are preserved; telemetry adds separate
files. No predictor, scheduling policy, App UI,
automatic log deletion or external meter is added.

The readable export uses UTC wall time. `system_events.log` and foreground package
history may contain personal activity: inspect them before sharing logs publicly.
