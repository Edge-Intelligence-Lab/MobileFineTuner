#!/system/bin/sh
# Device-side context history. No host polling is needed after start.
set -u
base="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
root=/sdcard/Download/MobileFineTunerLogs
pid_file="$base/logger.pid"

is_running() {
    [ -f "$pid_file" ] || return 1
    pid="$(cat "$pid_file")"
    case "$pid" in ''|*[!0-9]*) return 1 ;; esac
    kill -0 "$pid" 2>/dev/null || return 1
    tr '\000' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "$base/phone_logger.sh _run"
}

case "${1:-status}" in
    start)
        if is_running; then
            printf 'Already running: pid=%s\n' "$pid"
            cat "$base/current_session"
            exit 0
        fi
        mkdir -p "$root"
        session="$root/$(date +%Y%m%d_%H%M%S)_$$"
        mkdir -p "$session"
        printf '%s\n' "$session" > "$base/current_session"
        nohup setsid /system/bin/sh "$base/phone_logger.sh" _run "$session" > "$session/collector.log" 2>&1 < /dev/null &
        printf '%s\n' "$!" > "$pid_file"
        printf 'Started: %s\n' "$session"
        ;;
    stop)
        if is_running; then
            kill -TERM "$pid"
            printf 'Stop requested: pid=%s\n' "$pid"
        else
            printf 'Not running\n'
        fi
        ;;
    status)
        if is_running; then printf 'Running: pid=%s\n' "$pid"; else printf 'Not running\n'; fi
        if [ -f "$base/current_session" ]; then
            session="$(cat "$base/current_session")"
            printf 'Session: %s\n' "$session"
            [ ! -f "$session/context.csv" ] || wc -l "$session/context.csv"
        fi
        ;;
    _run)
        session="$2"
        csv="$session/context.csv"
        processor_pid=
        activity_pid=
        cleanup() {
            kill "$processor_pid" "$activity_pid" 2>/dev/null || true
            wait
            date +%s > "$session/stopped_epoch_s"
        }
        trap cleanup EXIT
        trap 'exit 0' TERM INT
        printf 'wall_ms,monotonic_ms,battery_percent,battery_temp_c,ap_temp_c,ap_sensor,thermal_status,voltage_v,current_a,battery_net_power_w,system_available_kb,system_free_kb,system_total_kb,screen_interactive,foreground_package,ac_powered,usb_powered,wireless_powered,training_pid,training_rss_kb,current_source,battery_temp_source,charge_counter_uah,sample_end_monotonic_ms,sample_end_boottime_ms,dock_powered,sample_start_boottime_ms\n' > "$csv"
        printf 'schema_version=1\ninterval_seconds=3_plus_collection_time\nclock=wall_ms_and_CLOCK_MONOTONIC\nstorage=device_local_csv_jsonl\npower=battery_side_signed_net_power_estimate\nvoltage_source=BatteryService_mV\ncurrent_source=sysfs_uA_or_batteryproperties_CURRENT_NOW_uA\ntemperature_source=typed_sysfs_or_BatteryService\nmemory_source=proc_meminfo_and_proc_pid_status\nactivity_source=dumpsys_and_logcat_events\nmissing=NA_in_csv_null_in_json\nenergy=trapezoid_unplugged_discharge_only_max_gap_10s\n' > "$session/session.txt"
        cat /proc/sys/kernel/random/boot_id > "$session/boot_id" 2>/dev/null || true
        printf 'adbd_pid_at_start=%s\nadb_usb_debug_at_start=%s\nadb_wifi_debug_at_start=%s\n' \
            "$(pidof adbd 2>/dev/null)" "$(settings get global adb_enabled 2>/dev/null)" \
            "$(settings get global adb_wifi_enabled 2>/dev/null)" >> "$session/session.txt"
        logcat -b events -v epoch -T 1 screen_toggled:I power_screen_state:I wm_set_resumed_activity:I battery_status:I battery_level:I '*:S' > "$session/system_events.log" 2> "$session/activity_reader.log" &
        activity_pid=$!
        "$base/context_processor" "$session" >> "$session/processor.log" 2>&1 &
        processor_pid=$!
        while true; do
            if ! kill -0 "$processor_pid" 2>/dev/null; then
                printf 'Context processor exited; see processor.log\n' >&2
                exit 1
            fi
            times="$("$base/clock")"
            start_boot="$("$base/clock" --boottime)"
            train_pid="$("$base/context_processor" --training-pid "$session")"
            if [ -z "$train_pid" ]; then
                train_pid="$(pidof train_mmlu train_qnli train_wikitext 2>/dev/null | awk '{print $1}')"
            fi
            battery="$(dumpsys battery 2>/dev/null)"
            sample="$(MFT_BATTERY_DUMP="$battery" MFT_INCLUDE_PROVENANCE=1 "$base/device_sample.sh" "${train_pid:-}")"
            charge="$(printf '%s\n' "$battery" | awk -F: '
                /AC powered:/ {gsub(/ /,"",$2); ac=$2}
                /USB powered:/ {gsub(/ /,"",$2); usb=$2}
                /Wireless powered:/ {gsub(/ /,"",$2); wireless=$2}
                /Dock powered:/ {gsub(/ /,"",$2); dock=$2}
                /^[[:space:]]*voltage:/ {voltage=$2+0}
                END {printf "%s,%s,%s,%s,%s", (ac != "" ? ac : "NA"), (usb != "" ? usb : "NA"), (wireless != "" ? wireless : "NA"), (voltage > 0 ? voltage/1000 : "NA"), (dock != "" ? dock : "NA")}')"
            memory="$(awk '/^MemAvailable:/ {a=$2} /^MemFree:/ {f=$2} /^MemTotal:/ {t=$2}
                END {printf "%s,%s,%s", (a != "" ? a : "NA"), (f != "" ? f : "NA"), (t != "" ? t : "NA")}' /proc/meminfo)"
            screen="$(dumpsys power 2>/dev/null | awk '/mIsInteractive:/ {print $2; exit}')"
            foreground="$(dumpsys activity activities 2>/dev/null | awk '
                /topResumedActivity=|ResumedActivity:/ {
                    if (match($0, /[A-Za-z0-9_][A-Za-z0-9._]*\/[^[:space:]]+/)) {
                        value=substr($0,RSTART,RLENGTH); split(value,parts,"/"); print parts[1]; exit
                    }
                }')"
            thermal="$(dumpsys thermalservice 2>/dev/null | awk '/^Thermal Status:/ {print $3; exit}')"
            values="$(printf '%s\n' "$sample" | awk -F '\t' -v charge="$charge" '
                function number(value) {return value ~ /^-?[0-9]+([.][0-9]+)?$/}
                {
                    split(charge,c,",")
                    battery=number($2)?$2:"NA"
                    temp=number($9)?$9/1000:(number($3)?$3/10:"NA")
                    ap=number($10)?$10/1000:"NA"
                    current=(number($5) && $5 != -2147483648)?$5/1000000:"NA"
                    power=(number(c[4]) && number(current))?c[4]*current:"NA"
                    printf "%s,%s,%s,%s,%s,%s,%s,%s", battery,temp,ap,$11,c[4],current,power,$12
                }')"
            # Reorder the compact sampler values into one fixed CSV record.
            row="$(printf '%s\n' "$values" | awk -F, -v times="$times" -v thermal="${thermal:-NA}" \
                -v memory="$memory" -v screen="${screen:-NA}" -v foreground="${foreground:-NA}" \
                -v charge="$charge" -v pid="${train_pid:-NA}" '
                {split(charge,c,","); printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
                    times,$1,$2,$3,$4,thermal,$5,$6,$7,memory,screen,foreground,c[1],c[2],c[3],pid "," $8}')"
            provenance="$(printf '%s\n' "$sample" | awk -F '\t' '{printf "%s,%s,%s",$6,$16,$7}')"
            dock="$(printf '%s' "$charge" | awk -F, '{print $5}')"
            printf '%s,%s,%s,%s,%s\n' "$row" "$provenance" "$("$base/clock" --sample-end)" "$dock" "$start_boot" >> "$csv"
            sleep 3
        done
        ;;
    *) printf 'Usage: phone_logger.sh start|stop|status\n' >&2; exit 2 ;;
esac
