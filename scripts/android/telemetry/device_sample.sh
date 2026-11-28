#!/system/bin/sh

pid="${1:-}"
battery="${MFT_BATTERY_DUMP:-$(dumpsys battery 2>/dev/null)}"

field() {
    printf '%s\n' "${battery}" | awk -F: -v key="$1" '{
        name=$1
        gsub(/^[ \t]+|[ \t]+$/, "", name)
        if (name == key) {
            gsub(/^[ \t]+|[ \t]+$/, "", $2)
            print $2
            exit
        }
    }'
}

read_first() {
    for path in "$@"; do
        if [ -r "${path}" ]; then
            value="$(cat "${path}" 2>/dev/null)"
            if [ -n "${value}" ]; then
                printf '%s' "${value}"
                return
            fi
        fi
    done
    printf 'NA'
}

read_max() {
    max=""
    for path in "$@"; do
        if [ -r "${path}" ]; then
            value="$(cat "${path}" 2>/dev/null)"
            case "${value}" in
                ''|*[!0-9-]*) continue ;;
            esac
            if [ -z "${max}" ] || [ "${value}" -gt "${max}" ]; then max="${value}"; fi
        fi
    done
    if [ -n "${max}" ]; then printf '%s' "${max}"; else printf 'NA'; fi
}

read_battery_property_i32() {
    property_id="$1"
    hex="$(service call batteryproperties 1 i32 "${property_id}" 2>/dev/null \
        | sed -nE 's/.*00000001 ([0-9a-fA-F]{8}).*/\1/p' \
        | head -1)"
    if [ -z "${hex}" ]; then
        printf 'NA'
        return
    fi
    value=$((0x${hex}))
    if [ "${value}" -ge 2147483648 ]; then value=$((value - 4294967296)); fi
    printf '%s' "${value}"
}

level="$(field 'level')"
battery_temp_raw="$(field 'temperature')"
battery_voltage_raw="$(read_first /sys/class/power_supply/battery/voltage_now)"
if [ "${battery_voltage_raw}" = "NA" ] || [ "${battery_voltage_raw}" = "0" ]; then
    battery_voltage_raw="$(field 'voltage')"
fi
current_now_raw="$(read_first /sys/class/power_supply/battery/current_now /sys/class/power_supply/bms/current_now)"
current_source="sysfs_uA"
if [ "${current_now_raw}" = "NA" ]; then
    current_property="$(read_battery_property_i32 2)"
    manufacturer="$(getprop ro.product.manufacturer 2>/dev/null)"
    case "${current_property}" in
        NA) current_source="unavailable" ;;
        *)
            case "${manufacturer}" in
                HUAWEI|Huawei|huawei|PTAC|ptac)
                    # Huawei JAD-AL50 exposes the Binder property in mA.
                    current_now_raw=$((current_property * 1000))
                    current_source="batteryproperties_mA"
                    ;;
                *)
                    # Android API contract: BATTERY_PROPERTY_CURRENT_NOW is uA.
                    current_now_raw="${current_property}"
                    current_source="batteryproperties_uA"
                    ;;
            esac
            ;;
    esac
fi
charge_counter_raw="$(read_first /sys/class/power_supply/battery/charge_counter /sys/class/power_supply/bms/charge_counter)"
if [ "$charge_counter_raw" = NA ]; then charge_counter_raw="$(field 'Charge counter')"; fi
battery_status="$(read_first /sys/class/power_supply/battery/status)"
if [ "${battery_status}" = "NA" ]; then battery_status="$(field 'status')"; fi

# Resolve the identity of each node, not a manufacturer's numeric zone index.
# One awk process reads the files; no subprocess is started for each sensor.
# Keep the existing 15-column output and millidegree temperature units.
thermal_root="${MFT_THERMAL_ROOT:-/sys/class/thermal}"
thermal_readings="$(awk '
    function valid(raw) {
        return raw ~ /^-?[0-9]+$/ && raw >= -40000 && raw <= 150000
    }
    {
        type = $1
        base = FILENAME
        sub(/\/type$/, "", base)
        if (type ~ /(trip|threshold|lvl|bcl|ibat)/) next
        preferred = (type == "ap_therm" || type == "ap_thermal" || type == "soc_thermal")
        compute = (type ~ /^(cpu|gpu)/ || type == "cpuss_gpuss_usr")
        if (type != "battery" && !preferred && !compute) next
        path = base "/temp"
        raw = ""
        read_ok = (getline raw < path)
        close(path)
        if (read_ok != 1 || !valid(raw)) next
        if (type == "battery") {
            if (!battery_found || raw > battery) battery = raw
            battery_found = 1
        } else if (preferred) {
            if (!preferred_found || raw > preferred_value) {
                preferred_value = raw
                preferred_name = type
            }
            preferred_found = 1
        } else if (compute) {
            if (!compute_found || raw > compute_value) {
                compute_value = raw
                compute_name = type
            }
            compute_found = 1
        }
    }
    END {
        printf "%s %s %s", battery_found ? battery : "NA",
            preferred_found ? preferred_value : (compute_found ? compute_value : "NA"),
            preferred_found ? preferred_name : (compute_found ? compute_name : "NA")
    }
' "${thermal_root}"/thermal_zone*/type 2>/dev/null)"
battery_thermal_raw="$(printf '%s\n' "${thermal_readings}" | awk '{print $1}')"
thermal_max_raw="$(printf '%s\n' "${thermal_readings}" | awk '{print $2}')"
thermal_zone="$(printf '%s\n' "${thermal_readings}" | awk '{print $3}')"
battery_thermal_raw="${battery_thermal_raw:-NA}"
battery_temp_source=typed_sysfs_battery
thermal_max_raw="${thermal_max_raw:-NA}"
thermal_zone="${thermal_zone:-NA}"
if [ "${battery_thermal_raw}" = "NA" ]; then
    battery_temp_source=BatteryService_deciC
    case "${battery_temp_raw}" in
        ''|*[!0-9-]*) battery_thermal_raw="NA" ;;
        *) battery_thermal_raw=$((battery_temp_raw * 100)) ;;
    esac
fi

rss_kb="NA"
if [ -n "${pid}" ] && [ -r "/proc/${pid}/status" ]; then
    rss_kb="$(awk '/VmRSS:/{print $2; exit}' "/proc/${pid}/status")"
fi

cpu0_khz="$(read_first /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)"
cpu4_khz="$(read_first /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq)"
cpu7_khz="$(read_first /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq)"
device_epoch_s="$(date +%s 2>/dev/null || printf 'NA')"

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
    "${device_epoch_s}" "${level:-NA}" "${battery_temp_raw:-NA}" \
    "${battery_voltage_raw:-NA}" "${current_now_raw:-NA}" "${current_source}" \
    "${charge_counter_raw:-NA}" "${battery_status:-NA}" \
    "${battery_thermal_raw}" "${thermal_max_raw}" "${thermal_zone}" "${rss_kb:-NA}" \
    "${cpu0_khz}" "${cpu4_khz}" "${cpu7_khz}"
if [ "${MFT_INCLUDE_PROVENANCE:-0}" = 1 ]; then printf '\t%s' "$battery_temp_source"; fi
printf '\n'
