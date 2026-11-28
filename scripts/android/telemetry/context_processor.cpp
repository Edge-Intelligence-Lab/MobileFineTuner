// Phone-side publisher: snapshots, observed state changes, activity trace and
// per-run resource samples. Invoked by phone_logger.sh, not by the host.
#include "finetune_ops/core/runtime_feedback.h"
#include <csignal>
#include <map>
#include <functional>

using namespace mft;
namespace {
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::istringstream in(s);
    for (std::string part; std::getline(in, part, ',');) v.push_back(part);
    return v;
}
std::string value(const std::string& s) {
    if (s.empty() || s == "NA") return "null";
    if (s == "true" || s == "false") return s;
    char* end; std::strtod(s.c_str(), &end);
    return *end == '\0' ? s : quote(s);
}
void append(const std::string& path, const std::string& line) {
    std::ofstream f(path, std::ios::app);
    if (!(f << line << '\n')) std::cerr << "Cannot append " << path << '\n';
}
void tail(const std::string& path, std::streamoff& pos,
          const std::function<void(const std::string&)>& consume) {
    std::ifstream f(path); if (!f) return; f.seekg(pos);
    std::string line;
    while (std::getline(f, line)) {
        if (f.eof()) break; // Retry a partial line after its writer finishes.
        pos = f.tellg(); consume(line);
    }
}
struct Energy {
    double joules = 0, covered_s = 0, excluded_s = 0;
    void add(double dt, double prev_power, double power, bool unplugged) {
        if (!(dt > 0)) return;
        if (dt <= 10 && unplugged && std::isfinite(prev_power) && std::isfinite(power) &&
            prev_power <= 0 && power <= 0) {
            joules += -(prev_power + power) * .5 * dt; covered_s += dt;
        } else excluded_s += dt;
    }
    std::string fields() const {
        return "\"device_discharge_energy_j\":" + (covered_s > 0 ? number(joules) : "null") +
            ",\"energy_covered_s\":" + number(covered_s) + ",\"energy_excluded_s\":" + number(excluded_s);
    }
};
struct Run { bool was_alive = false, ended = false; double last_sample = NAN, power = NAN;
    bool unplugged = false; Energy energy; };
}
int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--training-pid") {
        std::error_code ec;
        const std::string root = std::string(argv[2]) + "/runs";
        std::string newest; int selected = 0;
        if (!std::filesystem::exists(root, ec)) return 0;
        for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
            if (!entry.is_directory()) continue;
            auto dir = entry.path().string(), meta = read_file(dir + "/run.json");
            double pid = json_number(meta, "pid");
            if (!std::isfinite(pid) || pid <= 0 || process_start_ticks(int(pid)) != json_number(meta, "process_start_ticks")) continue;
            auto feedback = read_file(dir + "/latest_feedback.json");
            if (feedback.find("\"event\":\"run_completed\"") != std::string::npos ||
                feedback.find("\"event\":\"run_failed\"") != std::string::npos) continue;
            if (dir > newest) { newest = dir; selected = int(pid); }
        }
        if (selected) std::cout << selected << '\n';
        return 0;
    }
    if (argc != 2) return 2;
    const std::string session = argv[1], boot = boot_id();
    std::signal(SIGTERM, stop); std::signal(SIGINT, stop);
    std::streamoff csv_pos = 0, activity_pos = 0;
    std::vector<std::string> keys, previous;
    std::map<std::string, Run> runs;
    Energy energy; double prev_time = NAN, prev_power = NAN;
    bool prev_unplugged = false;
    auto event = [&](const std::string& name, const std::string& extra) {
        const auto row = "{\"schema_version\":1,\"event\":" + quote(name) +
            ",\"wall_ms\":" + std::to_string(wall_ms()) + ",\"observed_monotonic_ms\":" +
            std::to_string(monotonic_ms()) + ",\"boot_id\":" + quote(boot) + ',' + extra + '}';
        append(session + "/context_events.jsonl", row);
        const bool candidate = extra.find("\"interruption_candidate\":true") != std::string::npos ||
            (name == "state_changed" && extra.find("\"screen_interactive\":true") != std::string::npos &&
             (extra.find("\"field\":\"screen_interactive\"") != std::string::npos ||
              extra.find("\"field\":\"foreground_package\"") != std::string::npos));
        if (!candidate) return;
        std::error_code ec;
        if (!std::filesystem::exists(session + "/runs", ec)) return;
        for (const auto& entry : std::filesystem::directory_iterator(session + "/runs", ec)) {
            if (!entry.is_directory()) continue;
            const auto dir = entry.path().string(), meta = read_file(dir + "/run.json");
            double pid = json_number(meta, "pid");
            if (!std::isfinite(pid) || pid <= 0 || process_start_ticks(int(pid)) != json_number(meta, "process_start_ticks")) continue;
            auto feedback = read_file(dir + "/latest_feedback.json");
            if (feedback.find("\"event\":\"run_completed\"") != std::string::npos ||
                feedback.find("\"event\":\"run_failed\"") != std::string::npos) continue;
            append(dir + "/interruptions.jsonl", "{\"event\":\"user_interruption_candidate\",\"run_id\":" +
                quote(entry.path().filename().string()) + ",\"user_interaction_proven\":false,\"source_event\":" + row + '}');
        }
    };
    while (running) {
        tail(session + "/context.csv", csv_pos, [&](const std::string& line) {
            auto fields = split(line);
            if (keys.empty()) { keys = fields; return; }
            if (fields.size() != keys.size() || fields.size() != 27) {
                event("sample_rejected", "\"reason\":\"unexpected_column_count\""); return;
            }
            std::string context = "{\"schema_version\":1,\"boot_id\":" + quote(boot);
            for (size_t i = 0; i < keys.size(); ++i) context += ',' + quote(keys[i]) + ':' + value(fields[i]);
            // BOOTTIME includes suspend and is not changed by wall-clock updates.
            const double t = std::stod(fields[24]), p = fields[9] == "NA" ? NAN : std::stod(fields[9]);
            const bool unplugged = fields[15] == "false" && fields[16] == "false" && fields[17] == "false" && fields[25] == "false";
            energy.add((t - prev_time) / 1000, prev_power, p, unplugged && prev_unplugged);
            context += ',' + energy.fields() + ",\"mf_exclusive_power_w\":null}";
            atomic_write(session + "/latest_context.json", context);
            if (!previous.empty()) {
                for (int i : {2, 6, 13, 14, 15, 16, 17, 25}) {
                    if (fields[i] != previous[i]) {
                        event("state_changed", "\"field\":" + quote(keys[i]) + ",\"previous\":" + value(previous[i]) +
                            ",\"value\":" + value(fields[i]) + ",\"sample_monotonic_ms\":" + fields[1] +
                            ",\"source\":\"periodic_snapshot\",\"screen_interactive\":" + value(fields[13]));
                    }
                }
            }
            std::error_code ec;
            const std::string run_root = session + "/runs";
            if (std::filesystem::exists(run_root, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(run_root, ec)) {
                    if (!entry.is_directory()) continue;
                    const auto dir = entry.path().string(), id = entry.path().filename().string();
                    auto meta = read_file(dir + "/run.json");
                    double pid_value = json_number(meta, "pid"); if (!std::isfinite(pid_value) || pid_value <= 0) continue;
                    auto& run = runs[id];
                    if (run.ended) continue;
                    int pid = int(pid_value);
                    bool alive = process_start_ticks(pid) == json_number(meta, "process_start_ticks");
                    auto feedback = read_file(dir + "/latest_feedback.json");
                    bool completed = feedback.find("\"event\":\"run_completed\"") != std::string::npos ||
                                     feedback.find("\"event\":\"run_failed\"") != std::string::npos;
                    if (alive && !completed) {
                        run.energy.add((t - run.last_sample) / 1000, run.power, p, unplugged && run.unplugged);
                        const std::string resource = "{\"schema_version\":1,\"event\":\"resource_sample\",\"run_id\":" +
                            quote(id) + ",\"pid\":" + std::to_string(pid) + ",\"wall_ms\":" + std::to_string(wall_ms()) +
                            ",\"monotonic_ms\":" + std::to_string(monotonic_ms()) + ',' + process_fields(pid) +
                            ",\"context\":" + context + ",\"context_age_ms\":" +
                            number(boottime_ms() - std::stod(fields[26])) + ',' + run.energy.fields() + ",\"mf_exclusive_power_w\":null}";
                        append(dir + "/resource_samples.jsonl", resource);
                        atomic_write(dir + "/latest_resource.json", resource);
                        run.last_sample = t; run.power = p; run.unplugged = unplugged; run.was_alive = true;
                    } else {
                        // A completed run or a vanished process is terminal; exit status
                        // is unknown unless the native CLI wrote its own completion.
                        run.ended = true;
                        const auto terminal = "{\"event\":\"monitoring_ended\",\"run_id\":" + quote(id) +
                            ",\"monotonic_ms\":" +
                            std::to_string(monotonic_ms()) + ",\"native_completion_recorded\":" +
                            (completed ? "true" : "false") + ',' + run.energy.fields() + '}';
                        append(dir + "/resource_samples.jsonl", terminal);
                        atomic_write(dir + "/latest_resource.json", terminal);
                    }
                }
            }
            previous = fields; prev_time = t; prev_power = p; prev_unplugged = unplugged;
        });
        tail(session + "/system_events.log", activity_pos, [&](const std::string& line) {
            for (const std::string tag : {"screen_toggled", "power_screen_state", "wm_set_resumed_activity", "battery_status", "battery_level"}) {
                auto at = line.find(tag); if (at == std::string::npos || line.find(':', at + tag.size()) == std::string::npos) continue;
                // Keep system timestamp and raw payload. Observation time is explicitly
                // separate; foreground/screen activity is only a candidate interruption.
                char* end; double epoch_s = std::strtod(line.c_str(), &end);
                const bool activity = tag != "battery_status" && tag != "battery_level";
                event("system_activity", "\"tag\":" + quote(tag) + ",\"interruption_candidate\":" +
                      (activity ? "true" : "false") + ",\"source_wall_ms\":" +
                      (end == line.c_str() ? "null" : number(epoch_s * 1000)) + ",\"raw\":" + quote(line));
                break;
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return 0;
}
