#pragma once
// Opt-in telemetry for native training CLIs. No dependency on Android/root.
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <utility>
#include <unistd.h>
#include <time.h>

namespace mft {
inline int64_t monotonic_ms() {
    timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec) * 1000 + t.tv_nsec / 1000000;
}
inline int64_t wall_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
inline int64_t boottime_ms() {
#ifdef CLOCK_BOOTTIME
    timespec t{};
    if (clock_gettime(CLOCK_BOOTTIME, &t) == 0)
        return int64_t(t.tv_sec) * 1000 + t.tv_nsec / 1000000;
#endif
    return monotonic_ms();
}
inline std::string quote(const std::string& s) {
    std::ostringstream out; out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << char(c);
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else out << char(c);
    }
    return out.str() + '"';
}
inline std::string number(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o; o.imbue(std::locale::classic());
    o << std::setprecision(12) << v; return o.str();
}
inline std::string read_file(const std::string& path) {
    std::ifstream f(path); std::ostringstream s; s << f.rdbuf(); return s.str();
}
inline bool atomic_write(const std::string& path, const std::string& value) {
    const auto tmp = path + ".tmp." + std::to_string(getpid());
    {
        std::ofstream f(tmp);
        f << value << '\n'; f.flush();
        if (!f) { std::remove(tmp.c_str()); return false; }
        f.close();
        if (f.fail()) { std::remove(tmp.c_str()); return false; }
    }
    if (std::rename(tmp.c_str(), path.c_str()) == 0) return true;
    std::remove(tmp.c_str()); return false;
}
// Read a numeric field from the flat JSON objects produced by this module.
inline double json_number(const std::string& s, const std::string& key) {
    auto p = s.find('"' + key + '"');
    if (p == std::string::npos) return NAN;
    p = s.find(':', p); if (p == std::string::npos) return NAN;
    char* end = nullptr; const char* start = s.c_str() + p + 1;
    double v = std::strtod(start, &end); return end == start ? NAN : v;
}
inline std::string boot_id() {
    auto s = read_file("/proc/sys/kernel/random/boot_id");
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}
inline std::string process_fields(int pid) {
    double rss = NAN, hwm = NAN, cpu = NAN;
    std::ifstream f("/proc/" + std::to_string(pid) + "/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss = std::strtod(line.c_str() + 6, nullptr);
        if (line.rfind("VmHWM:", 0) == 0) hwm = std::strtod(line.c_str() + 6, nullptr);
    }
    auto stat = read_file("/proc/" + std::to_string(pid) + "/stat");
    auto end = stat.rfind(')');
    if (end != std::string::npos) {
        std::istringstream fields(stat.substr(end + 2)); std::vector<std::string> v;
        for (std::string s; fields >> s;) v.push_back(s);
        if (v.size() > 12) cpu = (std::stod(v[11]) + std::stod(v[12])) * 1000.0 / sysconf(_SC_CLK_TCK);
    }
    return "\"process_rss_kb\":" + number(rss) + ",\"process_hwm_kb\":" + number(hwm) +
           ",\"process_cpu_ms\":" + number(cpu);
}
inline double process_start_ticks(int pid) {
    auto stat = read_file("/proc/" + std::to_string(pid) + "/stat");
    auto end = stat.rfind(')'); if (end == std::string::npos) return NAN;
    std::istringstream fields(stat.substr(end + 2)); std::string s;
    for (int i = 0; i <= 19; ++i) if (!(fields >> s)) return NAN;
    return std::strtod(s.c_str(), nullptr);
}
inline std::string context_fields(const std::string& session, int64_t now) {
    auto context = read_file(session + "/latest_context.json");
    while (!context.empty() && (context.back() == '\n' || context.back() == '\r')) context.pop_back();
    const double stamp = json_number(context, "monotonic_ms");
    const double boot_stamp = json_number(context, "sample_start_boottime_ms");
    static const auto current_boot = boot_id();
    const bool same_boot = !current_boot.empty() && context.find(quote(current_boot)) != std::string::npos;
    const bool valid = same_boot && std::isfinite(stamp) && stamp <= now && context.size() > 2 && context.front() == '{';
    if (!valid) return "\"context\":null,\"context_age_ms\":null,\"context_stale\":true";
    const double age = std::isfinite(boot_stamp) ? boottime_ms() - boot_stamp : now - stamp;
    return "\"context\":" + context + ",\"context_age_ms\":" + number(age) +
           ",\"context_stale\":" + (age < 0 || age > 10000 ? "true" : "false");
}

class RuntimeFeedback {
    std::string session_, dir_, run_id_, phase_ = "initializing", request_id_, boot_;
    std::ofstream events_;
    int step_ = 0; int64_t step_start_ = 0, sequence_ = 0;
    bool active_ = false, failed_ = false;
    double start_battery_ = NAN;
    void write_event(const std::string& event, const std::string& extra = "") {
        if (!active_) return;
        auto mono = monotonic_ms();
        std::string row = "{\"schema_version\":1,\"run_id\":" + quote(run_id_) +
            ",\"boot_id\":" + quote(boot_) + ",\"pid\":" + std::to_string(getpid()) +
            ",\"sequence\":" + std::to_string(++sequence_) + ",\"event\":" + quote(event) +
            ",\"wall_ms\":" + std::to_string(wall_ms()) + ",\"monotonic_ms\":" + std::to_string(mono) +
            ",\"boottime_ms\":" + std::to_string(boottime_ms()) +
            ",\"step\":" + std::to_string(step_) + ",\"phase\":" + quote(phase_) + ',' +
            process_fields(getpid()) + ',' + context_fields(session_, mono) +
            ",\"battery_percent_change_from_start\":" +
            number(json_number(read_file(session_ + "/latest_context.json"), "battery_percent") - start_battery_) +
            ",\"mf_exclusive_power_w\":null" + (extra.empty() ? "" : ',' + extra) + '}';
        events_ << row << '\n'; events_.flush();
        if ((!events_ || !atomic_write(dir_ + "/latest_feedback.json", row)) && !failed_) {
            std::cerr << "[MFT telemetry] Failed to persist feedback: " << dir_ << '\n'; failed_ = true;
        }
    }
    std::pair<std::string, std::string> command() {
        std::istringstream in(read_file(dir_ + "/control.request"));
        std::string action, id; in >> action >> id; return {action, id};
    }
public:
    static RuntimeFeedback& instance() { static RuntimeFeedback r; return r; }
    void start(const std::string& model, int argc, char** argv) {
        const char* path = std::getenv("MFT_LOG_DIR"); if (!path || !*path) return;
        session_ = path; boot_ = boot_id();
        run_id_ = std::to_string(wall_ms()) + "_" + std::to_string(getpid());
        dir_ = session_ + "/runs/" + run_id_;
        try { std::filesystem::create_directories(dir_); }
        catch (const std::exception& e) { std::cerr << "[MFT telemetry] " << e.what() << '\n'; return; }
        events_.open(dir_ + "/training.jsonl", std::ios::app);
        if (!events_) { std::cerr << "[MFT telemetry] Cannot open " << dir_ << '\n'; return; }
        std::string config = "{\"schema_version\":1,\"model\":" + quote(model) +
            ",\"run_id\":" + quote(run_id_) + ",\"pid\":" + std::to_string(getpid()) +
            ",\"boot_id\":" + quote(boot_) + ",\"process_start_ticks\":" + number(process_start_ticks(getpid())) + ",\"argv\":[";
        for (int i = 0; i < argc; ++i) config += (i ? "," : "") + quote(argv[i]);
        config += "]}";
        if (!atomic_write(dir_ + "/run.json", config)) {
            std::cerr << "[MFT telemetry] Cannot persist run metadata: " << dir_ << '\n'; return;
        }
        start_battery_ = json_number(read_file(session_ + "/latest_context.json"), "battery_percent");
        active_ = true;
        write_event("run_started");
        std::cerr << "[MFT telemetry] " << dir_ << '\n';
    }
    void phase(const std::string& value) {
        if (!active_) return;
        if (phase_ != value) { write_event("phase_finished"); phase_ = value; write_event("phase_started"); }
    }
    // The controller writes requests; no screen/foreground policy lives here.
    // Pause keeps memory in place. This is NOT a checkpoint across process death.
    void step_begin(int step) {
        if (!active_) return;
        step_ = step;
        auto c = command();
        if (!c.second.empty() && c.second != request_id_) {
            request_id_ = c.second;
            if (c.first == "pause") {
                phase("paused"); write_event("pause_ack", "\"request_id\":" + quote(c.second));
                while (true) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    auto next = command();
                    if (!next.second.empty() && next.second != request_id_) {
                        request_id_ = next.second;
                        if (next.first == "resume") {
                            write_event("resume_ack", "\"request_id\":" + quote(next.second)); break;
                        }
                        write_event(next.first == "pause" ? "pause_ack" : "control_rejected",
                                    "\"request_id\":" + quote(next.second));
                    }
                }
            } else {
                write_event(c.first == "resume" ? "resume_ack" : "control_rejected",
                            "\"request_id\":" + quote(c.second));
            }
        }
        step_start_ = boottime_ms(); phase("batch"); write_event("step_started");
    }
    void step_end(double loss) {
        if (!active_) return;
        write_event("step_completed", "\"loss\":" + number(loss) + ",\"step_duration_ms\":" +
                    std::to_string(boottime_ms() - step_start_));
        phase("between_steps");
    }
    void finish(int exit_code) {
        if (!active_) return;
        phase("finished"); write_event(exit_code == 0 ? "run_completed" : "run_failed",
                                      "\"exit_code\":" + std::to_string(exit_code));
        active_ = false; events_.close();
    }
};
} // namespace mft
