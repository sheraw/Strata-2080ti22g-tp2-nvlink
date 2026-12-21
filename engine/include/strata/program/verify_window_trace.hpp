// Offline CLI diagnostics only. No session snapshot or state-equivalence claim.
#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <limits>
#include <utility>
#include <filesystem>

namespace strata::program {
struct VerifyWindowRecord {
    int64_t pos = 0;
    int T = 0, keep = 0;
    uint64_t hash = 0;
    std::vector<int32_t> input, output;
};
class VerifyWindowTrace {
    std::ofstream out_;
public:
    std::vector<VerifyWindowRecord> windows;
    static uint64_t hash_bytes(const void* data, size_t size) {
        uint64_t h = 1469598103934665603ull; // same seed as --window-hashes
        const auto* b = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    }
    bool begin(const std::string& path, const std::vector<int64_t>& prompt, int64_t max_new,
               int64_t context, int spec, std::string& err) {
        // Never silently truncate a previous capture.
        std::error_code ec;
        if (std::filesystem::exists(path, ec) || ec) { err = "window record path exists or cannot be checked"; return false; }
        out_.open(path);
        out_ << "STRATA_VERIFY_WINDOWS 1 " << prompt.size() << ' ' << max_new << ' ' << context << ' ' << spec << '\n';
        for (int64_t t : prompt) out_ << t << ' ';
        out_ << '\n';
        if (!out_) { err = "cannot open window record"; return false; }
        return true;
    }
    bool append(const VerifyWindowRecord& w, std::string& err) {
        out_ << "W " << w.pos << ' ' << w.T << ' ' << w.keep << ' ' << w.hash;
        for (int32_t t : w.input) out_ << ' ' << t;
        for (int32_t t : w.output) out_ << ' ' << t;
        out_ << '\n';
        out_.flush();
        if (!out_) { err = "cannot write committed window record"; return false; }
        return true;
    }
    bool finish(int64_t count, std::string& err) {
        out_ << "END " << count << '\n';
        out_.close();
        if (!out_) { err = "cannot finish window record"; return false; }
        return true;
    }
    bool load(const std::string& path, const std::vector<int64_t>& prompt, int64_t max_new,
              int64_t context, int spec, std::string& err) {
        std::ifstream in(path);
        auto bad = [&] { err = "invalid/incomplete window trace or prompt/settings/trajectory mismatch"; return false; };
        std::string tag; int version = 0, recorded_spec = 0;
        int64_t n = 0, m = 0, c = 0;
        if (!(in >> tag >> version >> n >> m >> c >> recorded_spec) || tag != "STRATA_VERIFY_WINDOWS" ||
            version != 1 || n != (int64_t) prompt.size() || m != max_new || c != context || recorded_spec != spec) return bad();
        for (int64_t want : prompt) { int64_t t; if (!(in >> t) || t != want) return bad(); }
        int64_t next_pos = n - 1, emitted = 0;
        int32_t anchor = (int32_t) prompt.back();
        while (in >> tag) {
            if (tag == "END") {
                int64_t count;
                if (!(in >> count) || count != (int64_t) windows.size() || count == 0) return bad();
                if (in >> tag) return bad();
                return in.eof() ? true : bad();
            }
            VerifyWindowRecord w;
            if (tag != "W" || !(in >> w.pos >> w.T >> w.keep >> w.hash) || w.T < 1 || w.T > spec ||
                w.keep < 1 || w.keep > w.T || w.pos != next_pos || w.pos > context - w.T || emitted >= max_new) return bad();
            w.input.resize((size_t) w.T); w.output.resize((size_t) w.T);
            auto token = [&](int32_t& t) { int64_t v; if (!(in >> v) || v < 0 || v > std::numeric_limits<int32_t>::max()) return false; t = (int32_t) v; return true; };
            for (auto& t : w.input) if (!token(t)) return bad();
            for (auto& t : w.output) if (!token(t)) return bad();
            if (w.input[0] != anchor || (windows.empty() && w.T != 1)) return bad();
            // Validate the recorded trajectory once; replay never recomputes acceptance.
            for (int i = 1; i < w.keep; ++i) if (w.input[(size_t) i] != w.output[(size_t) i - 1]) return bad();
            // A prefix may be shortened by the request's cap or EOS bound.
            next_pos += w.keep; emitted += w.keep; anchor = w.output[(size_t) w.keep - 1];
            windows.push_back(std::move(w));
        }
        return bad();
    }
};
} // namespace strata::program
