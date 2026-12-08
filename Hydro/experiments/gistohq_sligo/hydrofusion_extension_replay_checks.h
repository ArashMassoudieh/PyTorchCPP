#pragma once
// Pure (std-only) checks used by the evaluation-extension replay tool (E1, step 1). No torch/Qt, so each failure mode can be unit-tested directly.
// Every check throws std::runtime_error on the first violation; nothing is repaired, skipped or averaged.
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hydrofusion_ext {

struct ReplayArrays { std::vector<int64_t> x; std::vector<double> observed, predicted; };

inline void requireUnique(const std::vector<int64_t>& x, const char* what) {
    std::set<int64_t> s(x.begin(), x.end());
    if (s.size() != x.size()) throw std::runtime_error(std::string("Duplicate identities in ") + what);
}
inline void requireFinite(const std::vector<double>& v, const char* what) {
    for (double d : v) if (!std::isfinite(d)) throw std::runtime_error(std::string("Nonfinite value in ") + what);
}
inline void requireConsistentSizes(const ReplayArrays& a, const char* what) {
    if (a.x.size() != a.observed.size() || a.x.size() != a.predicted.size())
        throw std::runtime_error(std::string("Inconsistent array sizes in ") + what);
}

// Compares a replay against archived evaluation rows. Identity (target x) must match 1:1 and in the same order; observed values must be exactly
// equal; predictions must agree within absTol + relTol*|archived|. Returns the maximum absolute prediction difference.
inline double checkReplay(const ReplayArrays& archived, const ReplayArrays& replay, double absTol = 1e-5, double relTol = 1e-5) {
    requireConsistentSizes(archived, "archived rows"); requireConsistentSizes(replay, "replay rows");
    requireUnique(archived.x, "archived rows"); requireUnique(replay.x, "replay rows");
    requireFinite(archived.observed, "archived observed"); requireFinite(archived.predicted, "archived predicted");
    requireFinite(replay.observed, "replay observed"); requireFinite(replay.predicted, "replay predicted");
    const std::set<int64_t> a(archived.x.begin(), archived.x.end()), r(replay.x.begin(), replay.x.end());
    for (auto x : a) if (!r.count(x)) throw std::runtime_error("Missing identity in replay: target x=" + std::to_string(x));
    for (auto x : r) if (!a.count(x)) throw std::runtime_error("Unexpected identity in replay: target x=" + std::to_string(x));
    if (archived.x != replay.x) throw std::runtime_error("Identity order mismatch between archived rows and replay");
    double maxAbs = 0;
    for (size_t i = 0; i < archived.x.size(); ++i) {
        if (archived.observed[i] != replay.observed[i]) throw std::runtime_error("Observed value mismatch at target x=" + std::to_string(archived.x[i]));
        const double diff = std::abs(archived.predicted[i] - replay.predicted[i]);
        if (diff > absTol + relTol * std::abs(archived.predicted[i])) throw std::runtime_error("Prediction mismatch at target x=" + std::to_string(archived.x[i]));
        if (diff > maxAbs) maxAbs = diff;
    }
    return maxAbs;
}

inline std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> out; std::string field; std::istringstream in(line);
    while (std::getline(in, field, ',')) out.push_back(field);
    if (!line.empty() && line.back() == ',') out.push_back("");
    return out;
}
inline std::vector<std::string> csvLines(const std::string& text) {
    std::vector<std::string> out; std::string line; std::istringstream in(text);
    while (std::getline(in, line)) { if (!line.empty() && line.back() == '\r') line.pop_back(); out.push_back(line); }
    while (!out.empty() && out.back().empty()) out.pop_back();
    return out;
}

struct CsvComparison { size_t rows = 0; size_t sourceIdColumn = 0; };
// Native interval CSVs must be identical field-for-field EXCEPT the source_id column, which must be the single declared old value on every row of
// the old file and the single declared new value on every row of the new file. Quoted fields are rejected (the format has none).
inline CsvComparison compareIntervalCsv(const std::string& oldText, const std::string& newText, const std::string& permittedOld, const std::string& permittedNew) {
    if (oldText.find('"') != std::string::npos || newText.find('"') != std::string::npos) throw std::runtime_error("Quoted CSV field not supported");
    const auto o = csvLines(oldText), n = csvLines(newText);
    if (o.size() < 2 || n.size() < 2) throw std::runtime_error("Interval CSV has no data rows");
    if (o[0] != n[0]) throw std::runtime_error("Interval CSV header mismatch");
    const auto header = splitCsvLine(o[0]); size_t sid = header.size(); int count = 0;
    for (size_t j = 0; j < header.size(); ++j) if (header[j] == "source_id") { sid = j; ++count; }
    if (count != 1) throw std::runtime_error("source_id column must appear exactly once");
    if (o.size() != n.size()) throw std::runtime_error("Interval CSV row count mismatch");
    for (size_t i = 1; i < o.size(); ++i) {
        const auto a = splitCsvLine(o[i]), b = splitCsvLine(n[i]);
        if (a.size() != header.size() || b.size() != header.size()) throw std::runtime_error("Field count mismatch at data row " + std::to_string(i));
        for (size_t j = 0; j < header.size(); ++j) {
            if (j == sid) {
                if (a[j] != permittedOld) throw std::runtime_error("Unpermitted old source_id at data row " + std::to_string(i));
                if (b[j] != permittedNew) throw std::runtime_error("Unpermitted new source_id at data row " + std::to_string(i));
            } else if (a[j] != b[j]) {
                throw std::runtime_error("Interval field differs at data row " + std::to_string(i) + ", column " + header[j]);
            }
        }
    }
    return {o.size() - 1, sid};
}

// Step 2: the NEW interval CSV is longer than the old one. Its first old-rows data rows must match the old file exactly (except the declared source_id mapping, as in compareIntervalCsv) and every
// additional row must have the same field count and the declared NEW source_id. Returns the old and new data-row counts.
struct CsvPrefixComparison { size_t oldRows = 0, newRows = 0; };
inline CsvPrefixComparison compareIntervalCsvPrefix(const std::string& oldText, const std::string& newText, const std::string& permittedOld, const std::string& permittedNew) {
    if (oldText.find('"') != std::string::npos || newText.find('"') != std::string::npos) throw std::runtime_error("Quoted CSV field not supported");
    const auto o = csvLines(oldText), n = csvLines(newText);
    if (o.size() < 2 || n.size() <= o.size()) throw std::runtime_error("Extended interval CSV must have strictly more data rows than the original");
    if (o[0] != n[0]) throw std::runtime_error("Interval CSV header mismatch");
    const auto header = splitCsvLine(o[0]); size_t sid = header.size(); int count = 0;
    for (size_t j = 0; j < header.size(); ++j) if (header[j] == "source_id") { sid = j; ++count; }
    if (count != 1) throw std::runtime_error("source_id column must appear exactly once");
    for (size_t i = 1; i < n.size(); ++i) {
        const auto b = splitCsvLine(n[i]); if (b.size() != header.size()) throw std::runtime_error("Field count mismatch at data row " + std::to_string(i));
        if (b[sid] != permittedNew) throw std::runtime_error("Unpermitted new source_id at data row " + std::to_string(i));
        if (i < o.size()) {
            const auto a = splitCsvLine(o[i]); if (a.size() != header.size()) throw std::runtime_error("Field count mismatch at data row " + std::to_string(i));
            if (a[sid] != permittedOld) throw std::runtime_error("Unpermitted old source_id at data row " + std::to_string(i));
            for (size_t j = 0; j < header.size(); ++j) if (j != sid && a[j] != b[j]) throw std::runtime_error("Interval field differs at data row " + std::to_string(i) + ", column " + header[j]);
        }
    }
    return {o.size() - 1, n.size() - 1};
}

inline void requireBytePrefix(const std::string& full, const std::string& prefix, const char* what) {
    if (prefix.empty() || full.size() < prefix.size() || full.compare(0, prefix.size(), prefix) != 0)
        throw std::runtime_error(std::string("Byte-prefix identity failed for ") + what);
}
inline bool isHex64(const std::string& s) { return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos; }

} // namespace hydrofusion_ext
