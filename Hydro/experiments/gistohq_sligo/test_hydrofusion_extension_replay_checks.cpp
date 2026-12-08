// Unit tests for hydrofusion_extension_replay_checks.h: every stop condition required for E1 step 1 (missing/duplicate identities, nonfinite values,
// prediction mismatch, any non-source_id input difference, unpermitted source_id, byte-prefix identity) plus positive controls.
#include "hydrofusion_extension_replay_checks.h"
#include <iostream>
#include <limits>
using namespace hydrofusion_ext;
static int failures = 0, checks = 0;
template <class F> static void mustThrow(const char* name, F f, const char* expectedFragment) {
    ++checks;
    try { f(); std::cerr << "FAIL (no throw): " << name << '\n'; ++failures; }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(expectedFragment) == std::string::npos) { std::cerr << "FAIL (wrong error): " << name << " -> " << e.what() << '\n'; ++failures; }
    }
}
static void mustPass(const char* name, bool ok) { ++checks; if (!ok) { std::cerr << "FAIL: " << name << '\n'; ++failures; } }
static ReplayArrays base() { ReplayArrays a; a.x = {10, 11, 12, 13}; a.observed = {1.0, 2.0, 3.0, 4.0}; a.predicted = {1.5, 2.5, 3.5, 4.5}; return a; }
int main() {
    // positive controls
    { auto a = base(), r = base(); r.predicted[2] += 2e-6; mustPass("replay within tolerance returns max diff", std::abs(checkReplay(a, r) - 2e-6) < 1e-12); }
    { auto a = base(); mustPass("identical replay has zero diff", checkReplay(a, base(), 0, 0) == 0.0); }
    // identity failures
    { auto a = base(), r = base(); r.x.push_back(13); r.observed.push_back(4.0); r.predicted.push_back(4.5); mustThrow("duplicate identity in replay", [&] { checkReplay(a, r); }, "Duplicate identities in replay"); }
    { auto a = base(), r = base(); a.x[3] = 12; mustThrow("duplicate identity in archived", [&] { checkReplay(a, r); }, "Duplicate identities in archived"); }
    { auto a = base(), r = base(); r.x.pop_back(); r.observed.pop_back(); r.predicted.pop_back(); mustThrow("missing identity", [&] { checkReplay(a, r); }, "Missing identity"); }
    { auto a = base(), r = base(); r.x.push_back(99); r.observed.push_back(9); r.predicted.push_back(9); mustThrow("unexpected identity", [&] { checkReplay(a, r); }, "Unexpected identity"); }
    { auto a = base(), r = base(); std::swap(r.x[0], r.x[1]); std::swap(r.observed[0], r.observed[1]); std::swap(r.predicted[0], r.predicted[1]); mustThrow("identity order mismatch", [&] { checkReplay(a, r); }, "order mismatch"); }
    { auto a = base(), r = base(); r.x.pop_back(); mustThrow("inconsistent sizes", [&] { checkReplay(a, r); }, "Inconsistent array sizes"); }
    // nonfinite
    { auto a = base(), r = base(); r.predicted[1] = std::numeric_limits<double>::quiet_NaN(); mustThrow("NaN prediction", [&] { checkReplay(a, r); }, "Nonfinite"); }
    { auto a = base(), r = base(); r.observed[1] = std::numeric_limits<double>::infinity(); mustThrow("inf observed", [&] { checkReplay(a, r); }, "Nonfinite"); }
    { auto a = base(), r = base(); a.predicted[0] = std::numeric_limits<double>::quiet_NaN(); mustThrow("NaN archived", [&] { checkReplay(a, r); }, "Nonfinite"); }
    // value mismatches
    { auto a = base(), r = base(); r.predicted[3] += 1e-3; mustThrow("prediction mismatch", [&] { checkReplay(a, r); }, "Prediction mismatch"); }
    { auto a = base(), r = base(); r.observed[2] += 1e-12; mustThrow("observed mismatch is exact", [&] { checkReplay(a, r); }, "Observed value mismatch"); }
    // interval CSV
    const std::string H = "epoch_seconds,q_m3_s,p_mm_h,source_id\n";
    const std::string oldCsv = H + "1,0.1,0.0,sha256:OLD\n2,0.2,1.5,sha256:OLD\n", newCsv = H + "1,0.1,0.0,sha256:NEW\n2,0.2,1.5,sha256:NEW\n";
    { auto c = compareIntervalCsv(oldCsv, newCsv, "sha256:OLD", "sha256:NEW"); mustPass("csv positive control", c.rows == 2 && c.sourceIdColumn == 3); }
    { std::string crlf = oldCsv; size_t p = 0; while ((p = crlf.find('\n', p)) != std::string::npos) { crlf.replace(p, 1, "\r\n"); p += 2; } auto c = compareIntervalCsv(crlf, newCsv, "sha256:OLD", "sha256:NEW"); mustPass("csv CRLF tolerated", c.rows == 2); }
    { std::string n = newCsv; n.replace(n.find("1.5"), 3, "1.6"); mustThrow("numeric field differs", [&] { compareIntervalCsv(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Interval field differs"); }
    { std::string n = newCsv; n.replace(n.find("0.2"), 3, "0.20"); mustThrow("formatting-only difference rejected (string identical required)", [&] { compareIntervalCsv(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Interval field differs"); }
    mustThrow("wrong permitted new id", [&] { compareIntervalCsv(oldCsv, newCsv, "sha256:OLD", "sha256:OTHER"); }, "Unpermitted new source_id");
    mustThrow("wrong permitted old id", [&] { compareIntervalCsv(oldCsv, newCsv, "sha256:WRONG", "sha256:NEW"); }, "Unpermitted old source_id");
    { std::string n = newCsv; n.replace(n.rfind("sha256:NEW"), 10, "sha256:ODD"); mustThrow("mixed new source_id", [&] { compareIntervalCsv(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Unpermitted new source_id"); }
    { std::string n = H + "1,0.1,0.0,sha256:NEW\n"; mustThrow("row count mismatch", [&] { compareIntervalCsv(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "row count mismatch"); }
    { std::string n = "epoch_seconds,q_m3_s,p_mm_h,source\n1,0.1,0.0,sha256:NEW\n2,0.2,1.5,sha256:NEW\n"; mustThrow("header mismatch", [&] { compareIntervalCsv(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "header mismatch"); }
    mustThrow("quoted field", [&] { compareIntervalCsv(oldCsv, "epoch_seconds,q_m3_s,p_mm_h,source_id\n\"1\",0.1,0.0,x\n", "a", "b"); }, "Quoted CSV");
    mustThrow("no source_id column", [&] { compareIntervalCsv("a,b\n1,2\n", "a,b\n1,2\n", "x", "y"); }, "source_id column");
    { std::string o = H + "1,0.1,0.0\n", n = H + "1,0.1,0.0,sha256:NEW\n"; mustThrow("field count mismatch", [&] { compareIntervalCsv(o, n, "x", "sha256:NEW"); }, "Field count mismatch"); }
    // extended (longer) interval CSV, step 2
    const std::string longNew = H + "1,0.1,0.0,sha256:NEW\n2,0.2,1.5,sha256:NEW\n3,0.3,2.5,sha256:NEW\n";
    { auto c = compareIntervalCsvPrefix(oldCsv, longNew, "sha256:OLD", "sha256:NEW"); mustPass("prefix csv positive control", c.oldRows == 2 && c.newRows == 3); }
    mustThrow("prefix csv: not longer", [&] { compareIntervalCsvPrefix(oldCsv, newCsv, "sha256:OLD", "sha256:NEW"); }, "strictly more data rows");
    { std::string n = longNew; n.replace(n.find("1.5"), 3, "1.6"); mustThrow("prefix csv: overlap field differs", [&] { compareIntervalCsvPrefix(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Interval field differs"); }
    { std::string n = longNew; n.replace(n.rfind("sha256:NEW"), 10, "sha256:ODD"); mustThrow("prefix csv: extra row wrong source_id", [&] { compareIntervalCsvPrefix(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Unpermitted new source_id"); }
    { std::string n = longNew + "4,0.4\n"; mustThrow("prefix csv: extra row wrong field count", [&] { compareIntervalCsvPrefix(oldCsv, n, "sha256:OLD", "sha256:NEW"); }, "Field count mismatch"); }
    mustThrow("prefix csv: wrong old id", [&] { compareIntervalCsvPrefix(oldCsv, longNew, "sha256:WRONG", "sha256:NEW"); }, "Unpermitted old source_id");
    // byte prefix
    mustPass("byte prefix positive", [] { try { requireBytePrefix("abcdef", "abc", "t"); return true; } catch (...) { return false; } }());
    mustThrow("byte prefix mismatch", [] { requireBytePrefix("abXdef", "abc", "t"); }, "Byte-prefix identity failed");
    mustThrow("byte prefix longer than file", [] { requireBytePrefix("ab", "abc", "t"); }, "Byte-prefix identity failed");
    mustThrow("byte prefix empty", [] { requireBytePrefix("abc", "", "t"); }, "Byte-prefix identity failed");
    mustPass("isHex64 positive", isHex64(std::string(64, 'a')));
    mustPass("isHex64 rejects uppercase/short", !isHex64(std::string(64, 'A')) && !isHex64("abc"));
    std::cout << (failures ? "FAILED " : "ALL TESTS PASSED ") << (checks - failures) << "/" << checks << " checks\n";
    return failures ? 1 : 0;
}
