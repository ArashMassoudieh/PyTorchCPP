#pragma once
// D2 (daily neural-physics hybrid, development stage ONLY): shared code for the trainer, the fresh-process reload verifier and the cross-check probe.
// One code path for physics, features, channel order, TRAIN-only scalers and sample building, so what is trained is exactly what is verified.
// Everything is bound into the exported artifacts: channel names/order/units, physics parameters (17 significant digits), physics initial state,
// TRAIN-only scalers, dates/epochs/recipe, and the SHA-256 of daily.csv and of the physics-parameter file.
#include <openssl/sha.h>
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace dailyhyb {

// ---------------- frozen constants (daily plan 2026-12-03; closed trainer recipe) ----------------
constexpr int kSpin = 128, kSeq = 90, kWidth = 32, kBatch = 128, kFfnEpochs = 600, kLstmEpochs = 150;
constexpr double kLr = 2e-3, kWeightDecay = 1e-4;
constexpr const char* kFitEnd = "2014-12-31", *kScoreStart = "2015-01-01", *kScoreEnd = "2018-12-31";   // development stage; confirmation is CLOSED
static const double kTaus[9] = {.5, 1, 2, 4, 8, 16, 32, 64, 128};
// Channel order is part of the artifact contract. FFN: 15 reference features then 4 physics channels. LSTM: per day 3 closed-trainer channels then the same 4 physics channels.
static const std::vector<std::string> kFfnChannels = {"kernel_tau0.5","kernel_tau1","kernel_tau2","kernel_tau4","kernel_tau8","kernel_tau16","kernel_tau32","kernel_tau64","kernel_tau128",
    "square_tau0.5","square_tau1","square_tau2","square_tau4","annual_sin","annual_cos","phys_q_mm_h","phys_saturation","phys_fast_mm_h","phys_slow_mm_h"};
static const std::vector<std::string> kLstmChannels = {"rain_mm","annual_sin","annual_cos","phys_q_mm_h","phys_saturation","phys_fast_mm_h","phys_slow_mm_h"};
static const std::vector<std::string> kChannelUnits = {"physics channels: q,fast,slow in mm/h (mm/day divided by 24); saturation dimensionless S/C; rain mm/day; annual_sin/cos dimensionless"};

// ---------------- sha256 / io helpers ----------------
inline std::string sha256Bytes(const std::string& s) {
    unsigned char d[SHA256_DIGEST_LENGTH]; SHA256(reinterpret_cast<const unsigned char*>(s.data()), s.size(), d);
    static const char* h = "0123456789abcdef"; std::string o; for (unsigned char b : d) { o += h[b >> 4]; o += h[b & 15]; } return o;
}
inline std::string readAll(const std::string& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("Cannot read " + p); return std::string((std::istreambuf_iterator<char>(f)), {}); }
inline std::string sha256File(const std::string& p) { return sha256Bytes(readAll(p)); }
inline std::string num(double v) { std::ostringstream o; o << std::setprecision(17) << v; return o.str(); }

// ---------------- daily data (same parsing as the closed trainer) ----------------
struct Day { std::string date; double rain = 0, q = 0; bool valid = false; int doy = 1; };
inline int doyOf(const std::string& s) {
    int y = std::stoi(s.substr(0, 4)), m = std::stoi(s.substr(5, 2)), d = std::stoi(s.substr(8, 2));
    static const int cum[] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    int n = cum[m - 1] + d; if (m > 2 && (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0))) ++n; return n;
}
// Strict daily reader (D2 correction round 1): exact header, exactly five fields, exact "YYYY-MM-DD 05:00:00+00:00" day stamps with a valid calendar date, the series must start on
// 2008-10-01 and advance by EXACTLY one calendar day per row (a duplicate, missing, unordered or repeated day stops the run), rain a strict non-negative finite decimal, discharge empty
// or a strict non-negative finite decimal. "Strict decimal" = only [0-9+-.eE], fully consumed by strtod (no trailing junk, no hex, no nan/inf, no surrounding whitespace).
inline double parseStrictDecimal(const std::string& t, const std::string& what) {
    if (t.empty() || t.find_first_not_of("0123456789+-.eE") != std::string::npos) throw std::runtime_error("Non-numeric " + what + ": '" + t + "'");
    char* end = nullptr; const double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0' || !std::isfinite(v)) throw std::runtime_error("Invalid numeric " + what + ": '" + t + "'");
    return v;
}
// Strict seed (D2 correction round 3): digits only, 1-9 digits, no sign, no whitespace, no leading zero, nothing after the number. The frozen dev-stage job table uses seeds 42, 43, 44 only.
inline int parseStrictSeed(const std::string& t, const std::string& what) {
    if (t.empty() || t.size() > 9 || t.find_first_not_of("0123456789") != std::string::npos || (t.size() > 1 && t[0] == '0')) throw std::runtime_error("Invalid " + what + ": '" + t + "'");
    return std::stoi(t);
}
inline void requireFrozenSeed(int seed) { if (seed != 42 && seed != 43 && seed != 44) throw std::runtime_error("Seed must be one of the frozen job-table seeds 42, 43, 44 (got " + std::to_string(seed) + ")"); }
inline long long daysFromCivil(int y, int m, int d) {   // days since 1970-01-01 (proleptic Gregorian)
    y -= m <= 2; const long long era = (y >= 0 ? y : y - 399) / 400; const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1; const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; return era * 146097 + static_cast<long long>(doe) - 719468;
}
inline bool validCivil(int y, int m, int d) {
    if (m < 1 || m > 12 || d < 1) return false;
    static const int dim[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0); return d <= dim[m - 1] + (m == 2 && leap ? 1 : 0);
}
inline std::vector<std::string> splitKeepEmpty(const std::string& line) {
    std::vector<std::string> out; size_t start = 0;
    for (size_t i = 0; i <= line.size(); ++i) if (i == line.size() || line[i] == ',') { out.push_back(line.substr(start, i - start)); start = i + 1; }
    return out;
}
inline std::vector<Day> loadDaily(const std::string& path) {
    std::ifstream f(path); if (!f) throw std::runtime_error("Cannot open daily csv");
    std::string line; std::getline(f, line); if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "day_start_utc,rain_mm,q_mm_h,q_source,q_flag") throw std::runtime_error("Unexpected daily csv header");
    std::vector<Day> out; long long previous = 0; size_t rowNo = 1;
    while (std::getline(f, line)) {
        ++rowNo; if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) { if (f.peek() == EOF) break; throw std::runtime_error("Blank line inside daily csv at row " + std::to_string(rowNo)); }
        const auto c = splitKeepEmpty(line); if (c.size() != 5) throw std::runtime_error("Daily row " + std::to_string(rowNo) + " must have exactly five fields");
        const std::string& stamp = c[0];
        auto digit = [&](size_t i) { return stamp.size() > i && stamp[i] >= '0' && stamp[i] <= '9'; };
        if (stamp.size() != 25 || stamp.substr(10) != " 05:00:00+00:00" || !digit(0) || !digit(1) || !digit(2) || !digit(3) || stamp[4] != '-' || !digit(5) || !digit(6) || stamp[7] != '-' || !digit(8) || !digit(9))
            throw std::runtime_error("Bad day stamp at row " + std::to_string(rowNo) + ": '" + stamp + "'");
        const int y = std::stoi(stamp.substr(0, 4)), m = std::stoi(stamp.substr(5, 2)), dd = std::stoi(stamp.substr(8, 2));
        if (!validCivil(y, m, dd)) throw std::runtime_error("Invalid calendar date at row " + std::to_string(rowNo) + ": " + stamp.substr(0, 10));
        const long long dn = daysFromCivil(y, m, dd);
        if (out.empty()) { if (stamp.substr(0, 10) != "2008-10-01") throw std::runtime_error("Daily series must start on 2008-10-01"); }
        else if (dn != previous + 1) throw std::runtime_error("Missing, duplicate or out-of-order day at row " + std::to_string(rowNo) + ": " + stamp.substr(0, 10));
        previous = dn;
        Day d; d.date = stamp.substr(0, 10); d.rain = parseStrictDecimal(c[1], "rain at " + d.date); if (d.rain < 0) throw std::runtime_error("Negative rain at " + d.date);
        if (!c[2].empty()) { d.q = parseStrictDecimal(c[2], "discharge at " + d.date); if (d.q < 0) throw std::runtime_error("Negative observed discharge at " + d.date); d.valid = true; }
        d.doy = doyOf(d.date); out.push_back(d);
    }
    if (out.empty()) throw std::runtime_error("Empty daily csv");
    return out;
}

// Finite-value gates (D2 correction round 1): std::max(0., NaN) returns 0, so a NaN model used to be silently turned into zero predictions. Parameters, buffers and RAW outputs are
// checked BEFORE any clipping, in the trainer and in the reload verifier.
inline void requireFiniteTensor(const torch::Tensor& t, const std::string& what) {
    if (!torch::isfinite(t).all().item<bool>()) throw std::runtime_error("Nonfinite values in " + what);
}
inline void requireFiniteModule(const torch::nn::Module& m, const std::string& what) {
    for (const auto& p : m.named_parameters()) requireFiniteTensor(p.value(), what + " parameter " + p.key());
    for (const auto& b : m.named_buffers()) requireFiniteTensor(b.value(), what + " buffer " + b.key());
}

// ---------------- physics: C++ port of analysis_20261206/daily_hybrid.py::sim (same order of operations; rain-only, no discharge input) ----------------
struct Physics { double imperv = 0, C = 0, g = 0, e0 = 0, e1 = 0, phi = 0, kf = 0, kp = 0, ks = 0; };
static const char* kPhysicsKeys[9] = {"imperv", "C", "g", "e0", "e1", "phi", "kf", "kp", "ks"};
struct PhysicsOut { std::vector<double> q, sat, qf, qg; };   // q, qf, qg in mm/day
inline PhysicsOut simulatePhysics(const Physics& p, const std::vector<Day>& days) {
    const size_t n = days.size(); PhysicsOut o; o.q.assign(n, 0); o.sat.assign(n, 0); o.qf.assign(n, 0); o.qg.assign(n, 0);
    double S = .5 * p.C, F = 0., G = 0.; const double cs = 2 * M_PI / 365.25;   // initial state: S = 0.5*C, F = G = 0 (bound into the artifacts)
    for (size_t t = 0; t < n; ++t) {
        const double P = days[t].rain, qi = p.imperv * P, Pp = P - qi; double R = Pp * std::pow(S / p.C, p.g); S += Pp - R;
        if (S > p.C) { R += S - p.C; S = p.C; }
        double et = p.e0 + p.e1 * std::cos(cs * (days[t].doy - p.phi)); if (et < 0) et = 0.;
        et = std::min(et * S / p.C, S); S -= et; const double L = p.kp * S; S -= L; F += R; const double fq = p.kf * F; F -= fq; G += L; const double gq = p.ks * G; G -= gq;
        o.q[t] = qi + fq + gq; o.sat[t] = S / p.C; o.qf[t] = fq; o.qg[t] = gq;
    }
    return o;
}
// Strict key=value parameter file: schema, source_sha256, fit_end, then exactly the nine parameters, each once, finite, within the frozen DE bounds.
struct PhysicsFile { Physics p; std::string schema, sourceSha, fitEnd, sha256; };
inline PhysicsFile readPhysicsFile(const std::string& path) {
    PhysicsFile out; out.sha256 = sha256File(path); std::istringstream in(readAll(path)); std::string line; std::map<std::string, std::string> kv;
    while (std::getline(in, line)) { if (line.empty()) continue; auto e = line.find('='); if (e == std::string::npos || e == 0) throw std::runtime_error("Malformed physics file line"); auto k = line.substr(0, e); if (kv.count(k)) throw std::runtime_error("Duplicate physics key " + k); kv[k] = line.substr(e + 1); }
    for (const char* k : {"schema", "source_sha256", "fit_end"}) if (!kv.count(k)) throw std::runtime_error(std::string("Missing physics key ") + k);
    out.schema = kv["schema"]; out.sourceSha = kv["source_sha256"]; out.fitEnd = kv["fit_end"];
    if (out.schema != "DailyHybridPhysicsParams-v1") throw std::runtime_error("Unsupported physics file schema");
    if (out.sourceSha.size() != 64 || out.sourceSha.find_first_not_of("0123456789abcdef") != std::string::npos) throw std::runtime_error("source_sha256 must be a full 64-hex SHA-256");
    if (out.fitEnd != kFitEnd) throw std::runtime_error("Physics parameters must be calibrated on the development fit window (<=2014-12-31)");
    if (kv.size() != 12) throw std::runtime_error("Physics file must contain exactly schema, source_sha256, fit_end and nine parameters");
    static const double lo[9] = {0, 30, .3, 0, 0, 150, .05, .002, .002}, hi[9] = {.35, 600, 4, 2.5, 2.5, 230, .95, .15, .15};   // frozen DE bounds
    double v[9];
    for (int i = 0; i < 9; ++i) { if (!kv.count(kPhysicsKeys[i])) throw std::runtime_error(std::string("Missing parameter ") + kPhysicsKeys[i]); char* end = nullptr; v[i] = std::strtod(kv[kPhysicsKeys[i]].c_str(), &end);
        if (end == kv[kPhysicsKeys[i]].c_str() || *end != '\0' || !std::isfinite(v[i]) || v[i] < lo[i] || v[i] > hi[i]) throw std::runtime_error(std::string("Parameter invalid/out of frozen bounds: ") + kPhysicsKeys[i]); }
    out.p = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]}; return out;
}

// ---------------- features, masks, TRAIN-only scalers ----------------
struct Prepared {
    std::vector<int> fit, score; std::vector<std::vector<double>> feat;   // 15 reference features per day
    PhysicsOut phys; std::vector<std::string> channels; std::vector<double> mean, sd; double qm = 0, qs = 0; torch::Tensor xf, xs, yf; int channelsPerStep = 0;
};
inline Prepared prepare(const std::vector<Day>& days, const Physics& phys, bool lstm) {
    Prepared P; const int n = static_cast<int>(days.size());
    P.feat.assign(n, std::vector<double>(15, 0.));
    for (size_t k = 0; k < 9; ++k) { const double a = std::exp(-1. / kTaus[k]); double acc = 0; for (int i = 0; i < n; ++i) { acc = a * acc + (1 - a) * days[i].rain; P.feat[i][k] = acc; } }
    for (int i = 0; i < n; ++i) { for (int k = 0; k < 4; ++k) P.feat[i][9 + k] = P.feat[i][k] * P.feat[i][k]; const double w = 2 * M_PI * days[i].doy / 365.25; P.feat[i][13] = std::sin(w); P.feat[i][14] = std::cos(w); }
    P.phys = simulatePhysics(phys, days);
    for (int i = kSpin; i < n; ++i) { if (!days[i].valid) continue; if (days[i].date <= kFitEnd) P.fit.push_back(i); else if (days[i].date >= kScoreStart && days[i].date <= kScoreEnd) P.score.push_back(i); }
    if (days.back().date < kScoreEnd) throw std::runtime_error("Daily data does not cover the full development score window (through " + std::string(kScoreEnd) + ")");
    if (P.fit.empty() || P.score.empty()) throw std::runtime_error("Empty fit or score set");
    if (days[P.score.back()].date >= "2019-01-01") throw std::runtime_error("Development stage may not score 2019+");
    // per-day channel value accessors in the bound order
    auto physChannel = [&](int i, int j) { switch (j) { case 0: return P.phys.q[i] / 24.; case 1: return P.phys.sat[i]; case 2: return P.phys.qf[i] / 24.; default: return P.phys.qg[i] / 24.; } };
    P.channels = lstm ? kLstmChannels : kFfnChannels; const int C = static_cast<int>(P.channels.size()); P.channelsPerStep = C;
    auto raw = [&](int i, int c) -> double {   // un-normalised channel value at day i
        if (!lstm) return c < 15 ? P.feat[i][c] : physChannel(i, c - 15);
        if (c == 0) return days[i].rain;
        if (c == 1) return P.feat[i][13];
        if (c == 2) return P.feat[i][14];
        return physChannel(i, c - 3); };
    P.mean.assign(C, 0.); P.sd.assign(C, 1.);
    for (int c = 0; c < C; ++c) {
        if (lstm && (c == 1 || c == 2)) continue;   // sin/cos stay raw in the LSTM exactly as in the closed trainer (mean 0, sd 1)
        double m = 0; for (int i : P.fit) m += raw(i, c); m /= P.fit.size(); double v = 0; for (int i : P.fit) v += std::pow(raw(i, c) - m, 2);
        P.mean[c] = m; P.sd[c] = std::max(std::sqrt(v / P.fit.size()), 1e-9);
    }
    double qm = 0, qv = 0; for (int i : P.fit) qm += days[i].q; qm /= P.fit.size(); for (int i : P.fit) qv += std::pow(days[i].q - qm, 2); P.qm = qm; P.qs = std::sqrt(qv / P.fit.size());
    if (!(P.qs > 0)) throw std::runtime_error("Degenerate target scale");
    const int per = lstm ? kSeq * C : C;
    auto build = [&](const std::vector<int>& idx) {
        torch::Tensor x = lstm ? torch::zeros({(int64_t)idx.size(), kSeq, C}) : torch::zeros({(int64_t)idx.size(), C}); float* p = x.data_ptr<float>();
        for (size_t r = 0; r < idx.size(); ++r) { float* dst = p + r * per;
            if (!lstm) { for (int c = 0; c < C; ++c) dst[c] = static_cast<float>((raw(idx[r], c) - P.mean[c]) / P.sd[c]); }
            else for (int t = 0; t < kSeq; ++t) { const int k = idx[r] - kSeq + 1 + t; for (int c = 0; c < C; ++c) dst[t * C + c] = static_cast<float>((raw(k, c) - P.mean[c]) / P.sd[c]); } }
        return x; };
    P.xf = build(P.fit); P.xs = build(P.score); P.yf = torch::zeros({(int64_t)P.fit.size()}); for (size_t r = 0; r < P.fit.size(); ++r) P.yf[r] = static_cast<float>((days[P.fit[r]].q - P.qm) / P.qs);
    return P;
}

// ---------------- network (identical to the closed trainer; only the input width differs) ----------------
struct Net : torch::nn::Module {
    bool lstm; torch::nn::Sequential ffn{nullptr}; torch::nn::LSTM rnn{nullptr}; torch::nn::Linear head{nullptr};
    Net(bool l, int in) : lstm(l) {
        if (!l) ffn = register_module("ffn", torch::nn::Sequential(torch::nn::Linear(in, kWidth), torch::nn::SiLU(), torch::nn::Linear(kWidth, kWidth), torch::nn::SiLU(), torch::nn::Linear(kWidth, 1)));
        else { rnn = register_module("rnn", torch::nn::LSTM(torch::nn::LSTMOptions(in, kWidth).batch_first(true))); head = register_module("head", torch::nn::Linear(kWidth, 1)); }
    }
    torch::Tensor forward(const torch::Tensor& x) { if (!lstm) return ffn->forward(x).squeeze(-1); auto o = std::get<0>(rnn->forward(x)); return head->forward(o.select(1, o.size(1) - 1)).squeeze(-1); }
};

// ---------------- artifact (bundle) text formats ----------------
// config.txt: key=value lines; scalers.csv: channel,mean,sd (17 digits, last rows target_mean/target_sd); manifest.csv: file,size_bytes,sha256.
inline std::map<std::string, std::string> readKv(const std::string& path) {
    std::map<std::string, std::string> kv; std::istringstream in(readAll(path)); std::string line;
    while (std::getline(in, line)) { if (line.empty()) continue; auto e = line.find('='); if (e == std::string::npos) throw std::runtime_error("Malformed config line"); if (kv.count(line.substr(0, e))) throw std::runtime_error("Duplicate config key"); kv[line.substr(0, e)] = line.substr(e + 1); }
    return kv;
}
inline std::string join(const std::vector<std::string>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + v[i]; return s; }
inline std::string expectedConfig(const std::string& family, int seed, const std::string& dailySha, const PhysicsFile& pf, const Prepared& P, bool lstm, size_t nFit, size_t nScore) {
    std::ostringstream o; o << "schema=DailyHybridBundle-v1\nfamily=" << family << "\nseed=" << seed << "\nstage=dev\nconfirmation=closed\nfit_end=" << kFitEnd << "\nscore_start=" << kScoreStart << "\nscore_end=" << kScoreEnd
      << "\nspin_days=" << kSpin << "\nepochs=" << (lstm ? kLstmEpochs : kFfnEpochs) << "\nlearning_rate=" << num(kLr) << "\nweight_decay=" << num(kWeightDecay) << "\nbatch=" << kBatch << "\nwidth=" << kWidth
      << "\nlstm_sequence_days=" << (lstm ? kSeq : 0) << "\nthreads=1\ndaily_csv_sha256=" << dailySha << "\nphysics_file_sha256=" << pf.sha256 << "\nphysics_source_sha256=" << pf.sourceSha
      << "\nphysics_initial_state=S=0.5*C;F=0;G=0\nphysics_units=" << kChannelUnits[0] << "\nchannels=" << join(P.channels) << "\nn_fit=" << nFit << "\nn_score=" << nScore;
    const double pv[9] = {pf.p.imperv, pf.p.C, pf.p.g, pf.p.e0, pf.p.e1, pf.p.phi, pf.p.kf, pf.p.kp, pf.p.ks};
    for (int i = 0; i < 9; ++i) o << "\nphysics_" << kPhysicsKeys[i] << "=" << num(pv[i]);
    o << "\n"; return o.str();
}
inline std::string scalersCsv(const Prepared& P) {
    std::ostringstream o; o << "channel,mean,sd\n"; for (size_t c = 0; c < P.channels.size(); ++c) o << P.channels[c] << "," << num(P.mean[c]) << "," << num(P.sd[c]) << "\n";
    o << "target_mean," << num(P.qm) << ",0\ntarget_sd," << num(P.qs) << ",0\n"; return o.str();
}
inline std::string manifestCsv(const std::string& dir, const std::vector<std::string>& files) {
    std::ostringstream o; o << "file,size_bytes,sha256\n"; for (const auto& f : files) { const auto b = readAll(dir + "/" + f); o << f << "," << b.size() << "," << sha256Bytes(b) << "\n"; } return o.str();
}
} // namespace dailyhyb
