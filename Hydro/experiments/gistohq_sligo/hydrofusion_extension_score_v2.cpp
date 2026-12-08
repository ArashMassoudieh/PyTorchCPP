// E1 step 2: evaluation-extension SCORING beyond the original boundary (user-authorized 2026-12-07, Checkpoint 182). Builds on the accepted step-1 tool.
// (Step-1 description follows.) E1 step 1: evaluation-extension REPLAY (dry test). Opens an existing forecast bundle READ-ONLY through the unchanged loader and guards, binds an
// extended input package through an explicit hash-bound declaration, verifies that every input the original evaluation used is unchanged, and replays
// ALL original evaluation rows with the frozen weights. The ORIGINAL evaluation boundary (validation_end_x) is enforced: no row beyond it is loaded,
// parsed or scored. Beyond-boundary scoring is a separate, not-yet-approved step and does not exist in this tool.
//   hydrofusion_extension_replay_v1 BUNDLE_DIR DECLARATION.json NEW_REPORT.json
// Nothing in the bundle is written; every bundle file is hashed (full SHA-256) before and after and must be unchanged. No gradient step is taken.
#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_prepared_native_package_v4.h"
#include "hydrofusion_extension_replay_checks.h"
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSet>
#include <QStringList>
#include <openssl/sha.h>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
namespace fs = std::filesystem;
using namespace hydrofusion;
using hydrofusion_ext::isHex64;

static std::string readAll(const fs::path& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("Cannot read " + p.string()); return std::string((std::istreambuf_iterator<char>(f)), {}); }
static QJsonObject readJson(const fs::path& p) {
    QJsonParseError e; const auto d = QJsonDocument::fromJson(QByteArray::fromStdString(readAll(p)), &e);
    if (e.error != QJsonParseError::NoError || !d.isObject()) throw std::runtime_error("Malformed JSON " + p.string());
    return d.object();
}
static std::string str(const QJsonObject& o, const char* k) { if (!o[k].isString() || o[k].toString().isEmpty()) throw std::runtime_error(std::string("Declaration/manifest string missing: ") + k); return o[k].toString().toStdString(); }
static int64_t integer(const QJsonObject& o, const char* k) { if (!o[k].isDouble()) throw std::runtime_error(std::string("Integer missing: ") + k); const double v = o[k].toDouble(); if (v != std::floor(v)) throw std::runtime_error("Non-integer"); return static_cast<int64_t>(v); }
static std::string hex64(const QJsonObject& o, const char* k) { const auto s = str(o, k); if (!isHex64(s)) throw std::runtime_error(std::string("Full 64-hex SHA-256 required for ") + k); return s; }
static std::map<std::string, std::string> hashTree(const fs::path& dir) {
    std::map<std::string, std::string> out;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        if (e.is_symlink()) throw std::runtime_error("Symlink in bundle: " + e.path().string());
        if (e.is_regular_file()) out[fs::relative(e.path(), dir).generic_string()] = sha256File(e.path().string());
    }
    return out;
}
static std::string sha256String(const std::string& s) {
    unsigned char d[SHA256_DIGEST_LENGTH]; SHA256(reinterpret_cast<const unsigned char*>(s.data()), s.size(), d);
    static const char* h = "0123456789abcdef"; std::string out; for (unsigned char b : d) { out += h[b >> 4]; out += h[b & 15]; } return out;
}
// Canonical bundle-tree digest: sha256 over "relative/path:sha256\n" lines in bytewise path order.
static std::string treeDigest(const std::map<std::string, std::string>& t) { std::string s; for (const auto& kv : t) s += kv.first + ":" + kv.second + "\n"; return sha256String(s); }
// Provenance blocks may differ only in 64-hex hash leaves (or a hash present on one side only); anything else is a real input change.
static void checkProvenanceLeaves(const QJsonValue& a, const QJsonValue& b, const std::string& path, std::vector<std::string>& differing) {
    if (a.isObject() && b.isObject()) {
        QSet<QString> keys; for (const auto& k : a.toObject().keys()) keys.insert(k); for (const auto& k : b.toObject().keys()) keys.insert(k);
        QStringList sorted = keys.values(); sorted.sort();
        for (const auto& k : sorted) checkProvenanceLeaves(a.toObject()[k], b.toObject()[k], path + "." + k.toStdString(), differing);
        return;
    }
    if (a == b) return;
    auto hashLike = [](const QJsonValue& v) { return v.isUndefined() || v.isNull() || (v.isString() && isHex64(v.toString().toStdString())); };
    if (!hashLike(a) || !hashLike(b)) throw std::runtime_error("Non-hash provenance difference at " + path);
    differing.push_back(path);
}
static bool sameRow(const HourlyRow& a, const HourlyRow& b) {
    return a.x == b.x && a.precipitation_mm_per_hour == b.precipitation_mm_per_hour && a.temperature_c == b.temperature_c && a.relative_humidity_percent == b.relative_humidity_percent &&
           a.wind_speed_m_per_second == b.wind_speed_m_per_second && a.solar_energy_mj_per_m2_per_hour == b.solar_energy_mj_per_m2_per_hour && a.pet_mm_per_hour == b.pet_mm_per_hour &&
           a.observed_runoff_mm_per_hour == b.observed_runoff_mm_per_hour && a.all_forcings_valid == b.all_forcings_valid && a.discharge_valid == b.discharge_valid &&
           a.rainfall_valid_end_x == b.rainfall_valid_end_x && a.rainfall_release_x == b.rainfall_release_x && a.study_predictor_available == b.study_predictor_available &&
           a.background_precipitation_mm_per_hour == b.background_precipitation_mm_per_hour && a.background_forcings_valid == b.background_forcings_valid && a.background_rainfall_valid_end_x == b.background_rainfall_valid_end_x;
}
static const std::set<std::string> kMayDiffer = {"interval_csv_sha256", "parent_manifest_sha256", "parent_csv_sha256", "policy_sha256", "radar_receipt_sha256", "source_id", "derivation", "historical_producer_fields", "daily_pet", "row_count", "end_interval_x_exclusive", "target_cutoff_x"};


int main(int argc, char** argv) { try {
    if (argc != 5) throw std::invalid_argument("Pass BUNDLE_DIR DECLARATION.json NEW_REPORT.json NEW_PREDICTIONS.csv");
    const fs::path bundle = fs::canonical(argv[1]), declPath = fs::canonical(argv[2]), reportPath = argv[3], predPath = argv[4];
    if (fs::exists(reportPath) || fs::exists(predPath)) throw std::invalid_argument("Refusing existing report/predictions");
    torch::set_num_threads(1);
    const auto before = hashTree(bundle);
    const auto decl = readJson(declPath);
    if (str(decl, "schema") != "HydroFusionEvalExtensionDeclaration-v2") throw std::runtime_error("Unsupported declaration schema");
    auto artifacts = HydroArtifactLoader().loadForInference(bundle.string());   // unchanged loader
    if (artifacts.models.size() != 1) throw std::runtime_error("One forecast model required.");
    const auto approach = artifacts.models.begin()->first;
    if (!isExtendedForecast(approach)) throw std::runtime_error("Unsupported forecast family.");
    const auto& c = artifacts.experiment.config;
    if (!c.hydrofusion_development_only) throw std::runtime_error("Development-only bundles only.");
    const auto db = decl["bundle"].toObject(), dx = decl["extension"].toObject(), dm = decl["permitted_source_id_mapping"].toObject(), dbd = decl["boundary"].toObject();
    if (str(decl, "approach") != approach) throw std::runtime_error("Declaration approach mismatch");
    if (integer(db, "train_end_x") != c.train_end_x || integer(db, "validation_end_x") != c.validation_end_x || integer(db, "test_end_x") != c.test_end_x) throw std::runtime_error("Declaration cutoffs differ from bundle config");
    // ---- the boundary: scoring is allowed ONLY because the declaration states it explicitly; it can never reach the reserved period
    const int64_t extEnd = integer(dbd, "extended_end_x");
    if (integer(dbd, "original_validation_end_x") != c.validation_end_x || dbd["beyond_boundary_evaluation"].toBool(false) != true || str(dbd, "authorization_reference").empty()) throw std::runtime_error("Declaration must state the original boundary, explicit beyond-boundary scoring and its authorization reference");
    if (extEnd <= c.validation_end_x || extEnd > 77014 || extEnd >= kSealStartX - 1) throw std::runtime_error("Extended end must be above the original boundary and at most 77014 (the reserved period x>=77016 is never read)");
    if (integer(dbd, "seal_start_x") != kSealStartX) throw std::runtime_error("Declared seal start differs from the code's seal");
    if (hex64(db, "checkpoint_sha256") != artifacts.models.at(approach).sha256) throw std::runtime_error("Checkpoint hash differs from declaration");
    if (hex64(db, "config_sha256") != sha256File((bundle / "experiment_config.json").string())) throw std::runtime_error("Config hash differs from declaration");
    if (hex64(db, "native_manifest_sha256") != sha256File((bundle / "native_input_manifest.json").string()) || db["native_manifest_sha256"].toString().toStdString() != c.hydrofusion_native_manifest_sha256) throw std::runtime_error("Bundle native manifest hash differs from declaration/config");
    if (hex64(db, "bundle_tree_digest") != treeDigest(before)) throw std::runtime_error("Bundle tree digest differs from declaration");
    const fs::path extManifest = str(dx, "native_manifest_path"), extDir = extManifest.parent_path(), extRain = str(dx, "rain_csv_path"), extProv = extRain.parent_path() / "preissue_rain_provenance.json";
    if (hex64(dx, "native_manifest_sha256") != sha256File(extManifest.string()) || hex64(dx, "interval_csv_sha256") != sha256File((extDir / "intervals.csv").string()) ||
        hex64(dx, "rain_csv_sha256") != sha256File(extRain.string()) || hex64(dx, "rain_provenance_sha256") != sha256File(extProv.string())) throw std::runtime_error("Extension input hash differs from declaration");
    const auto oldSource = str(dm, "old"), newSource = str(dm, "new");
    // ---- intervals: first original rows identical except the declared source_id mapping; extra rows carry the new source_id
    const auto csv = hydrofusion_ext::compareIntervalCsvPrefix(readAll(bundle / "intervals.csv"), readAll(extDir / "intervals.csv"), oldSource, newSource);
    if (static_cast<int64_t>(csv.newRows) != extEnd) throw std::runtime_error("Extended interval row count differs from the declared extended end");
    // ---- manifests: allow-listed keys only
    const auto bm = readJson(bundle / "native_input_manifest.json"), em = readJson(extManifest);
    std::set<std::string> permitted; for (const auto& v : decl["permitted_manifest_differences"].toArray()) permitted.insert(v.toString().toStdString());
    for (const auto& k : permitted) if (!kMayDiffer.count(k)) throw std::runtime_error("Declaration permits a key outside the tool's allow-list: " + k);
    if (bm["source_id"].toString().toStdString() != oldSource || em["source_id"].toString().toStdString() != newSource) throw std::runtime_error("Manifest source_id differs from declared mapping");
    if (integer(em.toVariantMap().isEmpty() ? QJsonObject() : em, "row_count") != extEnd || integer(em, "end_interval_x_exclusive") != extEnd || integer(em, "target_cutoff_x") != extEnd) throw std::runtime_error("Extension manifest row count/end/cutoff differ from the declared extended end");
    QSet<QString> keys; for (const auto& k : bm.keys()) keys.insert(k); for (const auto& k : em.keys()) keys.insert(k);
    std::vector<std::string> differingKeys, differingLeaves;
    for (const auto& qk : keys) {
        const auto k = qk.toStdString(); if (bm[qk] == em[qk]) continue;
        if (!permitted.count(k)) throw std::runtime_error("Unpermitted manifest difference: " + k);
        differingKeys.push_back(k);
        if (k == "derivation" || k == "historical_producer_fields") checkProvenanceLeaves(bm[qk], em[qk], k, differingLeaves);
        else if (k.size() > 7 && k.compare(k.size() - 7, 7, "_sha256") == 0) { if (!isHex64(bm[qk].toString().toStdString()) || !isHex64(em[qk].toString().toStdString())) throw std::runtime_error("Hash field malformed: " + k); }
    }
    std::sort(differingKeys.begin(), differingKeys.end());
    int64_t extraPet = 0;
    if (permitted.count("daily_pet")) {
        const auto op = bm["daily_pet"].toArray(), np = em["daily_pet"].toArray();
        if (np.size() < op.size() || static_cast<int64_t>(np.size()) - static_cast<int64_t>(op.size()) != integer(decl, "permitted_daily_pet_extension_records")) throw std::runtime_error("daily_pet extension record count differs from declaration");
        for (int i = 0; i < op.size(); ++i) if (op[i] != np[i]) throw std::runtime_error("daily_pet prefix differs at record " + std::to_string(i));
        for (int i = op.size() + 1; i < np.size(); ++i) if (np[i].toObject()["day_start_epoch_seconds"].toDouble() <= np[i - 1].toObject()["day_start_epoch_seconds"].toDouble()) throw std::runtime_error("daily_pet extension not strictly increasing");
        extraPet = np.size() - op.size();
    }
    // ---- rain: full extended file hash-bound; must begin with the bundle's exact bytes; parsed by the UNCHANGED parser with an in-memory config copy whose cutoffs and rain hashes are the declared extended ones
    const auto bundleRainBytes = readAll(bundle / "preissue_rain.csv"), extRainBytes = readAll(extRain);
    hydrofusion_ext::requireBytePrefix(extRainBytes, bundleRainBytes, "extended rain file vs bundle rain file");
    const auto extProvJson = readJson(extProv), bundleProvJson = readJson(bundle / "preissue_rain_provenance.json");
    if (extProvJson["release_basis"] != bundleProvJson["release_basis"] || extProvJson["historical_delivery_proven"].toBool(true) != false || bundleProvJson["historical_delivery_proven"].toBool(true) != false) throw std::runtime_error("Rain provenance semantics differ");
    HydroRunConfig cx = c; cx.validation_end_x = extEnd; cx.test_end_x = extEnd + 1;   // in-memory only; the bundle's files and the loaders' guards are untouched
    cx.hydrofusion_preissue_rain_sha256 = hex64(dx, "rain_csv_sha256"); cx.hydrofusion_preissue_rain_provenance_sha256 = hex64(dx, "rain_provenance_sha256");
    const auto rainBundle = loadBoundPreissueRain(c, bundle / "preissue_rain.csv"), rain = loadBoundPreissueRain(cx, extRain);
    for (const auto& kv : rainBundle) { const auto f = rain.find(kv.first); if (f == rain.end() || f->second.origin != kv.second.origin || f->second.valid != kv.second.valid || f->second.release != kv.second.release || f->second.rate != kv.second.rate || f->second.coverage != kv.second.coverage) throw std::runtime_error("Parsed rain differs from the bundle's at origin " + std::to_string(kv.first)); }
    if (rain.empty() || rain.rbegin()->first >= extEnd) throw std::runtime_error("Parsed rain beyond the extended end");
    // ---- rows: original through the unchanged loader at the original cutoff; extension through the unchanged loader at the extended cutoff; the overlap must be identical
    const auto rowsBundle = loadPreparedNativeForForecast((bundle / "native_input_manifest.json").string(), c.hydrofusion_native_manifest_sha256, c.validation_end_x, forecastRecipeV12(c));
    const auto rows = loadPreparedNativeForForecast(extManifest.string(), hex64(dx, "native_manifest_sha256"), extEnd, forecastRecipeV12(c));
    if (rows.size() <= rowsBundle.size()) throw std::runtime_error("Extended package must have more rows than the original");
    for (size_t i = 0; i < rowsBundle.size(); ++i) if (!sameRow(rowsBundle[i], rows[i])) throw std::runtime_error("Loaded native row differs at index " + std::to_string(i));
    for (const auto& r : rows) if (r.x > extEnd || r.x >= kSealStartX) throw std::runtime_error("Row beyond the extended end or inside the reserved period");
    // ---- scoring with the FROZEN weights (never refits)
    auto metadata = reloadHydroFusionMetadata((bundle / "hydrofusion_metadata.txt").string());
    const bool physicalOnly = approach == "pinn_causal_forecast";
    const auto soil = forecastSoilFeatures(rows, rain, cx); const auto targetMask = forecastTargetMask(cx, rain, soil);
    const SplitCutoffs cuts{cx.train_end_x, cx.validation_end_x, cx.test_end_x};
    auto data = prepareHydroFusionSequenceData(rows, forecastTargetMode(cx), cuts, cx.lstm_sequence_length, true, forecastRecipeV5(cx) ? &targetMask : nullptr);
    std::map<int64_t, CausalPhysicalOriginContext> contexts;
    if (forecastRecipeV4(cx) || forecastRecipeV5(cx)) {
        contexts = forecastRecipeV5(cx) ? preissueRainContexts(rows, forecastPhysics(cx), rain, rainHold(cx)) : causalPhysicalOriginContexts(rows, forecastPhysics(cx));
        addForecastContext(data.train, contexts, cx, data.qRef); addForecastContext(data.validation, contexts, cx, data.qRef);
    }
    if (forecastRecipeV5(cx)) { addPreissueRainChannel(data.train, cx, rain); addPreissueRainChannel(data.validation, cx, rain); }
    if (forecastRecipeV12(cx)) { addSoilChannels(data.train, soil, cx, data.qRef); addSoilChannels(data.validation, soil, cx, data.qRef); }
    if ((physicalOnly ? 1.0 : data.qRef) != metadata.qRef) throw std::runtime_error("Training-only q_ref identity mismatch.");
    const auto& model = artifacts.models.at(approach); std::string raw(model.bytes.begin(), model.bytes.end()); std::istringstream bytes(raw);
    torch::serialize::InputArchive archive, weights; archive.load_from(bytes); ForecastNet net{nullptr};
    if (!physicalOnly) { archive.read("weights", weights); net = ForecastNet(isRecurrentForecast(approach), forecastWidths(cx), cx.hydrofusion_ffn_activation == "silu", forecastChannels(cx), parseForecastHistory(cx.hydrofusion_history_hours, cx.lstm_sequence_length), cx.hydrofusion_hidden_dropout); net->load(weights); net->eval(); }
    TensorScaler xs, ys; if (!physicalOnly) { xs.importState(artifacts.scalers.at(approach).input); ys.importState(artifacts.scalers.at(approach).target); }
    std::map<int64_t, double> physics;
    if (isPhysicalForecast(approach)) { physics = forecastPhysicalSeries(rows, cx); if (forecastRecipeV5(cx)) { physics.clear(); for (const auto& r : contexts) physics.emplace(r.first, r.second.next_hour_mean); } }
    if (!physicalOnly) {   // TRAIN-only quantities recomputed from the extension package equal the archived frozen ones exactly
        TensorScaler ex, ey; ex.fit(data.train.x, "standardize");
        const auto ref = selectedForecastReference(data.train, rows, contexts, physics, cx, approach, rain, data.qRef);
        ey.fit(forecastTargets(data.train, forecastTargetMode(cx), metadata.qRef, ref), "standardize");
        auto same = [](const HydroScalerState& a, const HydroScalerState& b) { return a.method == b.method && a.shape == b.shape && a.offset == b.offset && a.scale == b.scale; };
        if (!same(ex.exportState(), artifacts.scalers.at(approach).input) || !same(ey.exportState(), artifacts.scalers.at(approach).target)) throw std::runtime_error("Archived scalers differ from training-only eligible support.");
        if (forecastUsesFlowObjective(cx)) { torch::Tensor s; archive.read("training_flow_scale", s); if (s.item<double>() != forecastFlowScale(data.train, cuts, cx.lstm_sequence_length)) throw std::runtime_error("Archived flow scale differs from training-only eligible support."); }
    }
    if (forecastRecipeV7(cx)) { torch::Tensor s; archive.read("training_log_scale", s); const double e = sharedTrainingLogDischargeScale(data.train.originX, data.train.targetX, data.train.observedTargetQ, cuts, metadata.qRef, cx.lstm_sequence_length); if (!std::isfinite(s.item<double>()) || std::abs(s.item<double>() - e) > 1e-12) throw std::runtime_error("Shared log scale differs from TRAIN-only support."); }
    torch::NoGradGuard guard; const auto& ev = data.validation;
    auto reference = selectedForecastReference(ev, rows, contexts, physics, cx, approach, rain, data.qRef).contiguous();
    std::vector<double> predicted = physicalOnly ? std::vector<double>(reference.data_ptr<double>(), reference.data_ptr<double>() + reference.numel()) : forecastReconstruct(forecastTargetMode(cx), ys.inverseTransform(net->forward(xs.transform(ev.x))), reference, metadata.qRef);
    // ---- acceptance: every ARCHIVED row must be reproduced exactly; extra rows must lie beyond the original boundary; nothing duplicated, missing or non-finite
    const auto& result = artifacts.results.at(approach); std::vector<int64_t> targets(ev.targetX.begin(), ev.targetX.end()), origins(ev.originX.begin(), ev.originX.end());
    hydrofusion_ext::requireUnique(targets, "extended evaluation rows"); std::vector<double> observed(ev.observedTargetQ.begin(), ev.observedTargetQ.end());
    hydrofusion_ext::requireFinite(predicted, "extended predictions"); hydrofusion_ext::requireFinite(observed, "extended observed");
    std::map<int64_t, size_t> pos; for (size_t i = 0; i < targets.size(); ++i) pos[targets[i]] = i;
    hydrofusion_ext::ReplayArrays archived{std::vector<int64_t>(result.x.begin(), result.x.end()), std::vector<double>(result.y_true.begin(), result.y_true.end()), std::vector<double>(result.y_pred.begin(), result.y_pred.end())};
    hydrofusion_ext::ReplayArrays overlap; for (auto x : archived.x) { const auto f = pos.find(x); if (f == pos.end()) throw std::runtime_error("Archived row missing from the extended evaluation: target x=" + std::to_string(x)); overlap.x.push_back(x); overlap.observed.push_back(observed[f->second]); overlap.predicted.push_back(predicted[f->second]); }
    const double maxVsArchived = hydrofusion_ext::checkReplay(archived, overlap);
    std::set<int64_t> archivedSet(archived.x.begin(), archived.x.end()); size_t extra = 0; int64_t maxTarget = 0, maxOrigin = 0, minExtra = INT64_MAX;
    for (size_t i = 0; i < targets.size(); ++i) { maxTarget = std::max(maxTarget, targets[i]); maxOrigin = std::max(maxOrigin, origins[i]); if (!archivedSet.count(targets[i])) { ++extra; minExtra = std::min(minExtra, targets[i]); if (targets[i] <= c.validation_end_x) throw std::runtime_error("A non-archived row lies inside the original boundary: target x=" + std::to_string(targets[i])); } }
    if (maxTarget > extEnd || maxOrigin >= extEnd || extra == 0) throw std::runtime_error("Extended evaluation range invalid");
    std::vector<std::pair<int64_t, int64_t>> pairs; for (size_t i = 0; i < targets.size(); ++i) pairs.emplace_back(origins[i], targets[i]); validateOriginTargetMap(pairs, 1);
    {   std::ofstream o(predPath, std::ios::binary); if (!o) throw std::runtime_error("Cannot create predictions"); o << "approach,index,split,x,observed,predicted,residual\n" << std::setprecision(17);
        for (size_t i = 0; i < targets.size(); ++i) o << approach << ',' << i << ',' << (archivedSet.count(targets[i]) ? "validation" : "extension") << ',' << targets[i] << ',' << observed[i] << ',' << predicted[i] << ',' << predicted[i] - observed[i] << '\n'; o.close(); if (!o) throw std::runtime_error("Predictions write failed"); }
    const auto after = hashTree(bundle); if (after != before) throw std::runtime_error("Bundle files changed during scoring");
    QJsonObject rep;
    rep["schema"] = "HydroFusionEvalExtensionScoreReport-v1"; rep["result"] = "PASS"; rep["approach"] = QString::fromStdString(approach); rep["bundle"] = QString::fromStdString(bundle.string());
    rep["declaration_sha256"] = QString::fromStdString(sha256File(declPath.string())); rep["predictions_csv_sha256"] = QString::fromStdString(sha256File(predPath)); rep["authorization_reference"] = QString::fromStdString(str(dbd, "authorization_reference"));
    rep["bundle_checkpoint_sha256"] = QString::fromStdString(artifacts.models.at(approach).sha256); rep["bundle_tree_digest_before_after"] = QString::fromStdString(treeDigest(before));
    rep["original_validation_end_x"] = static_cast<double>(c.validation_end_x); rep["extended_end_x"] = static_cast<double>(extEnd); rep["max_target_x_scored"] = static_cast<double>(maxTarget); rep["max_origin_x_scored"] = static_cast<double>(maxOrigin); rep["first_extension_target_x"] = static_cast<double>(minExtra);
    rep["rows_scored_total"] = static_cast<double>(targets.size()); rep["archived_rows_replayed"] = static_cast<double>(archived.x.size()); rep["extension_rows_scored"] = static_cast<double>(extra); rep["max_abs_diff_replay_vs_archived"] = maxVsArchived;
    rep["interval_csv_rows"] = static_cast<double>(csv.newRows); rep["interval_overlap_rows_compared"] = static_cast<double>(csv.oldRows); rep["parsed_rain_rows"] = static_cast<double>(rain.size());
    QJsonArray dk; for (const auto& k : differingKeys) dk.append(QString::fromStdString(k)); rep["manifest_keys_that_differ"] = dk; rep["daily_pet_trailing_records_added"] = static_cast<double>(extraPet);
    rep["reserved_period_rows_read"] = 0; rep["gradient_steps"] = 0; rep["production_api_checks_beyond_boundary"] = "not possible without changing the guard; overlap API checks were done in step 1";
    std::ofstream out(reportPath, std::ios::binary | std::ios::trunc); if (!out) throw std::runtime_error("Cannot create report"); out << QJsonDocument(rep).toJson(QJsonDocument::Indented).toStdString(); out.close();
    std::cout << std::setprecision(17) << "PASS " << approach << " rows=" << targets.size() << " extension_rows=" << extra << " max_target_x=" << maxTarget << " replay_vs_archived_max_abs=" << maxVsArchived << '\n';
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
