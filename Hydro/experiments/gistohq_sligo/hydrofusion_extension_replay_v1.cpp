// E1 step 1: evaluation-extension REPLAY (dry test). Opens an existing forecast bundle READ-ONLY through the unchanged loader and guards, binds an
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
static const std::set<std::string> kMayDiffer = {"interval_csv_sha256", "parent_manifest_sha256", "parent_csv_sha256", "policy_sha256", "radar_receipt_sha256", "source_id", "derivation", "historical_producer_fields", "daily_pet"};

int main(int argc, char** argv) { try {
    if (argc != 4) throw std::invalid_argument("Pass BUNDLE_DIR DECLARATION.json NEW_REPORT.json");
    const fs::path bundle = fs::canonical(argv[1]), declPath = fs::canonical(argv[2]), reportPath = argv[3];
    if (fs::exists(reportPath)) throw std::invalid_argument("Refusing existing report");
    torch::set_num_threads(1);
    const auto before = hashTree(bundle);
    const auto decl = readJson(declPath);
    if (str(decl, "schema") != "HydroFusionEvalExtensionDeclaration-v1") throw std::runtime_error("Unsupported declaration schema");
    auto artifacts = HydroArtifactLoader().loadForInference(bundle.string());   // unchanged loader: bundle manifest hash validation runs here
    if (artifacts.models.size() != 1) throw std::runtime_error("One forecast model required.");
    const auto approach = artifacts.models.begin()->first;
    if (!isExtendedForecast(approach)) throw std::runtime_error("Unsupported forecast family.");
    const auto& c = artifacts.experiment.config;
    if (!c.hydrofusion_development_only) throw std::runtime_error("Development-only bundles only.");
    // ---- declaration binds THIS bundle and the ORIGINAL boundary
    const auto db = decl["bundle"].toObject(), dx = decl["extension"].toObject(), dm = decl["permitted_source_id_mapping"].toObject(), dbd = decl["boundary"].toObject();
    if (str(decl, "approach") != approach) throw std::runtime_error("Declaration approach mismatch");
    if (integer(db, "train_end_x") != c.train_end_x || integer(db, "validation_end_x") != c.validation_end_x || integer(db, "test_end_x") != c.test_end_x) throw std::runtime_error("Declaration cutoffs differ from bundle config");
    if (integer(dbd, "max_evaluated_target_x") != c.validation_end_x || dbd["beyond_boundary_evaluation"].toBool(true) != false) throw std::runtime_error("Declaration must enforce the original evaluation boundary");
    if (hex64(db, "checkpoint_sha256") != artifacts.models.at(approach).sha256) throw std::runtime_error("Checkpoint hash differs from declaration");
    if (hex64(db, "config_sha256") != sha256File((bundle / "experiment_config.json").string())) throw std::runtime_error("Config hash differs from declaration");
    if (hex64(db, "native_manifest_sha256") != sha256File((bundle / "native_input_manifest.json").string()) || db["native_manifest_sha256"].toString().toStdString() != c.hydrofusion_native_manifest_sha256) throw std::runtime_error("Bundle native manifest hash differs from declaration/config");
    if (hex64(db, "bundle_tree_digest") != treeDigest(before)) throw std::runtime_error("Bundle tree digest differs from declaration");
    const fs::path extManifest = str(dx, "native_manifest_path"), extDir = extManifest.parent_path(), extRain = str(dx, "rain_csv_path"), extProv = extRain.parent_path() / "preissue_rain_provenance.json";
    if (hex64(dx, "native_manifest_sha256") != sha256File(extManifest.string()) || hex64(dx, "interval_csv_sha256") != sha256File((extDir / "intervals.csv").string()) ||
        hex64(dx, "rain_provenance_sha256") != sha256File(extProv.string())) throw std::runtime_error("Extension input hash differs from declaration");
    (void)hex64(dx, "rain_csv_sha256");   // declared for step 2; step 1 deliberately never reads the extended rain file beyond the bundle-sized prefix
    const auto oldSource = str(dm, "old"), newSource = str(dm, "new");
    // ---- intervals: every field identical except the declared source_id mapping
    const auto csv = hydrofusion_ext::compareIntervalCsv(readAll(bundle / "intervals.csv"), readAll(extDir / "intervals.csv"), oldSource, newSource);
    // ---- manifests: only the allow-listed provenance keys may differ; declaration cannot widen the allow-list
    const auto bm = readJson(bundle / "native_input_manifest.json"), em = readJson(extManifest);
    std::set<std::string> permitted; for (const auto& v : decl["permitted_manifest_differences"].toArray()) permitted.insert(v.toString().toStdString());
    for (const auto& k : permitted) if (!kMayDiffer.count(k)) throw std::runtime_error("Declaration permits a key outside the tool's allow-list: " + k);
    if (bm["source_id"].toString().toStdString() != oldSource || em["source_id"].toString().toStdString() != newSource) throw std::runtime_error("Manifest source_id differs from declared mapping");
    QSet<QString> keys; for (const auto& k : bm.keys()) keys.insert(k); for (const auto& k : em.keys()) keys.insert(k);
    std::vector<std::string> differingKeys, differingLeaves;
    for (const auto& qk : keys) {
        const auto k = qk.toStdString();
        if (bm[qk] == em[qk]) continue;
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
    // ---- rain: the extended file must begin with the exact bytes of the bundle's rain file. Only that many bytes are read; the unchanged parser then
    // loads the bundle's own file (identical bytes) and itself rejects any file whose row inventory differs from the original boundary.
    const auto bundleRainBytes = readAll(bundle / "preissue_rain.csv");
    {   std::ifstream f(extRain, std::ios::binary); if (!f) throw std::runtime_error("Cannot read extended rain file");
        std::string head(bundleRainBytes.size(), '\0'); f.read(&head[0], static_cast<std::streamsize>(head.size())); if (static_cast<size_t>(f.gcount()) != head.size()) throw std::runtime_error("Extended rain file shorter than the bundle rain file");
        hydrofusion_ext::requireBytePrefix(head, bundleRainBytes, "extended rain file vs bundle rain file"); }
    const auto extProvJson = readJson(extProv), bundleProvJson = readJson(bundle / "preissue_rain_provenance.json");
    if (extProvJson["release_basis"] != bundleProvJson["release_basis"] || extProvJson["historical_delivery_proven"].toBool(true) != false || bundleProvJson["historical_delivery_proven"].toBool(true) != false) throw std::runtime_error("Rain provenance semantics differ");
    const auto rainBundle = loadBoundPreissueRain(c, bundle / "preissue_rain.csv");
    if (rainBundle.empty() || rainBundle.rbegin()->first > c.validation_end_x) throw std::runtime_error("Parsed rain exceeds the original boundary");
    const auto& rainExt = rainBundle;   // byte-identical prefix => identical parse
    // ---- rows through the UNCHANGED loader, both packages, both cut at the original boundary
    const auto rowsBundle = loadPreparedNativeForForecast((bundle / "native_input_manifest.json").string(), c.hydrofusion_native_manifest_sha256, c.validation_end_x, forecastRecipeV12(c));
    const auto rowsExt = loadPreparedNativeForForecast(extManifest.string(), hex64(dx, "native_manifest_sha256"), c.validation_end_x, forecastRecipeV12(c));
    if (rowsBundle.size() != rowsExt.size() || rowsExt.empty()) throw std::runtime_error("Loaded row counts differ");
    for (size_t i = 0; i < rowsExt.size(); ++i) { if (!sameRow(rowsBundle[i], rowsExt[i])) throw std::runtime_error("Loaded native row differs at index " + std::to_string(i)); if (rowsExt[i].x > c.validation_end_x) throw std::runtime_error("Row beyond original boundary loaded"); }
    // ---- replay (frozen weights; mirrors the closed 1-thread reload tool, never refits anything)
    HydroFusionForecastInference predictor(artifacts, bundle.string(), approach);
    auto metadata = reloadHydroFusionMetadata((bundle / "hydrofusion_metadata.txt").string());
    const bool physicalOnly = approach == "pinn_causal_forecast";
    struct Replay { std::vector<int64_t> origin, target; std::vector<double> observed, predicted; double qRef = 0; };
    auto replay = [&](const std::vector<HourlyRow>& rows, const std::map<int64_t, PreissueRain>& rain) {
        const auto soil = forecastSoilFeatures(rows, rain, c); const auto targetMask = forecastTargetMask(c, rain, soil);
        auto data = prepareHydroFusionSequenceData(rows, forecastTargetMode(c), {c.train_end_x, c.validation_end_x, c.test_end_x}, c.lstm_sequence_length, true, forecastRecipeV5(c) ? &targetMask : nullptr);
        std::map<int64_t, CausalPhysicalOriginContext> contexts;
        if (forecastRecipeV4(c) || forecastRecipeV5(c)) {
            contexts = forecastRecipeV5(c) ? preissueRainContexts(rows, forecastPhysics(c), rain, rainHold(c)) : causalPhysicalOriginContexts(rows, forecastPhysics(c));
            addForecastContext(data.train, contexts, c, data.qRef); addForecastContext(data.validation, contexts, c, data.qRef);
        }
        if (forecastRecipeV5(c)) { addPreissueRainChannel(data.train, c, rain); addPreissueRainChannel(data.validation, c, rain); }
        if (forecastRecipeV12(c)) { addSoilChannels(data.train, soil, c, data.qRef); addSoilChannels(data.validation, soil, c, data.qRef); }
        if ((physicalOnly ? 1.0 : data.qRef) != metadata.qRef) throw std::runtime_error("Training-only q_ref identity mismatch.");
        const auto& model = artifacts.models.at(approach); std::string raw(model.bytes.begin(), model.bytes.end()); std::istringstream bytes(raw);
        torch::serialize::InputArchive archive, weights; archive.load_from(bytes); ForecastNet net{nullptr};
        if (!physicalOnly) { archive.read("weights", weights); net = ForecastNet(isRecurrentForecast(approach), forecastWidths(c), c.hydrofusion_ffn_activation == "silu", forecastChannels(c), parseForecastHistory(c.hydrofusion_history_hours, c.lstm_sequence_length), c.hydrofusion_hidden_dropout); net->load(weights); net->eval(); }
        TensorScaler xs, ys; if (!physicalOnly) { xs.importState(artifacts.scalers.at(approach).input); ys.importState(artifacts.scalers.at(approach).target); }
        std::map<int64_t, double> physics;
        if (isPhysicalForecast(approach)) { physics = forecastPhysicalSeries(rows, c); if (forecastRecipeV5(c)) { physics.clear(); for (const auto& r : contexts) physics.emplace(r.first, r.second.next_hour_mean); } }
        if (!physicalOnly) {   // TRAIN-only quantities recomputed from the (extension) package must equal the archived frozen ones exactly
            TensorScaler ex, ey; ex.fit(data.train.x, "standardize");
            const auto ref = selectedForecastReference(data.train, rows, contexts, physics, c, approach, rain, data.qRef);
            ey.fit(forecastTargets(data.train, forecastTargetMode(c), metadata.qRef, ref), "standardize");
            auto same = [](const HydroScalerState& a, const HydroScalerState& b) { return a.method == b.method && a.shape == b.shape && a.offset == b.offset && a.scale == b.scale; };
            if (!same(ex.exportState(), artifacts.scalers.at(approach).input) || !same(ey.exportState(), artifacts.scalers.at(approach).target)) throw std::runtime_error("Archived scalers differ from training-only eligible support.");
            if (forecastUsesFlowObjective(c)) { torch::Tensor s; archive.read("training_flow_scale", s); if (s.item<double>() != forecastFlowScale(data.train, {c.train_end_x, c.validation_end_x, c.test_end_x}, c.lstm_sequence_length)) throw std::runtime_error("Archived flow scale differs from training-only eligible support."); }
        }
        if (forecastRecipeV7(c)) { torch::Tensor s; archive.read("training_log_scale", s); const double e = sharedTrainingLogDischargeScale(data.train.originX, data.train.targetX, data.train.observedTargetQ, {c.train_end_x, c.validation_end_x, c.test_end_x}, metadata.qRef, c.lstm_sequence_length); if (!std::isfinite(s.item<double>()) || std::abs(s.item<double>() - e) > 1e-12) throw std::runtime_error("Shared log scale differs from TRAIN-only support."); }
        torch::NoGradGuard guard; const auto& ev = data.validation;
        auto reference = selectedForecastReference(ev, rows, contexts, physics, c, approach, rain, data.qRef).contiguous();
        std::vector<double> predicted = physicalOnly ? std::vector<double>(reference.data_ptr<double>(), reference.data_ptr<double>() + reference.numel()) : forecastReconstruct(forecastTargetMode(c), ys.inverseTransform(net->forward(xs.transform(ev.x))), reference, metadata.qRef);
        Replay r; r.qRef = metadata.qRef; r.predicted = predicted;
        for (size_t i = 0; i < predicted.size(); ++i) { r.origin.push_back(ev.originX[i]); r.target.push_back(ev.targetX[i]); r.observed.push_back(ev.observedTargetQ[i]); }
        return r;
    };
    const auto repBundle = replay(rowsBundle, rainBundle), repExt = replay(rowsExt, rainExt);
    const auto& result = artifacts.results.at(approach);
    hydrofusion_ext::ReplayArrays archived{std::vector<int64_t>(result.x.begin(), result.x.end()), std::vector<double>(result.y_true.begin(), result.y_true.end()), std::vector<double>(result.y_pred.begin(), result.y_pred.end())};
    auto arrays = [](const Replay& r) { return hydrofusion_ext::ReplayArrays{r.target, r.observed, r.predicted}; };
    const double maxVsBundlePkg = hydrofusion_ext::checkReplay(archived, arrays(repBundle)), maxVsExtPkg = hydrofusion_ext::checkReplay(archived, arrays(repExt));
    const double maxPkgVsPkg = hydrofusion_ext::checkReplay(arrays(repBundle), arrays(repExt), 0.0, 0.0);   // identical inputs + identical code => bitwise-identical output
    for (size_t i = 0; i < result.x.size(); ++i) if (result.split[i] != "validation") throw std::runtime_error("Archived row is not a validation row");
    auto map = readOriginTargetMapCsv(bundle / "hydrofusion_origin_target_map.csv"); validateOriginTargetMap(map, 1);
    if (map.size() != repExt.target.size()) throw std::runtime_error("Origin/target map size mismatch");
    for (size_t i = 0; i < map.size(); ++i) if (map[i] != std::make_pair(repExt.origin[i], repExt.target[i])) throw std::runtime_error("Origin/target map identity mismatch");
    int64_t maxTarget = 0, maxOrigin = 0; for (size_t i = 0; i < repExt.target.size(); ++i) { maxTarget = std::max(maxTarget, repExt.target[i]); maxOrigin = std::max(maxOrigin, repExt.origin[i]); }
    if (maxTarget > c.validation_end_x || maxOrigin >= c.validation_end_x) throw std::runtime_error("Evaluation row beyond the original boundary");
    size_t apiChecks = 0;   // sampled production-API checks on rows strictly inside the original boundary (the guard itself is unchanged and still refuses beyond it)
    for (size_t i = 0; i < repExt.target.size(); ++i) if (i == 0 || i + 1 == repExt.target.size() || i % std::max<size_t>(1, repExt.target.size() / 10) == 0) {
        std::vector<HourlyRow> prefix; for (const auto& r : rowsExt) if (r.x <= repExt.origin[i]) prefix.push_back(r);
        const double actual = predictor.predictAt(prefix, repExt.origin[i]);
        if (!std::isfinite(actual) || std::abs(actual - repExt.predicted[i]) > 1e-5 + 1e-5 * std::abs(actual)) throw std::runtime_error("Production target-free inference mismatch.");
        ++apiChecks;
    }
    const auto after = hashTree(bundle);
    if (after != before) throw std::runtime_error("Bundle files changed during replay");
    QJsonObject rep;
    rep["schema"] = "HydroFusionEvalExtensionReplayReport-v1"; rep["result"] = "PASS"; rep["approach"] = QString::fromStdString(approach);
    rep["bundle"] = QString::fromStdString(bundle.string()); rep["declaration_sha256"] = QString::fromStdString(sha256File(declPath.string()));
    rep["bundle_checkpoint_sha256"] = QString::fromStdString(artifacts.models.at(approach).sha256); rep["bundle_tree_digest_before_after"] = QString::fromStdString(treeDigest(before)); rep["bundle_file_count"] = static_cast<int>(before.size());
    rep["original_validation_end_x"] = static_cast<double>(c.validation_end_x); rep["max_target_x_replayed"] = static_cast<double>(maxTarget); rep["max_origin_x_replayed"] = static_cast<double>(maxOrigin);
    rep["rows_loaded_per_package"] = static_cast<double>(rowsExt.size()); rep["evaluation_rows_replayed"] = static_cast<double>(repExt.target.size()); rep["archived_rows"] = static_cast<double>(archived.x.size());
    rep["interval_csv_rows_compared"] = static_cast<double>(csv.rows); rep["parsed_rain_rows"] = static_cast<double>(rainBundle.size()); rep["rain_bytes_prefix_identical"] = static_cast<double>(bundleRainBytes.size()); rep["extended_rain_bytes_read"] = static_cast<double>(bundleRainBytes.size());
    rep["max_abs_diff_replay_vs_archived_bundle_package"] = maxVsBundlePkg; rep["max_abs_diff_replay_vs_archived_extension_package"] = maxVsExtPkg; rep["max_abs_diff_bundle_package_vs_extension_package"] = maxPkgVsPkg;
    rep["api_checks_inside_boundary"] = static_cast<double>(apiChecks); rep["permitted_source_id_mapping_old"] = QString::fromStdString(oldSource); rep["permitted_source_id_mapping_new"] = QString::fromStdString(newSource);
    QJsonArray dk; for (const auto& k : differingKeys) dk.append(QString::fromStdString(k)); rep["manifest_keys_that_differ"] = dk;
    QJsonArray dl; for (const auto& k : differingLeaves) dl.append(QString::fromStdString(k)); rep["provenance_hash_leaves_that_differ"] = dl; rep["daily_pet_trailing_records_added"] = static_cast<double>(extraPet);
    rep["post_boundary_rows_parsed_or_scored"] = 0; rep["gradient_steps"] = 0;
    std::ofstream out(reportPath, std::ios::binary | std::ios::trunc); if (!out) throw std::runtime_error("Cannot create report"); out << QJsonDocument(rep).toJson(QJsonDocument::Indented).toStdString(); out.close();
    std::cout << std::setprecision(17) << "PASS " << approach << " rows=" << repExt.target.size() << " max_target_x=" << maxTarget << " replay_vs_archived(bundle pkg)=" << maxVsBundlePkg << " (extension pkg)=" << maxVsExtPkg << " pkg_vs_pkg=" << maxPkgVsPkg << " api_checks=" << apiChecks << '\n';
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; } }
