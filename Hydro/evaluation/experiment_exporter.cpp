#include "../models/hydrofusion_forecast_modes.h"
#include "experiment_exporter.h"
#include "../dataset/hydro_package_directory.h"
#include "../dataset/hydro_checksum.h"
#include "hydro_metrics.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>
#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <unistd.h>
#endif

namespace {
std::string escapeJson(const std::string& value) {
    std::string out;
    static constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(hex[c >> 4]);
                out.push_back(hex[c & 0x0f]);
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

void requireStream(const std::ofstream& stream, const std::filesystem::path& path) {
    if (!stream) throw std::runtime_error("Unable to write experiment artifact: " + path.string());
}

void finalizeStream(std::ofstream& stream, const std::filesystem::path& path) {
    stream.close();
    if (!stream) throw std::runtime_error("Unable to finalize experiment artifact: " + path.string());
}

class StagedExperimentDirectory {
public:
    explicit StagedExperimentDirectory(std::filesystem::path destination)
        : destination_(std::move(destination)) {
        std::filesystem::create_directories(destination_.parent_path());
        lock_ = destination_.string() + ".lock";
        std::error_code lockError;
        if (!std::filesystem::create_directory(lock_, lockError)) {
            lockError.clear();
            if (!recoverStaleLock() || !std::filesystem::create_directory(lock_, lockError)) {
                throw std::runtime_error("Experiment export destination is locked: " + destination_.string());
            }
        }
        try {
            writeLockOwner();
            if (std::filesystem::exists(destination_)) {
                throw std::runtime_error("Experiment export destination already exists: " + destination_.string());
            }
            for (std::size_t attempt = 0; attempt < 1000; ++attempt) {
                const auto candidate = std::filesystem::path(destination_.string() + ".tmp." + std::to_string(attempt));
                std::error_code error;
                if (std::filesystem::create_directory(candidate, error)) {
                    staging_ = candidate;
                    return;
                }
                if (error && error != std::errc::file_exists) {
                    throw std::filesystem::filesystem_error("Unable to create experiment staging directory",
                                                            candidate, error);
                }
            }
            throw std::runtime_error("Unable to reserve a unique experiment staging directory for: " + destination_.string());
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove_all(lock_, ignored);
            throw;
        }
    }

    ~StagedExperimentDirectory() {
        if (!committed_) {
            std::error_code ignored;
            std::filesystem::remove_all(staging_, ignored);
        }
        std::error_code ignored;
        std::filesystem::remove_all(lock_, ignored);
    }

    const std::filesystem::path& path() const { return staging_; }

    void commit() {
        std::filesystem::rename(staging_, destination_);
        committed_ = true;
    }

private:
    void writeLockOwner() const {
        std::ofstream owner(lock_ / "owner.pid");
        if (!owner) throw std::runtime_error("Unable to record experiment export lock owner.");
#ifdef _WIN32
        owner << 0 << '\n';
#else
        owner << static_cast<long long>(::getpid()) << '\n';
#endif
        owner.close();
        if (!owner) throw std::runtime_error("Unable to finalize experiment export lock owner.");
    }

    bool recoverStaleLock() const {
#ifdef _WIN32
        return false;
#else
        std::ifstream owner(lock_ / "owner.pid");
        long long processId = 0;
        if (!(owner >> processId) || processId <= 0 ||
            static_cast<unsigned long long>(processId) >
                static_cast<unsigned long long>(std::numeric_limits<pid_t>::max())) return false;
        errno = 0;
        if (::kill(static_cast<pid_t>(processId), 0) == 0 || errno != ESRCH) return false;
        std::error_code error;
        return std::filesystem::remove_all(lock_, error) > 0 && !error;
#endif
    }

    std::filesystem::path destination_;
    std::filesystem::path staging_;
    std::filesystem::path lock_;
    bool committed_ = false;
};

std::string safeFileStem(const std::string& value) {
    std::string stem;
    for (const unsigned char c : value) stem.push_back(std::isalnum(c) ? static_cast<char>(std::tolower(c)) : '_');
    if (stem.empty()) throw std::runtime_error("Approach name cannot produce an empty checkpoint filename.");
    return stem;
}

bool supportedApproach(const std::string& approach) {
    return approach == "ffn" || approach == "ffn_pinn" || approach == "pinn" ||
           approach == "lstm" || approach == "lstm_pinn" || approach == "lstm_multiscale" ||
           approach == "ffn_hydrofusion" || hydrofusion::isExtendedForecast(approach);
}

bool checkpointFormatMatchesApproach(const std::string& approach, const std::string& format) {
    if (hydrofusion::isExtendedForecast(approach)) return format == "hydrofusion-forecast-v1" || format == "hydrofusion-forecast-v2" || format == "hydrofusion-forecast-v3" || format == "hydrofusion-forecast-v4" || format == "hydrofusion-forecast-v5" || format == "hydrofusion-forecast-v6" || format == "hydrofusion-forecast-v7" || format == "hydrofusion-forecast-v8" || format == "hydrofusion-forecast-v9" || format == "hydrofusion-forecast-v10" || format == "hydrofusion-forecast-v11" || format == "hydrofusion-forecast-v12";
    // Opt-in HydroFusion forecasting mode: reuses NeuralNetworkWrapper
    // exactly like plain "ffn", so the same checkpoint-format rule
    // applies -- see Hydro/models/ffn_hydrofusion_wrapper.cpp.
    if (approach == "ffn" || approach == "ffn_hydrofusion") return format == "neuralnetworkwrapper-v1";
    if (approach == "lstm" || approach == "lstm_pinn") return format == "torch-module-v1";
    if (approach == "lstm_multiscale") return format == "torch-module-v1-multiscale";
    if (approach == "ffn_pinn" || approach == "pinn") {
        return format == "neuralnetworkwrapper-v1" || format == "torch-sequential-v1";
    }
    return false;
}

void validateExportResult(const std::string& approach, const HydroRunResult& result) {
    if (!supportedApproach(approach)) throw std::invalid_argument("Unsupported Hydro export approach: " + approach);
    if (!result.success) throw std::invalid_argument("Cannot export unsuccessful Hydro result: " + approach);
    if (result.x.empty() || result.x.size() != result.y_true.size() || result.x.size() != result.y_pred.size() ||
        result.x.size() != result.split.size()) {
        throw std::invalid_argument("Hydro export prediction series are empty or misaligned for: " + approach);
    }
    for (std::size_t i = 0; i < result.x.size(); ++i) {
        // "beyond_test_end" marks rows past a caller-requested bounded test
        // window (chronological_split.h's testEndRatio) - legitimate,
        // deliberately excluded from "test" rather than invalid data. See
        // that header's doc comment for why a bounded test window exists.
        if (!std::isfinite(result.x[i]) || !std::isfinite(result.y_true[i]) || !std::isfinite(result.y_pred[i]) ||
            (result.split[i] != "train" && result.split[i] != "validation" && result.split[i] != "test" &&
             result.split[i] != "beyond_test_end")) {
            throw std::invalid_argument("Hydro export contains invalid prediction data for: " + approach);
        }
    }
    if (!result.physics_residual.empty() && result.physics_residual.size() != result.x.size()) {
        throw std::invalid_argument("Hydro export physics residuals do not align for: " + approach);
    }
    if (result.model_checkpoint.empty() || !checkpointFormatMatchesApproach(approach, result.model_checkpoint_format)) {
        throw std::invalid_argument("Hydro export checkpoint is missing or has an unsupported format for: " + approach);
    }
    const auto validateScaler = [&](const HydroScalerState& state, const char* kind) {
        if (state.offset.empty() || state.offset.size() != state.scale.size() || state.shape.empty()) {
            throw std::invalid_argument("Hydro export has incomplete " + std::string(kind) + " scaler for: " + approach);
        }
        if (state.method != "none" && state.method != "standardize" && state.method != "minmax" &&
            state.method != "log_standardize" && state.method != "asinh_standardize") {
            throw std::invalid_argument("Hydro export has unsupported scaler method for: " + approach);
        }
        std::size_t expected = 1;
        for (const auto extent : state.shape) {
            if (extent <= 0 || expected > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(extent)) {
                throw std::invalid_argument("Hydro export scaler shape is invalid for: " + approach);
            }
            expected *= static_cast<std::size_t>(extent);
        }
        if (expected != state.offset.size()) {
            throw std::invalid_argument("Hydro export scaler shape does not match values for: " + approach);
        }
        for (std::size_t i = 0; i < state.offset.size(); ++i) {
            if (!std::isfinite(state.offset[i]) || !std::isfinite(state.scale[i]) || state.scale[i] == 0.0) {
                throw std::invalid_argument("Hydro export scaler values are invalid for: " + approach);
            }
        }
    };
    validateScaler(result.input_scaler, "input");
    validateScaler(result.target_scaler, "target");
    if (!result.training_loss_history.empty() &&
        (result.best_epoch < 1 || static_cast<std::size_t>(result.best_epoch) > result.training_loss_history.size())) {
        throw std::invalid_argument("Hydro export best epoch is outside training history for: " + approach);
    }
}
}

void HydroExperimentExporter::exportRun(const std::string& outputDirectory,
                                        const std::string& experimentId,
                                        const HydroRunConfig& config,
                                        const std::map<std::string, HydroRunResult>& results,
                                        std::size_t callerConfigSize,
                                        std::size_t callerResultSize) const {
    // Defaults are evaluated in the caller TU. Reject stale aggregate layouts
    // before copying map nodes or dereferencing config strings.
    if (callerConfigSize != sizeof(HydroRunConfig) || callerResultSize != sizeof(HydroRunResult)) {
        throw std::runtime_error("Hydro export ABI layout mismatch; rebuild all translation units from one source snapshot.");
    }
    if (experimentId.empty()) throw std::invalid_argument("Experiment ID cannot be empty.");
    const std::filesystem::path experimentName(experimentId);
    if (experimentId == "." || experimentId == ".." || experimentName.is_absolute() ||
        experimentName.has_parent_path() || experimentId.find('/') != std::string::npos ||
        experimentId.find('\\') != std::string::npos || experimentId.find('\0') != std::string::npos) {
        throw std::invalid_argument("Experiment ID must be a single filename without path components.");
    }
    if (results.empty()) throw std::invalid_argument("Hydro experiment export requires at least one result.");
    for (const auto& entry : results) validateExportResult(entry.first, entry.second);
    auto exportResults = results;
    const std::string evaluationSplit=config.hydrofusion_development_only?"validation":"test";
    for (auto& entry : exportResults) {
        if(config.hydrofusion_development_only){
            if(!hydrofusion::isExtendedForecast(entry.first)||(!hydrofusion::forecastRecipeV4(config)&&!hydrofusion::forecastRecipeV5(config))||entry.second.model_checkpoint_format!=hydrofusion::forecastCheckpointFormat(config))throw std::invalid_argument("Development export requires explicit v4/v5 forecast.");
            for(size_t i=0;i<entry.second.x.size();++i)if(entry.second.split[i]!="validation"||entry.second.x[i]<=config.train_end_x||entry.second.x[i]>config.validation_end_x)throw std::invalid_argument("Development export refuses non-validation support.");
        }
        std::vector<double> observedTest;
        std::vector<double> predictedTest;
        for (std::size_t i = 0; i < entry.second.split.size(); ++i) {
            if (entry.second.split[i] != evaluationSplit) continue;
            observedTest.push_back(entry.second.y_true[i]);
            predictedTest.push_back(entry.second.y_pred[i]);
        }
        if (observedTest.empty()) throw std::invalid_argument("Hydro export requires " + evaluationSplit + " samples for: " + entry.first);
        populateHydroMetrics(entry.second, observedTest, predictedTest);
        populateHydroPeakMetrics(entry.second,evaluationSplit);
        if (!entry.second.physics_residual.empty()) populateHydroPhysicsResidualMetrics(entry.second);
    }
    StagedExperimentDirectory staged(std::filesystem::path(outputDirectory) / experimentId);
    const std::filesystem::path& root = staged.path();

    const auto configPath = root / "experiment_config.json";
    std::ofstream configOut(configPath);
    requireStream(configOut, configPath);
    configOut << std::setprecision(17)
              << "{\n"
              << "  \"experiment_id\": \"" << escapeJson(experimentId) << "\",\n"
              << "  \"epochs\": " << config.epochs << ",\n"
              << "  \"batch_size\": " << config.batch_size << ",\n"
              << "  \"learning_rate\": " << config.learning_rate << ",\n"
              << "  \"lambda_decay\": " << config.lambda_decay << ",\n"
              << "  \"optimizer\": \"" << escapeJson(config.optimizer) << "\",\n"
              << "  \"weight_decay\": " << config.weight_decay << ",\n"
              << "  \"momentum\": " << config.momentum << ",\n"
              << "  \"random_seed\": " << config.random_seed << ",\n"
              << "  \"train_fraction\": " << config.train_split_ratio << ",\n"
              << "  \"validation_fraction\": " << config.validation_split_ratio << ",\n"
              << "  \"test_end_fraction\": " << config.test_end_split_ratio << ",\n"
              << "  \"test_end_x\": " << config.test_end_x << ",\n"
              << "  \"train_end_x\": " << config.train_end_x << ",\n"
              << "  \"validation_end_x\": " << config.validation_end_x << ",\n"
              << "  \"pinn_initial_flow\": " << config.pinn_initial_flow << ",\n"
              << "  \"pinn_routing_lag_hours\": " << config.pinn_routing_lag_hours << ",\n"
              << "  \"pinn_flow_exponent\": " << config.pinn_flow_exponent << ",\n"
              << "  \"lstm_bias_weight\": " << config.lstm_bias_weight << ",\n"
              << "  \"shared_scale_volume_weight\": " << config.shared_scale_volume_weight << ",\n"
              << "  \"physical_error_weight\": " << config.physical_error_weight << ",\n"
              << "  \"high_flow_loss_weight\": " << config.high_flow_loss_weight << ",\n"
              << "  \"high_flow_loss_quantile\": " << config.high_flow_loss_quantile << ",\n"
              << "  \"lstm_bias_weight_adaptive\": " << (config.lstm_bias_weight_adaptive ? "true" : "false") << ",\n"
              << "  \"lstm_warm_start_checkpoint_path\": \"" << escapeJson(config.lstm_warm_start_checkpoint_path) << "\",\n"
              << "  \"lstm_dropout\": " << config.lstm_dropout << ",\n"
              << "  \"antecedent_index_halflife_hours\": " << config.antecedent_index_halflife_hours << ",\n"
              << "  \"use_mrms_spatial_cv_feature\": "
              << (config.use_mrms_spatial_cv_feature ? "true" : "false") << ",\n"
              << "  \"urban_quick_k\": " << config.urban_quick_k << ",\n"
              << "  \"urban_slow_k\": " << config.urban_slow_k << ",\n"
              << "  \"urban_detention_k\": " << config.urban_detention_k << ",\n"
              << "  \"urban_channel_k\": " << config.urban_channel_k << ",\n"
              << "  \"urban_quick_fraction\": " << config.urban_quick_fraction << ",\n"
              << "  \"urban_detention_fraction\": " << config.urban_detention_fraction << ",\n"
              << "  \"urban_runoff_coefficient\": " << config.urban_runoff_coefficient << ",\n"
              << "  \"urban_intensity_quick_strength\": " << config.urban_intensity_quick_strength << ",\n"
              << "  \"urban_intensity_reference_mm_h\": " << config.urban_intensity_reference_mm_h << ",\n"
              << "  \"multiscale_daily_history_days\": " << config.multiscale_daily_history_days << ",\n"
              << "  \"multiscale_daily_hidden_size\": " << config.multiscale_daily_hidden_size << ",\n"
              << "  \"multiscale_matched_control\": " << (config.multiscale_matched_control ? "true" : "false") << ",\n"
              << "  \"regional_training_basin_list_path\": \"" << escapeJson(config.regional_training_basin_list_path) << "\",\n"
              << "  \"regional_validation_basin_list_path\": \"" << escapeJson(config.regional_validation_basin_list_path) << "\",\n"
              << "  \"regional_per_basin_sequence_count\": " << config.regional_per_basin_sequence_count << ",\n"
              << "  \"regional_window_start\": \"" << escapeJson(config.regional_window_start) << "\",\n"
              << "  \"regional_window_end\": \"" << escapeJson(config.regional_window_end) << "\",\n"
              << "  \"shuffle_training\": " << (config.shuffle_training ? "true" : "false") << ",\n"
              << "  \"evaluate_metrics\": " << (config.evaluate_metrics ? "true" : "false") << ",\n"
              << "  \"hydrofusion_synthetic_verification\": " << (config.hydrofusion_synthetic_verification ? "true" : "false") << ",\n"
              << "  \"hydrofusion_native_manifest_path\": \"" << escapeJson(config.hydrofusion_native_manifest_path) << "\",\n"
              << "  \"hydrofusion_native_manifest_sha256\": \"" << escapeJson(config.hydrofusion_native_manifest_sha256) << "\",\n"
              << "  \"hydrofusion_objective\": \"" << escapeJson(config.hydrofusion_objective) << "\",\n"
              << "  \"hydrofusion_ffn_activation\": \"" << escapeJson(config.hydrofusion_ffn_activation) << "\",\n"
              << "  \"hydrofusion_hidden_dropout\": " << config.hydrofusion_hidden_dropout << ",\n"
              << "  \"hydrofusion_checkpoint_selection\": \"" << escapeJson(config.hydrofusion_checkpoint_selection) << "\",\n"
              << "  \"hydrofusion_context_recipe\": \"" << escapeJson(config.hydrofusion_context_recipe) << "\",\n"
              << "  \"hydrofusion_reference_recipe\": \"" << escapeJson(config.hydrofusion_reference_recipe) << "\",\n"
              << "  \"hydrofusion_development_only\": " << (config.hydrofusion_development_only ? "true" : "false") << ",\n"
              << "  \"hydrofusion_history_hours\": \"" << escapeJson(config.hydrofusion_history_hours) << "\",\n"
              << "  \"hydrofusion_preissue_rain_recipe\": \"" << escapeJson(config.hydrofusion_preissue_rain_recipe) << "\",\n"
              << "  \"hydrofusion_preissue_rain_path\": \"" << escapeJson(config.hydrofusion_preissue_rain_path) << "\",\n"
              << "  \"hydrofusion_preissue_rain_sha256\": \"" << escapeJson(config.hydrofusion_preissue_rain_sha256) << "\",\n"
              << "  \"hydrofusion_preissue_rain_provenance_sha256\": \"" << escapeJson(config.hydrofusion_preissue_rain_provenance_sha256) << "\",\n"
              << "  \"hydrofusion_target_mode\": \"" << escapeJson(config.hydrofusion_target_mode) << "\",\n"
              << "  \"normalization\": \"" << escapeJson(config.normalization) << "\",\n"
              << "  \"hidden_layers\": \"" << escapeJson(config.hidden_layers_csv) << "\",\n"
              << "  \"input_lags\": \"" << escapeJson(config.input_lags_csv) << "\",\n"
              << "  \"activation\": \"" << escapeJson(config.activation) << "\",\n"
              << "  \"use_time_lagged_ffn\": " << (config.use_time_lagged_ffn ? "true" : "false") << ",\n"
              << "  \"lstm_sequence_length\": " << config.lstm_sequence_length << ",\n"
              << "  \"physics_profile\": \"" << escapeJson(config.pinn_physics_profile) << "\",\n"
              << "  \"data_weight\": " << config.data_weight << ",\n"
              << "  \"physics_weight\": " << config.physics_weight << ",\n"
              << "  \"physics_dt\": " << config.physics_dt << ",\n"
              << "  \"forcing_gain\": " << config.forcing_gain << ",\n"
              << "  \"runoff_coeff\": " << config.runoff_coeff << ",\n"
              << "  \"storage_coeff\": " << config.storage_coeff << ",\n"
              << "  \"pinn_collocation_points\": " << config.pinn_collocation_points << ",\n"
              << "  \"use_hydro_package\": " << (config.use_hydro_package ? "true" : "false") << ",\n"
              << "  \"use_csv_data\": " << (config.use_csv_data ? "true" : "false") << ",\n"
              << "  \"csv_path\": \"" << escapeJson(config.csv_path) << "\",\n"
              << "  \"csv_x_column\": " << config.csv_x_column << ",\n"
              << "  \"csv_y_column\": " << config.csv_y_column << ",\n"
              << "  \"csv_has_header\": " << (config.csv_has_header ? "true" : "false") << ",\n"
              << "  \"synthetic_profile\": \"" << escapeJson(config.synthetic_profile) << "\",\n"
              << "  \"sample_count\": " << config.sample_count << ",\n"
              << "  \"t_start\": " << config.t_start << ",\n"
              << "  \"t_end\": " << config.t_end << ",\n"
              << "  \"synthetic_reservoir_truth_k\": " << config.synthetic_reservoir_truth_k << ",\n"
              << "  \"hydro_package_path\": \"" << escapeJson(config.hydro_package_path) << "\",\n"
              << "  \"hydro_catchment_id\": \"" << escapeJson(config.hydro_catchment_id) << "\",\n"
              << "  \"hydro_package_profile\": \"" << escapeJson(config.hydro_package_profile) << "\",\n"
              << "  \"use_hydro_forecast_feature\": " << (config.use_hydro_forecast_feature ? "true" : "false") << ",\n"
              << "  \"hydro_forecast_variable\": \"" << escapeJson(config.hydro_forecast_variable) << "\",\n"
              << "  \"hydro_forecast_lead_hours\": " << config.hydro_forecast_lead_hours << ",\n"
              << "  \"hydro_forecast_ensemble_member\": \"" << escapeJson(config.hydro_forecast_ensemble_member) << "\"\n"
              << "}\n";

    const auto environmentPath = root / "environment.json";
    std::ofstream environment(environmentPath);
    requireStream(environment, environmentPath);
    environment << "{\n"
                << "  \"compiler\": \"" << escapeJson(__VERSION__) << "\",\n"
                << "  \"cplusplus\": " << __cplusplus << ",\n"
                << "  \"build_date\": \"" << __DATE__ << "\",\n"
                << "  \"build_time\": \"" << __TIME__ << "\"\n"
                << "}\n";

    if (config.use_hydro_package && !config.hydro_package_path.empty()) {
        const auto sourceManifest = std::filesystem::path(
            resolveHydroPackageDirectory(config.hydro_package_path)) / "manifest.json";
        std::filesystem::copy_file(sourceManifest, root / "dataset_manifest.json",
                                   std::filesystem::copy_options::overwrite_existing);
        const auto provenancePath = root / "provenance.json";
        std::ofstream provenance(provenancePath);
        requireStream(provenance, provenancePath);
        provenance << "{\n"
                   << "  \"fingerprint_algorithm\": \"sha256\",\n"
                   << "  \"dataset_manifest_sha256\": \"" << sha256File(sourceManifest.string()) << "\"\n"
                   << "}\n";
    }

    const auto metricsPath = root / "metrics.csv";
    std::ofstream metrics(metricsPath);
    requireStream(metrics, metricsPath);
    metrics << "approach,success,final_loss,validation_mse,test_mse,rmse,mae,nse,kge,correlation,pbias,volume_error_percent,peak_timing_error,peak_magnitude_error_percent,high_flow_rmse,low_flow_rmse,physics_residual_mean,physics_residual_rmse,cumulative_physics_residual,physics_loss\n";
    metrics << std::setprecision(17);
    for (const auto& entry : exportResults) {
        const auto& r = entry.second;
        metrics << entry.first << ',' << (r.success ? 1 : 0) << ',' << r.final_loss << ',' << r.validation_mse << ','
                << r.mse << ',' << r.rmse << ',' << r.mae << ',' << r.nse << ',' << r.kge << ',' << r.correlation << ','
                << r.pbias << ',' << r.volume_error_percent << ',' << r.peak_timing_error << ','
                << r.peak_magnitude_error_percent << ',' << r.high_flow_rmse << ',' << r.low_flow_rmse << ','
                << r.physics_residual_mean << ',' << r.physics_residual_rmse << ','
                << r.cumulative_physics_residual << ',' << r.physics_loss << '\n';
    }

    const auto modelsDirectory = root / "models";
    std::filesystem::create_directories(modelsDirectory);
    const auto modelManifestPath = root / "models.csv";
    std::ofstream modelManifest(modelManifestPath);
    requireStream(modelManifest, modelManifestPath);
    modelManifest << "approach,file,format,size_bytes,sha256\n";
    for (const auto& entry : exportResults) {
        if (entry.second.model_checkpoint.empty()) continue;
        const std::string filename = safeFileStem(entry.first) + ".pt";
        const auto modelPath = modelsDirectory / filename;
        std::ofstream modelFile(modelPath, std::ios::binary);
        requireStream(modelFile, modelPath);
        modelFile.write(reinterpret_cast<const char*>(entry.second.model_checkpoint.data()),
                        static_cast<std::streamsize>(entry.second.model_checkpoint.size()));
        finalizeStream(modelFile, modelPath);
        modelManifest << entry.first << ",models/" << filename << ',' << entry.second.model_checkpoint_format << ','
                      << entry.second.model_checkpoint.size() << ',' << sha256File(modelPath.string()) << '\n';
    }

    const auto scalersPath = root / "scalers.csv";
    std::ofstream scalers(scalersPath);
    requireStream(scalers, scalersPath);
    scalers << "approach,kind,index,method,shape,offset,scale\n" << std::setprecision(17);
    for (const auto& entry : exportResults) {
        const auto writeState = [&](const char* kind, const HydroScalerState& state) {
            for (std::size_t i = 0; i < state.offset.size(); ++i) {
                scalers << entry.first << ',' << kind << ',' << i << ',' << state.method << ",\"";
                for (std::size_t dimension = 0; dimension < state.shape.size(); ++dimension) {
                    if (dimension) scalers << ';';
                    scalers << state.shape[dimension];
                }
                scalers << "\"," << state.offset[i] << ',' << state.scale.at(i) << '\n';
            }
        };
        writeState("input", entry.second.input_scaler);
        writeState("target", entry.second.target_scaler);
    }

    const auto physicsPath = root / "physics_residuals.csv";
    std::ofstream physics(physicsPath);
    requireStream(physics, physicsPath);
    physics << "approach,index,split,x,physics_residual\n" << std::setprecision(17);
    for (const auto& entry : exportResults) {
        const auto& r = entry.second;
        const size_t n = std::min(r.x.size(), r.physics_residual.size());
        for (size_t i = 0; i < n; ++i) {
            const std::string split = i < r.split.size() ? r.split[i] : "unknown";
            physics << entry.first << ',' << i << ',' << split << ',' << r.x[i] << ',' << r.physics_residual[i] << '\n';
        }
    }

    const auto predictionsPath = root / "predictions.csv";
    std::ofstream predictions(predictionsPath);
    requireStream(predictions, predictionsPath);
    predictions << "approach,index,split,x,observed,predicted,residual\n" << std::setprecision(17);
    for (const auto& entry : exportResults) {
        const auto& r = entry.second;
        const size_t n = std::min(r.x.size(), std::min(r.y_true.size(), r.y_pred.size()));
        for (size_t i = 0; i < n; ++i) {
            const std::string split = i < r.split.size() ? r.split[i] : "unknown";
            predictions << entry.first << ',' << i << ',' << split << ',' << r.x[i] << ',' << r.y_true[i] << ',' << r.y_pred[i]
                        << ',' << (r.y_pred[i] - r.y_true[i]) << '\n';
        }
    }

    const auto historyPath = root / "training_history.csv";
    std::ofstream history(historyPath);
    requireStream(history, historyPath);
    history << "approach,epoch,training_loss,validation_loss,selected_checkpoint\n" << std::setprecision(17);
    for (const auto& entry : exportResults) {
        for (size_t epoch = 0; epoch < entry.second.training_loss_history.size(); ++epoch) {
            const double validationLoss = epoch < entry.second.validation_loss_history.size()
                ? entry.second.validation_loss_history[epoch] : std::numeric_limits<double>::quiet_NaN();
            history << entry.first << ',' << (epoch + 1) << ',' << entry.second.training_loss_history[epoch] << ','
                    << validationLoss << ',' << (entry.second.best_epoch == static_cast<int>(epoch + 1) ? 1 : 0) << '\n';
        }
    }
    finalizeStream(configOut, configPath);
    finalizeStream(environment, environmentPath);
    finalizeStream(metrics, metricsPath);
    finalizeStream(modelManifest, modelManifestPath);
    finalizeStream(scalers, scalersPath);
    finalizeStream(physics, physicsPath);
    finalizeStream(predictions, predictionsPath);
    finalizeStream(history, historyPath);

    std::vector<std::filesystem::path> artifactPaths;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        if (entry.is_regular_file()) artifactPaths.push_back(entry.path());
    }
    std::sort(artifactPaths.begin(), artifactPaths.end(), [&](const auto& left, const auto& right) {
        return std::filesystem::relative(left, root).generic_string() <
               std::filesystem::relative(right, root).generic_string();
    });
    const auto bundleManifestPath = root / "artifact_manifest.csv";
    std::ofstream bundleManifest(bundleManifestPath);
    requireStream(bundleManifest, bundleManifestPath);
    bundleManifest << "artifact_schema_version,1\n"
                   << "file,size_bytes,sha256\n";
    for (const auto& path : artifactPaths) {
        bundleManifest << std::filesystem::relative(path, root).generic_string() << ','
                       << std::filesystem::file_size(path) << ',' << sha256File(path.string()) << '\n';
    }
    finalizeStream(bundleManifest, bundleManifestPath);
    staged.commit();
}
