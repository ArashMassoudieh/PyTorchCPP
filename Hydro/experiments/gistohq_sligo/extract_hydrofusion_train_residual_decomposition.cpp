// Task 3 (CLAUDE_HYBRID_FAILURE_DIAGNOSIS_TASKS_20261125.md): TRAIN-split
// companion to extract_hydrofusion_residual_decomposition.cpp
// (audits/hydrofusion_residual_decomposition_20261124/). That tool evaluates
// the VALIDATION split only; this one evaluates the TRAIN split through the
// SAME real, loaded checkpoint (native identity checks first, no refitting,
// no new training) to produce the actual checkpoint TRAIN error -- not the
// online minibatch training_loss column in training_history.csv, which is
// averaged over shuffled minibatches during training with weights that kept
// changing, and is explicitly NOT the same thing as "this frozen checkpoint's
// error on its own TRAIN rows."
//
// Same CSV schema as the validation tool (target_x,observed,reference,
// predicted,learned_log_delta,required_log_delta,physical_correction,
// required_physical_correction,clipped) so the existing SSE-decomposition
// arithmetic/identity logic can be reused unmodified.
#include "../../evaluation/hydrofusion_forecast_inference.h"
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_gradient_check.h"
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
    try {
        using namespace hydrofusion;
        if (argc != 3) throw std::invalid_argument("Pass managed bundle and NEW train-output CSV path.");
        const std::string directory = argv[1];
        if (std::filesystem::exists(argv[2])) throw std::invalid_argument("Refusing existing train output.");
        torch::set_num_threads(2);

        auto artifacts = HydroArtifactLoader().loadForInference(directory);
        if (artifacts.models.size() != 1) throw std::runtime_error("One forecast model required.");
        const auto approach = artifacts.models.begin()->first;
        if (!isExtendedForecast(approach)) throw std::runtime_error("Unsupported forecast family.");
        HydroFusionForecastInference predictor(artifacts, directory, approach);
        const auto& c = artifacts.experiment.config;

        const auto rows = loadPreparedNativePackage(
            (std::filesystem::path(directory) / "native_input_manifest.json").string(),
            c.hydrofusion_native_manifest_sha256,
            c.hydrofusion_development_only ? c.validation_end_x : kSealStartX - 1);
        const auto rain = loadBoundPreissueRain(c, std::filesystem::path(directory) / "preissue_rain.csv");
        const auto targetMask = rainEligibleTargets(c, rain);
        auto data = prepareHydroFusionSequenceData(rows, forecastTargetMode(c),
                                                     {c.train_end_x, c.validation_end_x, c.test_end_x},
                                                     c.lstm_sequence_length, c.hydrofusion_development_only,
                                                     forecastRecipeV5(c) ? &targetMask : nullptr);

        std::map<int64_t, CausalPhysicalOriginContext> contexts;
        if (forecastRecipeV4(c) || forecastRecipeV5(c)) {
            contexts = forecastRecipeV5(c) ? preissueRainContexts(rows, forecastPhysics(c), rain, rainHold(c))
                                            : causalPhysicalOriginContexts(rows, forecastPhysics(c));
            addForecastContext(data.train, contexts, c, data.qRef);
        }
        if (forecastRecipeV5(c)) addPreissueRainChannel(data.train, c, rain);

        auto metadata = reloadHydroFusionMetadata((std::filesystem::path(directory) / "hydrofusion_metadata.txt").string());
        const bool physicalOnly = approach == "pinn_causal_forecast";
        if ((physicalOnly ? 1.0 : data.qRef) != metadata.qRef)
            throw std::runtime_error("Training-only q_ref identity mismatch.");

        const auto& model = artifacts.models.at(approach);
        std::string raw(model.bytes.begin(), model.bytes.end());
        std::istringstream bytes(raw);
        torch::serialize::InputArchive archive, weights;
        archive.load_from(bytes);
        ForecastNet net{nullptr};
        if (!physicalOnly) {
            archive.read("weights", weights);
            net = ForecastNet(isRecurrentForecast(approach), forecastHidden(c), c.hydrofusion_ffn_activation == "silu",
                               forecastChannels(c), parseForecastHistory(c.hydrofusion_history_hours, c.lstm_sequence_length));
            net->load(weights);
            net->eval();
        }
        TensorScaler xs, ys;
        if (!physicalOnly) {
            xs.importState(artifacts.scalers.at(approach).input);
            ys.importState(artifacts.scalers.at(approach).target);
        }
        std::map<int64_t, double> physics;
        if (isPhysicalForecast(approach)) {
            physics = forecastPhysicalSeries(rows, c);
            if (forecastRecipeV5(c)) {
                physics.clear();
                for (const auto& row : contexts) physics.emplace(row.first, row.second.next_hour_mean);
            }
        }

        // Same archive-integrity-is-not-enough check as the validation tool:
        // recompute scaler/flow-scale statistics from TRAIN-eligible tensors
        // and require an exact match before trusting the loaded checkpoint.
        if (!physicalOnly) {
            TensorScaler expectedX, expectedY;
            expectedX.fit(data.train.x, "standardize");
            const auto reference = selectedForecastReference(data.train, rows, contexts, physics, c, approach, rain,data.qRef);
            expectedY.fit(forecastTargets(data.train, forecastTargetMode(c), metadata.qRef, reference), "standardize");
            auto same = [](const HydroScalerState& a, const HydroScalerState& b) {
                return a.method == b.method && a.shape == b.shape && a.offset == b.offset && a.scale == b.scale;
            };
            if (!same(expectedX.exportState(), artifacts.scalers.at(approach).input) ||
                !same(expectedY.exportState(), artifacts.scalers.at(approach).target))
                throw std::runtime_error("Archived scalers differ from training-only eligible support.");
            if (c.hydrofusion_objective == "log_flow_mse_v2") {
                torch::Tensor scale;
                archive.read("training_flow_scale", scale);
                if (scale.scalar_type() != torch::kFloat64 || scale.numel() != 1 ||
                    scale.item<double>() != forecastFlowScale(data.train, {c.train_end_x, c.validation_end_x, c.test_end_x},
                                                                c.lstm_sequence_length))
                    throw std::runtime_error("Archived flow scale differs from training-only eligible support.");
            }
        }

        if (physicalOnly || forecastTargetMode(c) != TargetMode::LogResidual || !isPhysicalForecast(approach))
            throw std::invalid_argument("Neural log-residual physical forecast required");

        torch::Tensor reference, latent;
        std::vector<double> predictions;
        size_t apiChecks = 0;
        double maxApiAbs = 0;
        {
            // Scoped so the gradient check below (which needs a real graph)
            // is NOT run under this guard.
            torch::NoGradGuard guard;
            reference = (selectedForecastReference(data.train, rows, contexts, physics, c, approach, rain,data.qRef))
                            .contiguous();
            latent = ys.inverseTransform(net->forward(xs.transform(data.train.x))).to(torch::kFloat64).contiguous();
            predictions = forecastReconstruct(forecastTargetMode(c), latent, reference, metadata.qRef);

            // Fresh-process target-free API cross-check on a bounded sample
            // of TRAIN rows, same discipline as the validation tool (not
            // every row -- the batch-vs-API parity property doesn't need
            // re-proving per row once established for validation rows too).
            for (size_t i = 0; i < predictions.size(); ++i) {
                if (!(i == 0 || i + 1 == predictions.size() || i % std::max<size_t>(1, predictions.size() / 10) == 0)) continue;
                std::vector<HourlyRow> prefix;
                for (const auto& row : rows)
                    if (row.x <= data.train.originX[i]) prefix.push_back(row);
                const double actual = predictor.predictAt(prefix, data.train.originX[i]);
                const double error = std::abs(actual - predictions[i]);
                if (!std::isfinite(actual) || error > 1e-5 + 1e-5 * std::abs(predictions[i]))
                    throw std::runtime_error("Production target-free inference mismatch on TRAIN row.");
                maxApiAbs = std::max(maxApiAbs, error);
                ++apiChecks;
            }
        }

        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("Cannot create train-output CSV.");
        output << "target_x,observed,reference,predicted,learned_log_delta,required_log_delta,physical_correction,"
                  "required_physical_correction,clipped\n"
               << std::setprecision(17);
        const auto refData = reference.data_ptr<double>();
        const auto latentData = latent.data_ptr<double>();
        for (size_t i = 0; i < predictions.size(); ++i) {
            const double y = data.train.observedTargetQ[i], r = refData[i], d = latentData[i];
            const double required = std::log1p(y / metadata.qRef) - std::log1p(r / metadata.qRef);
            const double z = std::log1p(r / metadata.qRef) + d;
            const double reconstructed = std::max(0., metadata.qRef * std::expm1(z));
            if (!std::isfinite(reconstructed) || std::abs(reconstructed - predictions[i]) > 1e-10)
                throw std::runtime_error("Residual decomposition parity");
            output << data.train.targetX[i] << ',' << y << ',' << r << ',' << predictions[i] << ',' << d << ','
                   << required << ',' << predictions[i] - r << ',' << y - r << ',' << (z < 0 ? 1 : 0) << '\n';
        }
        output.close();
        if (!output) throw std::runtime_error("Train CSV write failed.");

        // Gradient check at the frozen checkpoint, TRAIN observations only,
        // no optimizer step -- confirms the saved weights sit at a point with
        // real, finite, nonzero gradients (not a degenerate/corrupted state),
        // distinct from the training_loss curve's online minibatch average.
        // Uses the REAL forecastObjective (not a bare MSE stand-in), so this
        // is the actual training loss function, including the flow-aware
        // term when hydrofusion_objective=="log_flow_mse_v2".
        net->train();  // enable grad graph construction; weights are not modified (no optimizer.step() below)
        torch::Tensor scaledX = xs.transform(data.train.x);
        torch::Tensor targetScaled = ys.transform(forecastTargets(data.train, forecastTargetMode(c), metadata.qRef, reference));
        torch::Tensor predScaled = net->forward(scaledX);
        const double trainingScale = c.hydrofusion_objective == "log_flow_mse_v2"
                                          ? forecastFlowScale(data.train, {c.train_end_x, c.validation_end_x, c.test_end_x},
                                                               c.lstm_sequence_length)
                                          : 1.0;
        torch::Tensor observedTensor = torch::tensor(data.train.observedTargetQ, torch::kFloat64).reshape({-1, 1});
        torch::Tensor loss = forecastObjective(c, predScaled, targetScaled, ys, reference.reshape({-1, 1}),
                                                 observedTensor, metadata.qRef, trainingScale);
        for (auto& p : net->parameters())
            if (p.grad().defined()) p.grad().zero_();
        loss.backward();
        double gradNormSq = 0;
        int gradTensors = 0;
        bool anyGradNonFinite = false;
        for (const auto& p : net->parameters()) {
            if (!p.grad().defined()) continue;
            ++gradTensors;
            const double n = p.grad().norm().item<double>();
            if (!std::isfinite(n)) anyGradNonFinite = true;
            gradNormSq += n * n;
        }
        // Gate logic lives in hydrofusion_gradient_check.h so its failure
        // paths can be exercised directly by
        // test_hydrofusion_gradient_check.cpp -- a clean run here only
        // proves the gate stayed silent, not that it would catch a real
        // failure (e.g. all-zero gradients still pass a bare
        // gradTensors>0/per-tensor-finite check).
        validateGradientCheck(gradTensors, gradNormSq, loss.item<double>(), anyGradNonFinite);
        net->eval();

        // Label matches the config: for log_flow_mse_v2 bundles this is the
        // 50:50 log-space/flow-space mix forecastObjective actually computes,
        // not a plain MSE -- calling it "train_mse" would misstate what the
        // number is for every bundle in this investigation (all four use
        // log_flow_mse_v2).
        std::cout << std::setprecision(17) << "PASS all_train_rows=" << predictions.size()
                  << " production_target_free_checks=" << apiChecks << " max_api_abs=" << maxApiAbs
                  << " frozen_checkpoint_train_objective[" << c.hydrofusion_objective << "]=" << loss.item<double>()
                  << " grad_tensors=" << gradTensors << " grad_norm=" << std::sqrt(gradNormSq)
                  << " q_ref=" << metadata.qRef << '\n';
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
