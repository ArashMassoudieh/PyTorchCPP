#pragma once
// Hourly-forecast vs daily-simulation mode selection: automatic recommendation plus a user override that always wins.
// Evidence (HydroPINN development, Checkpoints 163-165): hourly one-step forecasts are information-limited (~0.60-0.63 NSE even with
// accurate rain), the rain-driven daily model reaches ~0.82-0.83 NSE but cannot hold |PBIAS|<=2 over multi-year windows.
#include <optional>
#include <stdexcept>
#include <string>
namespace hydro_mode {
enum class PredictionMode{HourlyForecast,DailySimulation};
struct ModeInputs{
    double requiredResolutionHours=1.;   // finest time step the user needs predicted
    bool liveObservedDischarge=false;    // is the latest observed flow available at issue time?
    std::optional<PredictionMode> userOverride;
};
struct ModeDecision{PredictionMode mode;bool overridden=false;std::string reason;std::string warning;};
inline const char* modeName(PredictionMode m){return m==PredictionMode::HourlyForecast?"hourly_forecast":"daily_simulation";}
inline ModeDecision selectMode(const ModeInputs& in){
    if(!(in.requiredResolutionHours>0)||in.requiredResolutionHours>24*366)throw std::invalid_argument("requiredResolutionHours out of range");
    ModeDecision d;
    const bool hourlyWanted=in.requiredResolutionHours<24;
    if(hourlyWanted&&in.liveObservedDischarge){d.mode=PredictionMode::HourlyForecast;d.reason="Sub-daily resolution requested and live observed discharge is available.";}
    else if(hourlyWanted){d.mode=PredictionMode::DailySimulation;d.reason="Sub-daily resolution requested but no live observed discharge: the hourly forecast needs the latest flow as input, so only daily simulation is supported.";}
    else{d.mode=PredictionMode::DailySimulation;d.reason="Daily or coarser resolution requested.";}
    if(in.userOverride){
        d.overridden=*in.userOverride!=d.mode;d.mode=*in.userOverride;d.reason=d.overridden?"User override ("+d.reason+" Automatic choice was different.)":"User choice matches the automatic recommendation. "+d.reason;
        if(d.mode==PredictionMode::HourlyForecast&&!in.liveObservedDischarge)d.warning="Hourly forecast selected without live observed discharge; it cannot be run until a recent observed flow is supplied.";
        if(d.mode==PredictionMode::DailySimulation&&hourlyWanted)d.warning="Daily simulation cannot resolve sub-daily detail; results are daily means.";
    }
    return d;
}
}
