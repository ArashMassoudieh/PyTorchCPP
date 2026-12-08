#pragma once
// Friendly check of an hourly data package folder (GIStoOHQ HydroPINNExport) before anything is run. It reuses the package loader, so it accepts exactly what the app would accept,
// and turns the loader's technical error into a plain-language problem plus what to do. Read-only; nothing is written.
#include "../dataset/gistohq_package_adapter.h"
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
namespace hydro_hourly {
struct PackageCheck{bool ok=false;std::vector<std::string> problems,notices;std::size_t hours=0,usableHours=0;std::string first,last,technical;};
inline std::string utcDate(std::int64_t s){const std::time_t t=static_cast<std::time_t>(s);std::tm tm{};gmtime_r(&t,&tm);char b[32];std::strftime(b,sizeof b,"%Y-%m-%d %H:%M UTC",&tm);return b;}
inline bool has(const std::string& s,const char* k){return s.find(k)!=std::string::npos;}
// Plain-language version of a loader error. The raw text stays available in PackageCheck::technical.
inline std::string friendlyReason(const std::string& e){
    if(has(e,"does not exist"))return "That folder does not exist. Choose the exported package folder (the one that contains manifest.json).";
    if(has(e,"missing manifest.json")||has(e,"missing required")||has(e,"missing positive"))return "The package description (manifest.json) is missing or incomplete: "+e+" Re-export the package from GIStoOHQ.";
    if(has(e,"invalid UTC study bound"))return "The study start or end time in manifest.json is not a valid UTC date-time: "+e;
    if(has(e,"not a GIStoOHQ HydroPINNExport")||has(e,"Unsupported GIStoOHQ HydroPINNExport"))return "This folder is not a package this version of HydroPINN can read: "+e;
    if(has(e,"missing observations")||has(e,"no temporal CSV"))return "The package has no data files: "+e+" The folder should contain an 'observations' folder with the hourly data.";
    if(has(e,"weather-only"))return "This package has no observed streamflow, so it cannot be used to learn from or to check a forecast.";
    if(has(e,"unsupported unit")||has(e,"variables.json"))return "A variable is described in a unit this version does not support: "+e+" Re-export the package with the standard units.";
    return "The package could not be read: "+e;
}
inline PackageCheck checkHourlyPackage(const std::string& dir){
    PackageCheck c;namespace fs=std::filesystem;std::error_code ec;
    if(!fs::exists(dir,ec)){c.problems.push_back(friendlyReason("GIStoOHQ package directory does not exist: "+dir));return c;}
    if(!fs::is_directory(dir,ec)){c.problems.push_back("That is a file, not a folder. Choose the package folder (the one that contains manifest.json).");return c;}
    if(!fs::exists(fs::path(dir)/"manifest.json",ec)){c.problems.push_back("This folder has no manifest.json. Choose the exported package folder itself, not a folder inside it or above it.");return c;}
    try{
        const auto p=prepareGisToOhqPackage(dir,true);c.hours=p.hourly_rows.size();c.usableHours=p.model_rows.size();
        if(c.usableHours==0){c.problems.push_back("The package was read but no hour has all the data needed (rain, weather and observed flow). Check that the data files cover the study period.");return c;}
        c.first=utcDate(p.model_rows.front().epoch_seconds);c.last=utcDate(p.model_rows.back().epoch_seconds);
        if(c.usableHours<8760)c.notices.push_back("Only "+std::to_string(c.usableHours)+" usable hours (less than one year). Results from so little data are unreliable.");
        if(c.usableHours*2<c.hours)c.notices.push_back("Fewer than half of the hours ("+std::to_string(c.usableHours)+" of "+std::to_string(c.hours)+") have all the data needed; the rest will be skipped.");
        c.ok=true;
    }catch(const std::exception& e){c.technical=e.what();c.problems.push_back(friendlyReason(e.what()));}
    return c;
}
}
