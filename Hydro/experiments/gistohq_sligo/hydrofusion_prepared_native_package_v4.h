#pragma once
// Forecast v12 dual-stream package: a small pinned v4 manifest naming two EXISTING, individually verified
// prepared packages (main = radar-matched v3, background = corrected-gauge AORC v2) by sha256. Each stream is
// loaded by the unchanged loadPreparedNativePackage; this layer only checks alignment and merges the background
// precipitation/validity into the main rows. No existing loader or schema is modified.
#include "hydrofusion_prepared_native_package.h"
#include "hydrofusion_feature_builder.h"

namespace hydrofusion {
inline bool preparedNativeManifestIsDualStream(const std::string& path){
    std::ifstream f(path,std::ios::binary);if(!f)return false;
    std::string bytes((std::istreambuf_iterator<char>(f)),{});
    QJsonParseError error;auto document=QJsonDocument::fromJson(QByteArray::fromStdString(bytes),&error);
    return error.error==QJsonParseError::NoError&&document.isObject()&&document.object()["schema"].toString()=="HydroFusionPreparedNative-v4";
}
inline std::vector<HourlyRow> loadPreparedNativeDualStream(const std::string& path,const std::string& digest,int64_t maximumTargetX){
    if(digest.size()!=64||sha256File(path)!=digest)throw std::invalid_argument("Native v4 manifest hash mismatch.");
    std::ifstream f(path,std::ios::binary);std::string bytes((std::istreambuf_iterator<char>(f)),{});
    QJsonParseError error;auto document=QJsonDocument::fromJson(QByteArray::fromStdString(bytes),&error);
    if(error.error!=QJsonParseError::NoError||!document.isObject())throw std::invalid_argument("Malformed native v4 manifest.");
    const auto m=document.object();
    if(m["schema"].toString()!="HydroFusionPreparedNative-v4"||m["execution_scope"].toString()!="train_validation_only")
        throw std::invalid_argument("Unsupported native v4 manifest semantics.");
    const auto components=m["components"].toObject();
    auto component=[&](const char* name,const char* expectedPath){
        const auto c=components[name].toObject();
        if(c["manifest"].toString()!=expectedPath||c["sha256"].toString().size()!=64)throw std::invalid_argument("Native v4 component declaration invalid.");
        return std::make_pair(std::filesystem::path(path).parent_path()/expectedPath,c["sha256"].toString().toStdString());
    };
    const auto main=component("main","main/native_input_manifest.json"),background=component("background","background/native_input_manifest.json");
    const auto stream=m["background_stream"].toObject();
    if(stream["product"].toString()!="AORC_hourly"||stream["delay_hours"].toInt(-1)!=24||stream["pet_identical_to_main"].toBool()!=true)
        throw std::invalid_argument("Native v4 background stream contract invalid.");
    auto rows=loadPreparedNativePackage(main.first.string(),main.second,maximumTargetX);
    auto bg=loadPreparedNativePackage(background.first.string(),background.second,maximumTargetX);
    if(rows.size()!=bg.size()||rows.empty()||static_cast<int64_t>(rows.size())!=m["row_count"].toInt(-1))throw std::invalid_argument("Native v4 stream size mismatch.");
    for(size_t i=0;i<rows.size();++i){
        if(rows[i].x!=bg[i].x)throw std::invalid_argument("Native v4 stream x alignment mismatch.");
        const bool bothInvalidPet=!rows[i].all_forcings_valid&&!bg[i].all_forcings_valid;
        if(rows[i].pet_mm_per_hour!=bg[i].pet_mm_per_hour&&!bothInvalidPet)throw std::invalid_argument("Native v4 PET streams differ.");
        if(bg[i].rainfall_valid_end_x!=static_cast<int64_t>(rows[i].x)-24)throw std::invalid_argument("Native v4 background clock mismatch.");
        rows[i].background_precipitation_mm_per_hour=bg[i].precipitation_mm_per_hour;
        rows[i].background_forcings_valid=bg[i].all_forcings_valid;
        rows[i].background_rainfall_valid_end_x=bg[i].rainfall_valid_end_x;
    }
    return rows;
}
// Dispatching loader used by the forecast wrapper: v1/v2/v3 packages behave exactly as before.
inline std::vector<HourlyRow> loadPreparedNativeForForecast(const std::string& path,const std::string& digest,int64_t maximumTargetX,bool requireBackground){
    if(preparedNativeManifestIsDualStream(path))return loadPreparedNativeDualStream(path,digest,maximumTargetX);
    if(requireBackground)throw std::invalid_argument("Soil-feature recipe requires a native v4 dual-stream manifest.");
    return loadPreparedNativePackage(path,digest,maximumTargetX);
}
} // namespace hydrofusion
