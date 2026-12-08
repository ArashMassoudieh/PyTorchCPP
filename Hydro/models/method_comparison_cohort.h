#pragma once
// A comparison is meaningful only for one dataset, scoring support, split and training period.
// Legacy metrics-only folders remain readable as files, but cannot establish a winner.
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QSet>
#include <cmath>
#include <vector>
namespace hydro_methods {
struct CohortEvidence {bool ok=false;QString key,recipe,reason,approach;int seed=0;double nse=NAN,r2=NAN,pbias=NAN;};
inline QByteArray comparisonFileHash(const QString& path){QFile f(path);if(!f.open(QIODevice::ReadOnly))return {};QCryptographicHash hash(QCryptographicHash::Sha256);if(!hash.addData(&f))return {};return hash.result().toHex();}
inline CohortEvidence comparisonEvidence(const QString& dir){
    CohortEvidence r;QDir root(dir);QFile config(root.filePath("experiment_config.json"));
    if(!config.open(QIODevice::ReadOnly)){r.reason="Missing experiment_config.json; metrics alone do not identify comparable experiments.";return r;}
    QJsonParseError err;auto doc=QJsonDocument::fromJson(config.readAll(),&err);
    if(err.error!=QJsonParseError::NoError||!doc.isObject()){r.reason="Invalid experiment configuration.";return r;}auto obj=doc.object();
    for(const auto& key:{"random_seed","train_end_x","validation_end_x","test_end_x"}){
        auto v=obj.value(key);if(!v.isDouble()||!std::isfinite(v.toDouble())||v.toDouble()<0||std::floor(v.toDouble())!=v.toDouble()||v.toDouble()>2147483647.){r.reason="Missing or invalid split/seed identity.";return r;}}
    r.seed=obj.value("random_seed").toInt();QJsonObject identity;
    for(const auto& key:{"train_end_x","validation_end_x","test_end_x","hydrofusion_target_mode","hydrofusion_preissue_rain_recipe"}){
        if(!obj.contains(key)){r.reason="Missing forecast recipe identity.";return r;}identity[key]=obj[key];}
    const auto manifest=comparisonFileHash(root.filePath("native_input_manifest.json"));const auto rain=comparisonFileHash(root.filePath("preissue_rain.csv"));
    if(manifest.isEmpty()||rain.isEmpty()){r.reason="Missing dataset/rain provenance; comparison is unverified.";return r;}
    identity["native_manifest_sha256"]=QString::fromLatin1(manifest);identity["rain_sha256"]=QString::fromLatin1(rain);
    QFile f(root.filePath("predictions.csv"));if(!f.open(QIODevice::ReadOnly)){r.reason="Missing predictions.csv for matched-support verification.";return r;}
    const auto head=QString::fromUtf8(f.readLine()).trimmed().split(',');const int ix=head.indexOf("x"),io=head.indexOf("observed"),is=head.indexOf("split"),ip=head.indexOf("predicted"),ia=head.indexOf("approach");
    if(ix<0||io<0||is<0||ip<0||ia<0){r.reason="Prediction support is not identifiable.";return r;}QMap<qint64,QByteArray> support;std::vector<double> obs,pred;
    while(!f.atEnd()){
        const auto fields=QString::fromUtf8(f.readLine()).trimmed().split(',');if(fields.size()<=qMax(qMax(ix,io),qMax(is,qMax(ip,ia)))){r.reason="Malformed prediction support.";return r;}
        bool ok=false;const qint64 x=fields[ix].toLongLong(&ok);
        // Identity gate precedes reading an observation value.
        if(!ok||x<=0||x>=77016||support.contains(x)){r.reason="Duplicate or excluded prediction identity.";return r;}
        const double observed=fields[io].toDouble(&ok);if(!ok||!std::isfinite(observed)||observed<0){r.reason="Invalid observed value in prediction support.";return r;}
        if(fields[is]!="validation"&&fields[is]!="test"){r.reason="Only explicitly labelled evaluation predictions can be compared.";return r;}
        const double predicted=fields[ip].toDouble(&ok);if(!ok||!std::isfinite(predicted)||predicted<0){r.reason="Invalid prediction value.";return r;}
        if(!r.approach.isEmpty()&&r.approach!=fields[ia]){r.reason="Mixed method identities in predictions.";return r;}r.approach=fields[ia];obs.push_back(observed);pred.push_back(predicted);
        support[x]=QByteArray::number(x)+","+fields[is].toUtf8()+","+QByteArray::number(observed,'g',17)+"\n";
    }
    if(support.isEmpty()){r.reason="No evaluation support.";return r;}QCryptographicHash supportHash(QCryptographicHash::Sha256);for(const auto& v:support)supportHash.addData(v);
    double so=0,sp=0;for(size_t i=0;i<obs.size();++i){so+=obs[i];sp+=pred[i];}const double mo=so/obs.size(),mp=sp/obs.size();double sse=0,sst=0,spp=0,cov=0;
    for(size_t i=0;i<obs.size();++i){const double a=obs[i]-mo,b=pred[i]-mp;sse+=(obs[i]-pred[i])*(obs[i]-pred[i]);sst+=a*a;spp+=b*b;cov+=a*b;}
    if(sst<=0||so<=0){r.reason="Evaluation observations have no usable variation/volume.";return r;}
    r.nse=1-sse/sst;r.r2=spp>0?cov*cov/(sst*spp):NAN;r.pbias=100*(sp-so)/so;
    if(!std::isfinite(r.nse)||!std::isfinite(r.pbias)){r.reason="Nonfinite recomputed evaluation metrics.";return r;}
    identity["support_sha256"]=QString::fromLatin1(supportHash.result().toHex());
    r.key=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(identity).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());
    obj.remove("random_seed");obj.remove("experiment_id");
    r.recipe=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(obj).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());r.ok=true;return r;
}
}
