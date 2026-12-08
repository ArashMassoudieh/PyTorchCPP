// Synthetic evidence fixtures: no research predictions or training.
#include "../method_results_dialog.h"
#include <QApplication>
#include <QFile>
#include <QDir>
#include <QLabel>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QJsonDocument>
#include <QJsonObject>
#include <iostream>
static int checks=0;
static void require(bool ok){++checks;if(!ok)throw std::runtime_error("comparison assertion "+std::to_string(checks));}
static void put(const QString&p,const QByteArray&s){QFile f(p);if(!f.open(QIODevice::WriteOnly))throw std::runtime_error("fixture write");f.write(s);}
static void fixture(const QString& path,const QString& method,int seed=42,int shift=0,int trainEnd=100,const QByteArray& pbias="0"){
 QDir().mkpath(path);QJsonObject c{{"random_seed",seed},{"experiment_id",method+QString::number(seed)},{"train_end_x",trainEnd},{"validation_end_x",1000},{"test_end_x",1001},{"hydrofusion_target_mode","log_residual"},{"hydrofusion_objective","shared_log_flow_mse_v3"},{"hydrofusion_preissue_rain_recipe","rate_hold_v1"}};
 put(path+"/experiment_config.json",QJsonDocument(c).toJson());put(path+"/native_input_manifest.json","{\"dataset\":\"synthetic-only\"}");put(path+"/preissue_rain.csv","synthetic-rain\n");
 put(path+"/predictions.csv","approach,split,x,observed,predicted\n"+method.toUtf8()+",validation,"+QByteArray::number(101+shift)+",1,1.1\n"+method.toUtf8()+",validation,"+QByteArray::number(102+shift)+",2,1.9\n");
 put(path+"/metrics.csv","approach,success,nse,correlation,pbias\n"+method.toUtf8()+",1,0.96,1,"+pbias+"\n");
}
int main(int argc,char**argv){QApplication app(argc,argv);try{QTemporaryDir dir;require(dir.isValid());auto root=dir.path();
 auto blocked=[&](const QString&p){MethodResultsDialog d;d.loadFolder(p);require(d.findChild<QTableWidget*>("MethodTable")->rowCount()==0);require(d.findChild<QLabel*>("HeadlineLabel")->text().contains("no winner"));};
 fixture(root+"/good/plain","ffn_causal_forecast");fixture(root+"/good/hybrid","ffn_physical_forecast");
 {MethodResultsDialog d;d.loadFolder(root+"/good");require(d.findChild<QTableWidget*>("MethodTable")->rowCount()==2);require(d.findChild<QLabel*>("HybridLabel")->text().contains("of 1 pairs"));}
 fixture(root+"/support/plain","ffn_causal_forecast");fixture(root+"/support/hybrid","ffn_physical_forecast",42,1);blocked(root+"/support");
 fixture(root+"/train/plain","ffn_causal_forecast");fixture(root+"/train/hybrid","ffn_physical_forecast",42,0,90);blocked(root+"/train");
 fixture(root+"/seeds/plain","ffn_causal_forecast");fixture(root+"/seeds/hybrid","ffn_physical_forecast",43);blocked(root+"/seeds");
 fixture(root+"/duplicates/a","ffn_causal_forecast");fixture(root+"/duplicates/b","ffn_causal_forecast");blocked(root+"/duplicates");
 fixture(root+"/badpb/a","ffn_causal_forecast",42,0,100,"junk");blocked(root+"/badpb");
 fixture(root+"/badr/a","ffn_causal_forecast");put(root+"/badr/a/metrics.csv","approach,success,nse,correlation,pbias\nffn_causal_forecast,1,0.96,junk,0\n");blocked(root+"/badr");
 fixture(root+"/legacy/a","ffn_causal_forecast");QFile::remove(root+"/legacy/a/experiment_config.json");blocked(root+"/legacy");
 fixture(root+"/data/a","ffn_causal_forecast");fixture(root+"/data/b","ffn_physical_forecast");put(root+"/data/b/preissue_rain.csv","different-rain\n");blocked(root+"/data");
 fixture(root+"/samevariant/a","ffn_causal_forecast");fixture(root+"/samevariant/b","ffn_causal_forecast",43);
 {MethodResultsDialog d;d.loadFolder(root+"/samevariant");auto*t=d.findChild<QTableWidget*>("MethodTable");require(t->rowCount()==1);require(t->item(0,3)->text()=="2");}
 fixture(root+"/sealed/a","ffn_causal_forecast");put(root+"/sealed/a/predictions.csv","approach,split,x,observed,predicted\nffn_causal_forecast,validation,77016,DO_NOT_PARSE,0\n");blocked(root+"/sealed");
 fixture(root+"/badnse/a","ffn_causal_forecast");put(root+"/badnse/a/metrics.csv","approach,success,nse,correlation,pbias\nffn_causal_forecast,1,junk,1,0\n");blocked(root+"/badnse");
 fixture(root+"/wrongscore/a","ffn_causal_forecast");put(root+"/wrongscore/a/metrics.csv","approach,success,nse,correlation,pbias\nffn_causal_forecast,1,0.99,1,0\n");blocked(root+"/wrongscore");
 std::cout<<"PASS "<<checks<<" cohort/metric guard assertions\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
