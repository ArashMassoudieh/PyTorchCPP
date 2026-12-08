// Offscreen: the results page on the REAL closed-run bundles (five methods, one seed each) and on edge folders.
#include "../method_results_dialog.h"
#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QLabel>
#include <QTableWidget>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
static int fails=0,checks=0;
static void expect(const char* n,bool ok){++checks;if(!ok){std::cerr<<"FAIL: "<<n<<"\n";++fails;}}
int main(int argc,char** argv){
    QApplication app(argc,argv);if(argc<2){std::cerr<<"pass the fits directory\n";return 2;}const QString fits=argv[1];
    // a results folder holding copies of the five seed-42 metrics files from the real run
    const QString root="/tmp/method_results_test";QDir(root).removeRecursively();QDir().mkpath(root+"/five");QDir().mkpath(root+"/empty");
    std::map<std::string,double> truth;
    for(const char* fam:{"ffn_causal_forecast","ffn_physical_forecast","lstm_hydrofusion","lstm_physical_forecast","pinn_causal_forecast"}){
        const QString name=QString("m2023full_train2015_2018_%1_s42").arg(fam),src=fits+"/"+name+"/bundles/"+name+"/metrics.csv";QDir().mkpath(root+"/five/"+name);QFile::copy(src,root+"/five/"+name+"/metrics.csv");for(const char* evidence:{"experiment_config.json","native_input_manifest.json","preissue_rain.csv","predictions.csv"})QFile::copy(QFileInfo(src).absolutePath()+"/"+evidence,root+"/five/"+name+"/"+evidence);   // a normal results folder: one metrics.csv per run
        std::ifstream f(src.toStdString());std::string h,l;std::getline(f,h);std::getline(f,l);std::stringstream hs(h),ls(l);std::string a,b;int nc=-1;std::vector<std::string> hv,lv;
        while(std::getline(hs,a,','))hv.push_back(a);
        while(std::getline(ls,b,','))lv.push_back(b);
        for(size_t i=0;i<hv.size();++i){
            if(hv[i]=="nse")nc=int(i);
        }
        truth[fam]=std::stod(lv[nc]);
    }
    {MethodResultsDialog d;d.loadFolder(root+"/five");auto* t=d.findChild<QTableWidget*>("MethodTable");auto* head=d.findChild<QLabel*>("HeadlineLabel");auto* hy=d.findChild<QLabel*>("HybridLabel");
     expect("five rows",t->rowCount()==5);
     bool sorted=true;for(int r=1;r<t->rowCount();++r)sorted=sorted&&t->item(r-1,4)->text().toDouble()>=t->item(r,4)->text().toDouble();expect("table sorted by NSE, best first",sorted);
     std::string best;double bv=-9;for(auto& kv:truth)if(kv.second>bv){bv=kv.second;best=kv.first;}
     const std::map<std::string,QString> nice={{"ffn_causal_forecast","Neural network (FFN)"},{"ffn_physical_forecast","FFN hybrid"},{"lstm_hydrofusion","Recurrent network (LSTM)"},{"lstm_physical_forecast","LSTM hybrid"},{"pinn_causal_forecast","Physics-only"}};
     expect("headline names the independently computed best method",head->text().contains(nice.at(best)));
     expect("table NSE of every method equals the metrics.csv value",[&]{for(int r=0;r<5;++r){bool ok=false;for(auto& kv:truth)if(t->item(r,1)->text().contains(nice.at(kv.first))&&std::abs(t->item(r,4)->text().toDouble()-kv.second)<5e-4)ok=true;if(!ok)return false;}return true;}());
     expect("hybrid line is computed and mentions both pairs",hy->text().contains("FFN")&&hy->text().contains("LSTM")&&hy->text().contains("of 2 pairs"));
     expect("rating words present",t->item(0,7)->text().size()>0&&t->item(0,2)->text().size()>0);
     std::cout<<"headline: "<<head->text().remove(QRegExp("<[^>]*>")).toStdString()<<"\nhybrid:   "<<hy->text().toStdString()<<"\n";for(int r=0;r<t->rowCount();++r)std::cout<<"  "<<t->item(r,0)->text().toStdString()<<". "<<t->item(r,1)->text().toStdString()<<"  NSE "<<t->item(r,4)->text().toStdString()<<"  PBIAS "<<t->item(r,6)->text().toStdString()<<"  "<<t->item(r,7)->text().toStdString()<<"\n";}
    {MethodResultsDialog d;d.loadFolder(root+"/empty");expect("empty folder: friendly message, no table rows",d.findChild<QLabel*>("HeadlineLabel")->text().contains("No results found")&&d.findChild<QTableWidget*>("MethodTable")->rowCount()==0);}
    {QDir().mkpath(root+"/multi");for(int s:{42,43,44}){const QString name=QString("m2023full_train2015_2018_ffn_causal_forecast_s%1").arg(s);QDir().mkpath(root+"/multi/"+name);QFile::copy(fits+"/"+name+"/bundles/"+name+"/metrics.csv",root+"/multi/"+name+"/metrics.csv");for(const char* evidence:{"experiment_config.json","native_input_manifest.json","preissue_rain.csv","predictions.csv"})QFile::copy(fits+"/"+name+"/bundles/"+name+"/"+evidence,root+"/multi/"+name+"/"+evidence);}
     MethodResultsDialog d;d.loadFolder(root+"/multi");auto* t=d.findChild<QTableWidget*>("MethodTable");expect("three seeds of one method are averaged into one row with Runs=3",t->rowCount()==1&&t->item(0,3)->text()=="3"&&d.findChild<QLabel*>("NoteLabel")->text().contains("average"));}
    std::cout<<(fails?"FAILED ":"ALL TESTS PASSED ")<<(checks-fails)<<"/"<<checks<<"\n";return fails?1:0;
}
