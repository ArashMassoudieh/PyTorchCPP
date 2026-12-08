// Offscreen tests of the guided Forecast dialog: the menu entry, file problems shown in plain language, automatic settings, the rated summary, and the helper sentences.
#include "../forecast_dialog.h"
#include <QAction>
#include <QApplication>
#include <QGroupBox>
#include <QLabel>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QPushButton>
#include <QSpinBox>
#include <QTextEdit>
#include <QTimer>
#include <filesystem>
#include <fstream>
#include <iostream>
static int fails=0,checks=0;
static void expect(const char* name,bool ok){++checks;if(!ok){std::cerr<<"FAIL: "<<name<<"\n";++fails;}}
static QString write(const QString& tag,const std::string& body){const QString p="/tmp/forecast_test_"+tag+".csv";std::ofstream f(p.toStdString());f<<body;return p;}
static std::string readAll(const char* p){std::ifstream f(p);return std::string((std::istreambuf_iterator<char>(f)),{});}
int main(int argc,char** argv){
    QApplication app(argc,argv);const char* realCsv=argc>1?argv[1]:nullptr;
    // ---- the menu entry (installed by the startup hook next to the existing Batch menu)
    QMainWindow w;w.menuBar()->addMenu("&Batch");w.show();int rc=1;
    QTimer::singleShot(600,[&](){
        auto* entry=w.findChild<QAction*>("HydroForecastAction");expect("Forecast entry installed in the menu bar",entry!=nullptr);
        if(entry){const auto acts=w.menuBar()->actions();expect("Predict flow is the FIRST item of the menu bar",acts.first()==entry&&entry->text()=="Predict flow");entry->trigger();auto* d=w.findChild<ForecastDialog*>("ForecastDialog");expect("triggering opens the dialog",d&&d->isVisible());}
        // ---- helper sentences
        {ForecastDialog d;expect("daily entry is explicitly simulation",d.windowTitle().contains("Daily simulation")&&d.findChild<QPushButton*>("RunForecastButton")->text().contains("simulation"));}
        expect("rating: 0.83 very good",ForecastDialog::ratingForNse(0.83)=="very good");expect("rating: 0.75 good",ForecastDialog::ratingForNse(0.75)=="good");expect("rating: 0.62 fair",ForecastDialog::ratingForNse(0.62)=="fair");expect("rating uses the displayed 2-decimal value: 0.796 shows as 0.80 and is very good",ForecastDialog::ratingForNse(0.796)=="very good"&&ForecastDialog::ratingForNse(0.794)=="good");expect("rating: 0.3 weak",ForecastDialog::ratingForNse(0.3)=="weak");expect("rating: NaN not available",ForecastDialog::ratingForNse(NAN)=="not available");
        expect("bias +2% close, no tendency sentence",ForecastDialog::biasSentence(2.0).contains("close to")&&!ForecastDialog::biasSentence(2.0).contains("tends"));
        expect("bias +10% over-predicts",ForecastDialog::biasSentence(10.0).contains("moderately")&&ForecastDialog::biasSentence(10.0).contains("over-predict"));
        expect("bias -25% under-predicts",ForecastDialog::biasSentence(-25.0).contains("far from")&&ForecastDialog::biasSentence(-25.0).contains("under-predict"));
        // ---- a broken file: plain-language problems, nothing runnable
        {ForecastDialog d;std::string bad="day_start_utc,rain_mm,q_mm_h\n2010-01-01,1.5abc,0.1\n";d.setDataFile(write("bad",bad));
         auto* st=d.findChild<QLabel*>("StatusLabel");auto* run=d.findChild<QPushButton*>("RunForecastButton");
         expect("broken file: status says it needs fixing and names the line",st->text().contains("needs fixing")&&st->text().contains("Line 2"));expect("broken file: Run disabled",!run->isEnabled());
         auto* adv=d.findChild<QGroupBox*>("AdvancedGroup");expect("advanced settings collapsed by default",adv&&!adv->isChecked());}
        // ---- too little history: friendly message, still not runnable
        {ForecastDialog d;std::string s="day_start_utc,rain_mm,q_mm_h\n";for(int i=0;i<600;++i){char b[80];const int dayOfYear=i%365;std::snprintf(b,sizeof b,"%04d-%02d-%02d,1.0,0.1\n",2010+i/365,1+dayOfYear/31%12,1+dayOfYear%28);s+=b;}
         d.setDataFile(write("short",s));expect("short file: runnable not offered",!d.findChild<QPushButton*>("RunForecastButton")->isEnabled());}
        // ---- the real daily file: valid, automatic settings, one-click run, rated summary
        if(realCsv){
            ForecastDialog d;d.setDataFile(realCsv);auto* st=d.findChild<QLabel*>("StatusLabel");auto* run=d.findChild<QPushButton*>("RunForecastButton");auto* autol=d.findChild<QLabel*>("AutoSettingsLabel");
            expect("real file: status says it looks good with the day count",st->text().contains("looks good")&&st->text().contains("5491"));
            expect("real file: Run enabled; automatic window = learn to 2020, check 2021-2023",run->isEnabled()&&d.findChild<QSpinBox*>("FitEndYear")->value()==2020&&d.findChild<QSpinBox*>("ScoreStartYear")->value()==2021&&d.findChild<QSpinBox*>("ScoreEndYear")->value()==2023&&autol->text().contains("2020")&&autol->text().contains("2021–2023"));
            d.runForecast();auto* sum=d.findChild<QLabel*>("SummaryLabel");auto* det=d.findChild<QTextEdit*>("DetailsText");
            expect("summary shows a rating and plain bias sentence",sum->text().contains("accuracy")&&sum->text().contains("NSE")&&sum->text().contains("Total predicted flow"));
            expect("details list years",det->toPlainText().contains("2021")&&det->toPlainText().contains("Daily simulation"));expect("Save enabled after a run",d.findChild<QPushButton*>("SavePredictionsButton")->isEnabled());
            std::cout<<"summary: "<<sum->text().remove(QRegExp("<[^>]*>")).toStdString()<<"\n";
        }
        // ---- hourly package check inside the same window (button + plain-language label)
        {ForecastDialog d;auto* btn=d.findChild<QPushButton*>("HourlyCheckButton");auto* lab=d.findChild<QLabel*>("HourlyCheckLabel");expect("hourly check button and label exist",btn&&lab);
         d.checkHourlyFolder("/tmp/forecast_test_no_such_folder");expect("hourly check: missing folder says it cannot be used",lab->text().contains("cannot be used")&&lab->text().contains("does not exist"));
         namespace fs=std::filesystem;const fs::path r="/tmp/forecast_test_hourly_pkg";fs::remove_all(r);fs::create_directories(r/"observations");
         d.checkHourlyFolder(QString::fromStdString(r.string()));expect("hourly check: folder without manifest.json explained",lab->text().contains("no manifest.json"));
         std::ofstream(r/"manifest.json")<<R"({"schema_name":"HydroPINNExport","schema_version":"1.2","profile":"water-balance-v1","site_id":"demo","study_start":"2024-01-01T00:00:00Z","study_end":"2024-01-01T01:00:00Z","catchment_area_m2":1000000})";
         std::ofstream(r/"variables.json")<<R"([{"name":"PRECTOTCORR","units":["mm/day"]},{"name":"T2M","units":["C"]},{"name":"RH2M","units":["%"]},{"name":"WS2M","units":["m/s"]},{"name":"ALLSKY_SFC_SW_DWN","units":["MJ/hr"]},{"name":"EVPTRNS","units":["MJ/m^2/day"]},{"name":"00060","units":["ft3/s"]}])";
         std::ofstream(r/"observations/temporal_1.csv")<<"timestamp,PRECTOTCORR,T2M,RH2M,WS2M,ALLSKY_SFC_SW_DWN\n2024-01-01T00:00:00Z,24,10,50,2,1\n2024-01-01T01:00:00Z,48,11,51,3,2\n";
         std::ofstream(r/"observations/temporal_2.csv")<<"timestamp,EVPTRNS\n2024-01-01T00:00:00Z,58.8\n";
         {std::ofstream dq(r/"observations/temporal_3.csv");dq<<"timestamp,00060\n";for(int m=0;m<120;m+=5){const int h=m/60,w=m%60;dq<<"2024-01-01T0"<<h<<':'<<(w<10?"0":"")<<w<<":00Z,10\n";}}
         d.checkHourlyFolder(QString::fromStdString(r.string()));expect("hourly check: valid package says it looks good, with hours and dates",lab->text().contains("looks good")&&lab->text().contains("2 usable hours")&&lab->text().contains("2024-01-01")&&lab->text().contains("less than one year"));}
        (void)readAll;std::cout<<(fails?"FAILED ":"ALL TESTS PASSED ")<<(checks-fails)<<"/"<<checks<<"\n";rc=fails?1:0;app.quit();
    });
    app.exec();return rc;
}
