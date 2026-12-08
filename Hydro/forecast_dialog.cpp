#include "forecast_dialog.h"
#include "models/hourly_package_check.h"
#include "method_results_dialog.h"
#include "models/method_ranking.h"
#include <QAction>
#include <QFile>
#include <QFileDialog>

#include <QFormLayout>
#include <QGroupBox>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QTextEdit>
#include <QTextStream>
#include <QVBoxLayout>
#include <cmath>
#include <map>
QString ForecastDialog::ratingForNse(double nse){return QString::fromStdString(hydro_methods::ratingWord(nse));}
QString ForecastDialog::biasSentence(double pbias){
    if(!std::isfinite(pbias))return "Total volume could not be compared.";
    const double a=std::fabs(pbias);const QString how=a<=5?"close to":a<=15?"moderately different from":"far from";
    QString s=QString("Total predicted flow is %1 the observed flow (%2%3%).").arg(how,pbias>=0?"+":"-",QString::number(a,'f',1));
    if(a>5)s+=pbias>0?" The model tends to over-predict the volume.":" The model tends to under-predict the volume.";
    return s;
}
ForecastDialog::ForecastDialog(QWidget* parent):QDialog(parent){
    setObjectName("ForecastDialog");setWindowTitle("Daily simulation — fast kernel reference");resize(720,640);auto* layout=new QVBoxLayout(this);
    auto* title=new QLabel("<h2>Simulate daily catchment flow</h2>This fast kernel reference uses recorded daily rainfall; it is not an issue-time forecast or one of the five neural/physical methods. Choose a daily file (day, rain, flow) to evaluate it.",this);title->setWordWrap(true);layout->addWidget(title);
    chooseButton_=new QPushButton("1. Choose your daily data file…",this);chooseButton_->setObjectName("ChooseFileButton");layout->addWidget(chooseButton_);
    pathLabel_=new QLabel("No file chosen yet.",this);pathLabel_->setObjectName("PathLabel");pathLabel_->setWordWrap(true);layout->addWidget(pathLabel_);
    status_=new QLabel(this);status_->setObjectName("StatusLabel");status_->setWordWrap(true);status_->setTextFormat(Qt::RichText);layout->addWidget(status_);
    autoLabel_=new QLabel(this);autoLabel_->setObjectName("AutoSettingsLabel");autoLabel_->setWordWrap(true);layout->addWidget(autoLabel_);
    advanced_=new QGroupBox("Advanced settings (optional)",this);advanced_->setObjectName("AdvancedGroup");advanced_->setCheckable(true);advanced_->setChecked(false);auto* f=new QFormLayout(advanced_);
    fitEnd_=new QSpinBox(advanced_);fitEnd_->setObjectName("FitEndYear");fitEnd_->setRange(1900,2200);f->addRow("Learn from data up to the end of year",fitEnd_);
    s0_=new QSpinBox(advanced_);s0_->setObjectName("ScoreStartYear");s0_->setRange(1900,2200);f->addRow("Check the model from year",s0_);
    s1_=new QSpinBox(advanced_);s1_->setObjectName("ScoreEndYear");s1_->setRange(1900,2200);f->addRow("Check the model to year",s1_);layout->addWidget(advanced_);
    runButton_=new QPushButton("2. Run daily simulation",this);runButton_->setObjectName("RunForecastButton");runButton_->setEnabled(false);layout->addWidget(runButton_);
    summary_=new QLabel(this);summary_->setObjectName("SummaryLabel");summary_->setWordWrap(true);summary_->setTextFormat(Qt::RichText);layout->addWidget(summary_);
    details_=new QTextEdit(this);details_->setObjectName("DetailsText");details_->setReadOnly(true);details_->setPlaceholderText("Year-by-year details appear here.");layout->addWidget(details_);
    saveButton_=new QPushButton("Save predictions…",this);saveButton_->setObjectName("SavePredictionsButton");saveButton_->setEnabled(false);layout->addWidget(saveButton_);
    hourlyCheckButton_=new QPushButton("Check an hourly data folder…",this);hourlyCheckButton_->setObjectName("HourlyCheckButton");layout->addWidget(hourlyCheckButton_);
    hourlyCheckLabel_=new QLabel(this);hourlyCheckLabel_->setObjectName("HourlyCheckLabel");hourlyCheckLabel_->setWordWrap(true);hourlyCheckLabel_->setTextFormat(Qt::RichText);layout->addWidget(hourlyCheckLabel_);
    compareButton_=new QPushButton("Compare the five hourly methods from a results folder…",this);compareButton_->setObjectName("CompareMethodsButton");layout->addWidget(compareButton_);
    hourlyButton_=new QPushButton("Open hourly forecast training…",this);hourlyButton_->setObjectName("OpenHourlyWorkflowButton");layout->addWidget(hourlyButton_);
    connect(chooseButton_,&QPushButton::clicked,this,[this](){const QString p=QFileDialog::getOpenFileName(this,"Daily data file",QString(),"CSV (*.csv)");if(!p.isEmpty())setDataFile(p);});
    connect(hourlyCheckButton_,&QPushButton::clicked,this,[this](){const QString d=QFileDialog::getExistingDirectory(this,"Hourly data package folder");if(!d.isEmpty())checkHourlyFolder(d);});
    connect(runButton_,&QPushButton::clicked,this,[this](){runForecast();});
    connect(compareButton_,&QPushButton::clicked,this,[this](){const QString d=QFileDialog::getExistingDirectory(this,"Folder with your run results");if(d.isEmpty())return;auto* r=new MethodResultsDialog(this);r->setAttribute(Qt::WA_DeleteOnClose);r->loadFolder(d);r->show();});
    connect(hourlyButton_,&QPushButton::clicked,this,[this](){QAction* a=parentWidget()?parentWidget()->findChild<QAction*>("HydroGoalBatchAction"):nullptr;if(a)a->trigger();else QMessageBox::information(this,"Hourly workflow","Open Batch > Goal-driven training… from the main window.");});
    connect(saveButton_,&QPushButton::clicked,this,[this](){
        const QString out=QFileDialog::getSaveFileName(this,"Save predictions",QString(),"CSV (*.csv)");if(out.isEmpty())return;
        QFile file(out);if(!file.open(QIODevice::WriteOnly|QIODevice::Text|QIODevice::NewOnly)){QMessageBox::warning(this,"Save","Cannot create the file. Pick a new name; existing files are never overwritten.");return;}
        QTextStream ts(&file);ts<<"day,predicted_flow_mm_per_hour\n";for(size_t i=0;i<last_.prediction.size()&&i<size_t(dates_.size());++i)ts<<dates_.at(int(i))<<','<<QString::number(last_.prediction[i],'g',12)<<'\n';
    });
}
void ForecastDialog::checkHourlyFolder(const QString& dir){
    const auto r=hydro_hourly::checkHourlyPackage(dir.toStdString());
    if(!r.ok){QString html="<b>✗ This folder cannot be used yet:</b><ul>";for(const auto& p:r.problems)html+="<li>"+QString::fromStdString(p).toHtmlEscaped()+"</li>";hourlyCheckLabel_->setText(html+"</ul>");return;}
    QString html=QString("<b>✓ This hourly package looks good.</b> %1 usable hours, from %2 to %3.").arg(r.usableHours).arg(QString::fromStdString(r.first),QString::fromStdString(r.last));
    if(!r.notices.empty()){html+="<ul>";for(const auto& n:r.notices)html+="<li>"+QString::fromStdString(n).toHtmlEscaped()+"</li>";html+="</ul>";}
    hourlyCheckLabel_->setText(html+"<br>To train and compare hourly methods, use the hourly workflow below.");
}
void ForecastDialog::setDataFile(const QString& path){
    ready_=false;runButton_->setEnabled(false);saveButton_->setEnabled(false);summary_->clear();details_->clear();autoLabel_->clear();pathLabel_->setText(path);
    const auto check=hydro_daily::checkDailyCsv(path.toStdString());
    if(!check.ok){
        QString html="<b>✗ This file needs fixing before it can be used:</b><ul>";for(const auto& p:check.problems)html+="<li>"+QString::fromStdString(p).toHtmlEscaped()+"</li>";
        status_->setText(html+"</ul>Fix these in your spreadsheet or text editor and choose the file again.");return;
    }
    try{table_=hydro_daily::loadDailyCsv(path.toStdString());}catch(const std::exception& e){status_->setText("<b>✗ "+QString::fromUtf8(e.what()).toHtmlEscaped()+"</b>");return;}
    dates_.clear();{QFile f(path);if(f.open(QIODevice::ReadOnly)){f.readLine();while(!f.atEnd()){const QByteArray l=f.readLine().trimmed();if(!l.isEmpty())dates_.append(QString::fromUtf8(l.split(',').first()).left(10));}}}
    status_->setText(QString("<b>✓ File looks good.</b> %1 days, %2 to %3, %4 days with observed flow. This is daily data, so the daily simulation is used.").arg(check.rows).arg(QString::fromStdString(check.first),QString::fromStdString(check.last)).arg(check.rowsWithFlow));
    // automatic window: score the last up-to-3 years that have observed flow; learn from everything before, which must hold at least 800 days with flow after the warm-up
    std::map<int,size_t> flowDays;for(size_t i=0;i<table_.rain.size();++i)if(std::isfinite(table_.q[i]))++flowDays[table_.year[i]];
    int scoreEnd=0;for(auto it=flowDays.rbegin();it!=flowDays.rend();++it)if(it->second>=100){scoreEnd=it->first;break;}
    for(int n=3;n>=1&&scoreEnd;--n){
        const int s0=scoreEnd-n+1,fit=s0-1;size_t nFit=0;for(size_t i=hydro_daily::kSpinUpDays;i<table_.rain.size();++i)if(table_.year[i]<=fit&&std::isfinite(table_.q[i]))++nFit;
        if(nFit>=800){fitEnd_->setValue(fit);s0_->setValue(s0);s1_->setValue(scoreEnd);ready_=true;break;}
    }
    if(!ready_){autoLabel_->setText("<b>Not enough history.</b> The model needs at least about 3 years with observed flow to learn from, plus at least 1 year to be checked on.");return;}
    autoLabel_->setText(QString("Settings chosen for you: the model learns from the data up to %1 and is checked on %2–%3 (years it has not seen). You can change this under Advanced settings.").arg(fitEnd_->value()).arg(s0_->value()).arg(s1_->value()));
    runButton_->setEnabled(true);
}
void ForecastDialog::runForecast(){
    if(!ready_)return;
    saveButton_->setEnabled(false);
    try{
        last_=hydro_daily::runDaily(table_,fitEnd_->value(),s0_->value(),s1_->value());const auto& o=last_.overall;
        summary_->setText(QString("<h3>Result: %1 accuracy</h3>On years the model has not seen: NSE %2, R² %3 (1.0 is perfect).<br>%4")
            .arg(ForecastDialog::ratingForNse(o.nse),QString::number(o.nse,'f',2),QString::number(o.r2,'f',2),biasSentence(o.pbias)));
        details_->setPlainText(QString::fromStdString(hydro_daily::formatReport(last_,fitEnd_->value(),s0_->value(),s1_->value())));saveButton_->setEnabled(true);
    }catch(const std::exception& e){summary_->setText("<b>Could not run:</b> "+QString::fromUtf8(e.what()).toHtmlEscaped());details_->clear();}
}
