// Prediction mode: automatic hourly/daily recommendation, user override, and the in-app daily rain-only simulation.
#include "prediction_mode_dialog.h"
#include "models/daily_methods_facade.h"
#include "models/prediction_mode.h"
#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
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
#include <QPointer>
#include <QDir>
#include <QUuid>
#include <memory>
#include <thread>
QDialog* createPredictionModeDialog(QWidget* parent){
 using namespace hydro_mode;
 auto* dialog=new QDialog(parent);dialog->setObjectName("PredictionModeDialog");dialog->setWindowTitle("Prediction mode — hourly forecast or daily simulation");dialog->resize(760,640);
 auto* layout=new QVBoxLayout(dialog);
 auto* intro=new QLabel("Hourly forecast: predicts the next hour from the latest observed flow and rain; accuracy is limited by what is known at issue time (development NSE about 0.60 to 0.63).\nDaily simulation: predicts daily mean flow from rain alone with the five methods (physical baseline, FFN, FFN hybrid, LSTM, LSTM hybrid); in the Sligo Creek study, scored on 2019 to 2023-10-14, NSE was 0.72 to 0.83 depending on the method, every method overestimated volume by 4 to 15 percent, and the residual hybrids gave no consistent gain over the plain networks.",dialog);intro->setWordWrap(true);layout->addWidget(intro);
 auto* form=new QFormLayout;
 auto* resolution=new QComboBox(dialog);resolution->setObjectName("ResolutionCombo");resolution->addItem("Hourly",1.);resolution->addItem("3-hourly",3.);resolution->addItem("Daily",24.);resolution->addItem("Monthly",720.);form->addRow("Finest time step needed",resolution);
 auto* live=new QCheckBox("The latest observed flow is available when the prediction is issued",dialog);live->setObjectName("LiveFlowCheck");form->addRow(live);
 auto* mode=new QComboBox(dialog);mode->setObjectName("ModeCombo");mode->addItem("Automatic",-1);mode->addItem("Hourly forecast",0);mode->addItem("Daily simulation",1);form->addRow("Mode",mode);
 layout->addLayout(form);
 auto* decision=new QLabel(dialog);decision->setObjectName("DecisionLabel");decision->setWordWrap(true);layout->addWidget(decision);
 auto* daily=new QGroupBox("Daily simulation",dialog);daily->setObjectName("DailyGroup");auto* dform=new QFormLayout(daily);
 auto* fitEnd=new QSpinBox(daily);fitEnd->setObjectName("FitEndYear");fitEnd->setRange(1990,2100);fitEnd->setValue(2018);dform->addRow("Fit through year (inclusive)",fitEnd);
 auto* s0=new QSpinBox(daily);s0->setObjectName("ScoreStartYear");s0->setRange(1990,2100);s0->setValue(2019);dform->addRow("Score from year",s0);
 auto* s1=new QSpinBox(daily);s1->setObjectName("ScoreEndYear");s1->setRange(1990,2100);s1->setValue(2021);dform->addRow("Score to year",s1);
 auto* method=new QComboBox(daily);method->setObjectName("DailyMethodCombo");for(int i=0;i<hydro_daily_facade::methodCount();++i)method->addItem(QString::fromUtf8(hydro_daily_facade::methodLabel(i)),i);dform->addRow("Method",method);
 auto* note=new QLabel(daily);note->setObjectName("DailyMethodNote");note->setWordWrap(true);dform->addRow(note);
 auto updateNote=[=](){note->setText(QString("Rain-only simulation (no observed flow used as input). Run time: %1.").arg(QString::fromUtf8(hydro_daily_facade::methodTimeNote(method->currentData().toInt()))));};
 QObject::connect(method,qOverload<int>(&QComboBox::currentIndexChanged),dialog,updateNote);updateNote();
 auto* run=new QPushButton("Run daily simulation from a daily CSV…",daily);run->setObjectName("RunDailyButton");dform->addRow(run);
 auto* save=new QPushButton("Save predictions…",daily);save->setObjectName("SaveDailyButton");save->setEnabled(false);dform->addRow(save);
 layout->addWidget(daily);
 auto* hourly=new QPushButton("Open hourly goal-driven training…",dialog);hourly->setObjectName("OpenHourlyButton");layout->addWidget(hourly);
 auto* log=new QTextEdit(dialog);log->setObjectName("ModeLog");log->setReadOnly(true);layout->addWidget(log);
 auto last=std::make_shared<hydro_daily_facade::Result>();
 auto refresh=[=](){
  ModeInputs in;in.requiredResolutionHours=resolution->currentData().toDouble();in.liveObservedDischarge=live->isChecked();
  if(mode->currentData().toInt()>=0)in.userOverride=mode->currentData().toInt()==0?PredictionMode::HourlyForecast:PredictionMode::DailySimulation;
  const auto d=selectMode(in);const bool isDaily=d.mode==PredictionMode::DailySimulation;
  decision->setText(QString("Mode: %1\n%2%3").arg(isDaily?"Daily simulation":"Hourly forecast",QString::fromStdString(d.reason),d.warning.empty()?QString():QString("\nWarning: ")+QString::fromStdString(d.warning)));
  daily->setEnabled(isDaily);hourly->setEnabled(!isDaily);
 };
 QObject::connect(resolution,qOverload<int>(&QComboBox::currentIndexChanged),dialog,refresh);QObject::connect(mode,qOverload<int>(&QComboBox::currentIndexChanged),dialog,refresh);QObject::connect(live,&QCheckBox::toggled,dialog,refresh);refresh();
 QObject::connect(hourly,&QPushButton::clicked,dialog,[=](){
  QAction* a=parent?parent->findChild<QAction*>("HydroGoalBatchAction"):nullptr;
  if(a)a->trigger();else QMessageBox::information(dialog,"Hourly training","Open Batch > Goal-driven training… from the main window.");
 });
 QObject::connect(run,&QPushButton::clicked,dialog,[=](){
  const QString path=QFileDialog::getOpenFileName(dialog,"Daily CSV (day_start_utc,rain_mm,q_mm_h)",QString(),"CSV (*.csv)");if(path.isEmpty())return;
  const int id=method->currentData().toInt(),fe=fitEnd->value(),a=s0->value(),b=s1->value();const std::string csv=path.toStdString();
  std::string checkpointDir;
  if(id>=1&&id<=4){const QString parentDir=QFileDialog::getExistingDirectory(dialog,"Save fitted daily checkpoints in this folder");if(parentDir.isEmpty())return;
    checkpointDir=QDir(parentDir).filePath("daily-models-"+QUuid::createUuid().toString(QUuid::WithoutBraces)).toStdString();}
  run->setEnabled(false);save->setEnabled(false);method->setEnabled(false);
  log->setPlainText(QString("Running %1 … (%2). The window stays usable; results appear here when the run finishes.").arg(QString::fromUtf8(hydro_daily_facade::methodLabel(id)),QString::fromUtf8(hydro_daily_facade::methodTimeNote(id))));
  QPointer<QDialog> guard(dialog);
  std::thread([=](){   // neural methods can take minutes: run off the GUI thread and post the outcome back
   std::shared_ptr<hydro_daily_facade::Result> result;QString error;
   try{result=std::make_shared<hydro_daily_facade::Result>(hydro_daily_facade::run(csv,id,fe,a,b,checkpointDir));}catch(const std::exception& e){error=QString::fromUtf8(e.what());}
   if(!guard)return;
   QMetaObject::invokeMethod(guard.data(),[=](){
    run->setEnabled(true);method->setEnabled(true);
    if(result){*last=*result;log->setPlainText(QString::fromStdString(result->report)+(checkpointDir.empty()?QString():"\nSaved model checkpoints: "+QString::fromStdString(checkpointDir)));save->setEnabled(true);}
    else{save->setEnabled(false);log->setPlainText(QString("Cannot run: ")+error);}
   },Qt::QueuedConnection);
  }).detach();
 });
 QObject::connect(save,&QPushButton::clicked,dialog,[=](){
  const QString out=QFileDialog::getSaveFileName(dialog,"Save daily predictions",QString(),"CSV (*.csv)");if(out.isEmpty())return;
  QFile f(out);if(!f.open(QIODevice::WriteOnly|QIODevice::Text|QIODevice::NewOnly)){QMessageBox::warning(dialog,"Save","Cannot create the file (it must not already exist).");return;}
  QTextStream ts(&f);ts<<"day_start_utc,predicted_q_mm_h\n";for(size_t i=0;i<last->prediction.size()&&i<last->dates.size();++i)ts<<QString::fromStdString(last->dates[i])<<','<<QString::number(last->prediction[i],'g',12)<<'\n';
 });
 return dialog;
}
