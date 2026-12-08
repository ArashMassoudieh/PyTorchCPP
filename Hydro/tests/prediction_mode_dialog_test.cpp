// Offscreen check of the Prediction mode dialog (QT_QPA_PLATFORM=offscreen): recommendation text, override warnings, enable/disable of panels.
#include "../prediction_mode_dialog.h"
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QGroupBox>
#include <QLabel>
#include <QMainWindow>
#include <QPushButton>
#include <QPixmap>
#include <iostream>
static int failures=0;
#define CHECK(c) do{if(!(c)){std::cerr<<"FAIL line "<<__LINE__<<": "#c"\n";++failures;}}while(0)
int main(int argc,char** argv){
    QApplication app(argc,argv);QMainWindow w;auto* d=createPredictionModeDialog(&w);d->show();
    auto* res=d->findChild<QComboBox*>("ResolutionCombo");auto* mode=d->findChild<QComboBox*>("ModeCombo");auto* live=d->findChild<QCheckBox*>("LiveFlowCheck");
    auto* label=d->findChild<QLabel*>("DecisionLabel");auto* daily=d->findChild<QGroupBox*>("DailyGroup");auto* hourly=d->findChild<QPushButton*>("OpenHourlyButton");
    CHECK(res&&mode&&live&&label&&daily&&hourly);
    auto* mc=d->findChild<QComboBox*>("DailyMethodCombo");auto* note=d->findChild<QLabel*>("DailyMethodNote");CHECK(mc&&note&&mc->count()==6);
    if(mc&&note){CHECK(mc->itemText(0)=="Physical baseline"&&mc->itemText(1)=="FFN"&&mc->itemText(2)=="FFN hybrid"&&mc->itemText(3)=="LSTM"&&mc->itemText(4)=="LSTM hybrid"&&mc->itemText(5).contains("Kernel reference"));
        CHECK(note->text().contains("Run time")&&note->text().contains("no observed flow"));mc->setCurrentIndex(3);CHECK(note->text().contains("10 minutes"));mc->setCurrentIndex(0);}
    // default: hourly resolution, no live flow -> daily simulation, daily panel enabled
    CHECK(label->text().contains("Mode: Daily simulation")&&daily->isEnabled()&&!hourly->isEnabled());
    live->setChecked(true);CHECK(label->text().contains("Mode: Hourly forecast")&&!daily->isEnabled()&&hourly->isEnabled());
    res->setCurrentIndex(2);CHECK(label->text().contains("Mode: Daily simulation")&&daily->isEnabled());           // daily resolution
    mode->setCurrentIndex(1);CHECK(label->text().contains("Mode: Hourly forecast")&&label->text().contains("override"));  // user override wins
    res->setCurrentIndex(0);live->setChecked(false);mode->setCurrentIndex(1);CHECK(label->text().contains("Warning: Hourly forecast selected without live"));
    mode->setCurrentIndex(0);live->setChecked(true);d->grab().save(argc>1?argv[1]:"prediction_mode_dialog.png");
    std::cout<<(failures?"FAILED":"ALL TESTS PASSED")<<"\n";return failures?1:0;
}
