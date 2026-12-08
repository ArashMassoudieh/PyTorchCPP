#pragma once
// Guided "Forecast" dialog: choose a daily data file -> instant plain-language check -> automatic settings -> one button -> rated summary.
// Everything expert (fit/score years, hourly workflow) is available but out of the way.
#include "models/daily_simulation_run.h"
#include <QDialog>
#include <QStringList>
class QLabel;class QPushButton;class QTextEdit;class QGroupBox;class QSpinBox;
class ForecastDialog:public QDialog{
public:
    explicit ForecastDialog(QWidget* parent=nullptr);
    void setDataFile(const QString& path);   // checks the file, shows the result, chooses settings automatically
    void checkHourlyFolder(const QString& dir);   // plain-language check of an hourly package folder (read-only)
    void runForecast();                      // runs with the current settings and shows the summary
    // Plain-language rating of a score (rule of thumb used in the summary).
    static QString ratingForNse(double nse);
    static QString biasSentence(double pbias);
private:
    hydro_daily::DailyTable table_;hydro_daily::DailyRun last_;QStringList dates_;bool ready_=false;
    QLabel *pathLabel_,*status_,*autoLabel_,*summary_;QPushButton *chooseButton_,*runButton_,*saveButton_,*hourlyButton_,*compareButton_,*hourlyCheckButton_;QLabel* hourlyCheckLabel_;QTextEdit* details_;QGroupBox* advanced_;QSpinBox *fitEnd_,*s0_,*s1_;
};
