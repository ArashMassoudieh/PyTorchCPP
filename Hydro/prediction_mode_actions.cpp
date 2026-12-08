// Adds "Prediction mode (hourly / daily)…" to the Batch menu, next to the goal-driven training actions.
#include "forecast_dialog.h"
#include "prediction_mode_dialog.h"
#include <QAction>
#include <QApplication>
#include <QCoreApplication>
#include <QDialog>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QTimer>
namespace {
void installPredictionMode(){
 QMainWindow* window=nullptr;for(auto* w:QApplication::topLevelWidgets())if((window=qobject_cast<QMainWindow*>(w)))break;
 if(!window){QTimer::singleShot(100,installPredictionMode);return;}
 QMenu* menu=nullptr;for(auto* a:window->menuBar()->actions())if(QString(a->text()).remove('&')=="Batch")menu=a->menu();
 if(!menu){QTimer::singleShot(100,installPredictionMode);return;}
 if(menu->findChild<QAction*>("HydroPredictionModeAction"))return;
 if(!window->findChild<QAction*>("HydroForecastAction")){   // easy entry point: a "Predict flow" item at the start of the menu bar
  auto* forecast=new QAction("Predict flow",window);forecast->setObjectName("HydroForecastAction");const auto existing=window->menuBar()->actions();window->menuBar()->insertAction(existing.isEmpty()?nullptr:existing.first(),forecast);
  QObject::connect(forecast,&QAction::triggered,window,[=](){auto* d=new ForecastDialog(window);d->setAttribute(Qt::WA_DeleteOnClose);d->show();});
 }
 auto* action=new QAction("Prediction mode (hourly / daily)…",menu);action->setObjectName("HydroPredictionModeAction");menu->addAction(action);
 QObject::connect(action,&QAction::triggered,window,[=](){auto* d=createPredictionModeDialog(window);d->setAttribute(Qt::WA_DeleteOnClose);d->show();});
}
void schedulePredictionMode(){QTimer::singleShot(0,installPredictionMode);}
}
Q_COREAPP_STARTUP_FUNCTION(schedulePredictionMode)
