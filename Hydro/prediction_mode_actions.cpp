// Adds "Prediction mode (hourly / daily)…" to the Batch menu, next to the goal-driven training actions.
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
 auto* action=new QAction("Prediction mode (hourly / daily)…",menu);action->setObjectName("HydroPredictionModeAction");menu->addAction(action);
 QObject::connect(action,&QAction::triggered,window,[=](){auto* d=createPredictionModeDialog(window);d->setAttribute(Qt::WA_DeleteOnClose);d->show();});
}
void schedulePredictionMode(){QTimer::singleShot(0,installPredictionMode);}
}
Q_COREAPP_STARTUP_FUNCTION(schedulePredictionMode)
