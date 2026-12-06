// Offscreen: the startup hook must add "Prediction mode (hourly / daily)…" to an existing Batch menu and open the dialog when triggered.
#include <QAction>
#include <QApplication>
#include <QDialog>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QTimer>
#include <iostream>
int main(int argc,char** argv){
    QApplication app(argc,argv);QMainWindow w;auto* batch=w.menuBar()->addMenu("&Batch");w.show();
    int rc=1;
    QTimer::singleShot(600,[&](){
        auto* a=batch->findChild<QAction*>("HydroPredictionModeAction");
        if(!a){std::cerr<<"FAIL: action not installed\n";app.quit();return;}
        a->trigger();auto* d=w.findChild<QDialog*>("PredictionModeDialog");
        if(!d||!d->isVisible()){std::cerr<<"FAIL: dialog not opened\n";app.quit();return;}
        std::cout<<"action text: "<<a->text().toStdString()<<"\nALL TESTS PASSED\n";rc=0;app.quit();
    });
    app.exec();return rc;
}
