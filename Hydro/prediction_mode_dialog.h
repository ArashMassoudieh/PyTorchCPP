#pragma once
class QDialog;
class QWidget;
// Dialog that recommends hourly forecast vs daily simulation (with user override) and runs the daily simulation from a daily CSV.
QDialog* createPredictionModeDialog(QWidget* parent);
