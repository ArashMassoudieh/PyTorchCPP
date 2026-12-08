#pragma once
// "Compare the five methods" page: reads every metrics.csv under a results folder, ranks the methods by their computed scores and explains the result in plain language.
#include <QDialog>
class QLabel;class QTableWidget;
class MethodResultsDialog:public QDialog{
public:
    explicit MethodResultsDialog(QWidget* parent=nullptr);
    void loadFolder(const QString& folder);
private:
    QLabel *intro_,*headline_,*hybrid_,*caution_,*note_;QTableWidget* table_;
};
