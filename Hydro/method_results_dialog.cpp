#include "method_results_dialog.h"
#include "models/method_ranking.h"
#include <QDirIterator>
#include <QFile>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QVBoxLayout>
#include <map>
MethodResultsDialog::MethodResultsDialog(QWidget* parent):QDialog(parent){
    setObjectName("MethodResultsDialog");setWindowTitle("Compare the methods");resize(860,520);auto* layout=new QVBoxLayout(this);
    intro_=new QLabel("<h2>Which method works best?</h2>Scores are read from your results folder and ranked by how well each method predicted flow on data it was not trained on.",this);intro_->setWordWrap(true);layout->addWidget(intro_);
    headline_=new QLabel(this);headline_->setObjectName("HeadlineLabel");headline_->setWordWrap(true);headline_->setTextFormat(Qt::RichText);layout->addWidget(headline_);
    hybrid_=new QLabel(this);hybrid_->setObjectName("HybridLabel");hybrid_->setWordWrap(true);layout->addWidget(hybrid_);
    caution_=new QLabel(this);caution_->setObjectName("CautionLabel");caution_->setWordWrap(true);layout->addWidget(caution_);
    table_=new QTableWidget(0,8,this);table_->setObjectName("MethodTable");table_->setHorizontalHeaderLabels({"Rank","Method","Type","Runs","NSE","R²","Volume bias %","Rating"});
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);table_->setSelectionBehavior(QAbstractItemView::SelectRows);table_->horizontalHeader()->setStretchLastSection(true);table_->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);layout->addWidget(table_);
    note_=new QLabel(this);note_->setObjectName("NoteLabel");note_->setWordWrap(true);layout->addWidget(note_);
    auto* close=new QPushButton("Close",this);connect(close,&QPushButton::clicked,this,&QDialog::accept);layout->addWidget(close);
}
void MethodResultsDialog::loadFolder(const QString& folder){
    struct Acc{double nse=0,r2=0,pbias=0;int n=0;};std::map<std::string,Acc> acc;int files=0;
    QDirIterator it(folder,{"metrics.csv"},QDir::Files,QDirIterator::Subdirectories);
    while(it.hasNext()&&files<500){
        QFile f(it.next());if(!f.open(QIODevice::ReadOnly))continue;++files;
        const auto head=QString::fromUtf8(f.readLine()).trimmed().split(',');const int cA=head.indexOf("approach"),cN=head.indexOf("nse"),cC=head.indexOf("correlation"),cP=head.indexOf("pbias"),cS=head.indexOf("success");
        if(cA<0||cN<0)continue;
        while(!f.atEnd()){
            const auto row=QString::fromUtf8(f.readLine()).trimmed().split(',');if(row.size()<=std::max({cA,cN}))continue;
            if(cS>=0&&cS<row.size()&&row[cS]!="1")continue;
            bool ok=false;const double nse=row[cN].toDouble(&ok);if(!ok||!std::isfinite(nse))continue;
            double r=cC>=0&&cC<row.size()?row[cC].toDouble():NAN,pb=cP>=0&&cP<row.size()?row[cP].toDouble():NAN;
            auto& a=acc[row[cA].toStdString()];a.nse+=nse;a.r2+=r*r;a.pbias+=pb;++a.n;
        }
    }
    table_->setRowCount(0);caution_->clear();hybrid_->clear();
    if(acc.empty()){headline_->setText("<b>No results found in this folder.</b>");note_->setText("Choose the folder that holds your run results (it contains files named metrics.csv, one per trained method).");return;}
    std::vector<hydro_methods::MethodScore> scores;for(const auto& kv:acc)scores.push_back({kv.first,kv.second.nse/kv.second.n,kv.second.r2/kv.second.n,kv.second.pbias/kv.second.n,kv.second.n});
    const auto s=hydro_methods::summarize(scores);
    headline_->setText("<b>"+QString::fromStdString(s.headline).toHtmlEscaped()+"</b>");hybrid_->setText(QString::fromStdString(s.hybridLine));caution_->setText(QString::fromStdString(s.caution));
    for(const auto& m:s.ranked){
        const int r=table_->rowCount();table_->insertRow(r);
        const QStringList cells={QString::number(m.rank),QString::fromStdString(m.name),QString::fromStdString(m.kind),QString::number(m.runs),QString::number(m.nse,'f',3),QString::number(m.r2,'f',3),QString::number(m.pbias,'f',1),QString::fromStdString(hydro_methods::ratingWord(m.nse))+(m.tiedWithBest?" (within 0.03 NSE of best)":"")};
        for(int c=0;c<cells.size();++c)table_->setItem(r,c,new QTableWidgetItem(cells[c]));
    }
    bool multi=false;for(const auto& m:s.ranked)multi=multi||m.runs>1;
    note_->setText(QString("NSE: 1 is a perfect match; 0 is no better than always predicting the average flow. Volume bias: positive means total flow is over-predicted.")+(multi?" Where a method has several runs, the table shows the average over those runs.":"")+QString(" Read from %1 results file(s).").arg(files));
}
