#include "method_results_dialog.h"
#include "models/method_ranking.h"
#include "models/method_comparison_cohort.h"
#include <QFileInfo>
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
    intro_=new QLabel("<h2>Which method works best?</h2>Scores are ranked only after dataset, training period, evaluation support and paired seeds match. The table shows mean per-run scores, not ensemble skill.",this);intro_->setWordWrap(true);layout->addWidget(intro_);
    headline_=new QLabel(this);headline_->setObjectName("HeadlineLabel");headline_->setWordWrap(true);headline_->setTextFormat(Qt::RichText);layout->addWidget(headline_);
    hybrid_=new QLabel(this);hybrid_->setObjectName("HybridLabel");hybrid_->setWordWrap(true);layout->addWidget(hybrid_);
    caution_=new QLabel(this);caution_->setObjectName("CautionLabel");caution_->setWordWrap(true);layout->addWidget(caution_);
    table_=new QTableWidget(0,8,this);table_->setObjectName("MethodTable");table_->setHorizontalHeaderLabels({"Rank","Method","Type","Runs","NSE","R²","Volume bias %","Rating"});
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);table_->setSelectionBehavior(QAbstractItemView::SelectRows);table_->horizontalHeader()->setStretchLastSection(true);table_->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);layout->addWidget(table_);
    note_=new QLabel(this);note_->setObjectName("NoteLabel");note_->setWordWrap(true);layout->addWidget(note_);
    auto* close=new QPushButton("Close",this);connect(close,&QPushButton::clicked,this,&QDialog::accept);layout->addWidget(close);
}
void MethodResultsDialog::loadFolder(const QString& folder){
    struct Acc{double nse=0,r2=0,pbias=0;int n=0;};std::map<std::string,Acc> acc;int files=0;QString cohort,problem;std::map<std::string,QString> recipes;std::map<std::string,QSet<int>> seeds;
    QDirIterator it(folder,{"metrics.csv"},QDir::Files,QDirIterator::Subdirectories);
    while(it.hasNext()&&files<500){
        const QString filePath=it.next();const auto evidence=hydro_methods::comparisonEvidence(QFileInfo(filePath).absolutePath());
        if(!evidence.ok){problem=evidence.reason;break;}
        if(!cohort.isEmpty()&&cohort!=evidence.key){problem="This folder mixes datasets, training periods or scoring support. Choose one matched comparison cohort.";break;}cohort=evidence.key;
        QFile f(filePath);if(!f.open(QIODevice::ReadOnly))continue;++files;
        const auto head=QString::fromUtf8(f.readLine()).trimmed().split(',');const int cA=head.indexOf("approach"),cN=head.indexOf("nse"),cC=head.indexOf("correlation"),cP=head.indexOf("pbias"),cS=head.indexOf("success");
        if(cA<0||cN<0){problem="Missing method/NSE columns in a metrics file.";break;}
        while(!f.atEnd()){
            const auto row=QString::fromUtf8(f.readLine()).trimmed().split(',');if(row.size()<=std::max({cA,cN})){problem="Malformed metrics row.";break;}
            if(cS>=0&&cS<row.size()&&row[cS]!="1")continue;
            bool ok=false;const double nse=row[cN].toDouble(&ok);if(!ok||!std::isfinite(nse)){problem="Invalid NSE in a metrics file.";break;}
            double r=NAN,pb=NAN;
            if(cC>=0&&cC<row.size()&&!row[cC].isEmpty()){r=row[cC].toDouble(&ok);if(!ok||!std::isfinite(r)||std::fabs(r)>1){problem="Invalid correlation in a metrics file.";break;}}
            if(cP>=0&&cP<row.size()&&!row[cP].isEmpty()){pb=row[cP].toDouble(&ok);if(!ok||!std::isfinite(pb)){problem="Invalid volume bias in a metrics file.";break;}}
            if(row[cA]!=evidence.approach||std::fabs(nse-evidence.nse)>1e-9||(std::isfinite(r)&&(!std::isfinite(evidence.r2)||std::fabs(r*r-evidence.r2)>1e-9))||(std::isfinite(pb)&&std::fabs(pb-evidence.pbias)>1e-9)){problem="Metrics disagree with the saved evaluation predictions; no winner is reported.";break;}
            const auto approach=row[cA].toStdString();
            if((recipes.count(approach)&&recipes[approach]!=evidence.recipe)||seeds[approach].contains(evidence.seed)){problem="Duplicate seed or mixed settings for one method; no winner is reported.";break;}
            recipes[approach]=evidence.recipe;seeds[approach].insert(evidence.seed);
            auto& a=acc[row[cA].toStdString()];a.nse+=nse;a.r2+=evidence.r2;a.pbias+=evidence.pbias;++a.n;
        }
    }
    if(files==500&&it.hasNext())problem="More than 500 result files; choose a smaller, complete comparison cohort.";
    for(const auto& pair:std::vector<std::pair<std::string,std::string>>{{"ffn_causal_forecast","ffn_physical_forecast"},{"lstm_hydrofusion","lstm_physical_forecast"}}){
        if(seeds.count(pair.first)&&seeds.count(pair.second)&&seeds[pair.first]!=seeds[pair.second])problem="Plain and hybrid methods have different seed sets; choose matched runs.";}
    table_->setRowCount(0);caution_->clear();hybrid_->clear();
    if(!problem.isEmpty()){headline_->setText("<b>Comparison not verified — no winner reported.</b>");note_->setText(problem);return;}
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
