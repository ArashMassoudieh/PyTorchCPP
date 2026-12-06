// Daily rain->discharge simulation trainer (research probe; standalone, not HydroBatch). Rain-only inputs: NO observed Q input.
//   daily_simulation_trainer FAMILY(ffn|lstm) SEED STAGE(dev|confirm) DAILY.csv OUT_PREDICTIONS.csv
// Fixed recipe (frozen in CLAUDE_DAILY_SIMULATION_PLAN_20261203.md): Adam lr 2e-3, wd 1e-4, batch 128, FFN 600 epochs / LSTM 150 epochs,
// last checkpoint (no evaluation-based selection), width 32, 1 thread. dev: fit label<=2014-12-31, score 2015-01-01..2018-12-31.
// confirm: fit<=2018-12-31, score 2019-01-01..2021-12-31. The first 128 days are spin-up and never fitted or scored.
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
struct Day{std::string date;double rain=0,q=0;bool valid=false;int doy=1;};
static int doyOf(const std::string& s){int y=std::stoi(s.substr(0,4)),m=std::stoi(s.substr(5,2)),d=std::stoi(s.substr(8,2));static const int cum[]={0,31,59,90,120,151,181,212,243,273,304,334};int n=cum[m-1]+d;if(m>2&&(y%4==0&&(y%100!=0||y%400==0)))++n;return n;}
static std::vector<Day> load(const std::string& path){std::ifstream f(path);if(!f)throw std::runtime_error("Cannot open daily csv");std::string line;std::getline(f,line);std::vector<Day> out;
    while(std::getline(f,line)){if(line.empty())continue;std::vector<std::string> c;std::stringstream ss(line);std::string t;while(std::getline(ss,t,','))c.push_back(t);
        if(line.back()==',')c.push_back("");Day d;d.date=c.at(0).substr(0,10);d.rain=std::stod(c.at(1));d.valid=c.size()>2&&!c[2].empty();d.q=d.valid?std::stod(c[2]):0;d.doy=doyOf(d.date);out.push_back(d);}
    return out;}
static const double kTaus[]={.5,1,2,4,8,16,32,64,128};
struct Net:torch::nn::Module{
    bool lstm;torch::nn::Sequential ffn{nullptr};torch::nn::LSTM rnn{nullptr};torch::nn::Linear head{nullptr};
    Net(bool l,int in):lstm(l){if(!l){ffn=register_module("ffn",torch::nn::Sequential(torch::nn::Linear(in,32),torch::nn::SiLU(),torch::nn::Linear(32,32),torch::nn::SiLU(),torch::nn::Linear(32,1)));}
        else{rnn=register_module("rnn",torch::nn::LSTM(torch::nn::LSTMOptions(in,32).batch_first(true)));head=register_module("head",torch::nn::Linear(32,1));}}
    torch::Tensor forward(const torch::Tensor& x){if(!lstm)return ffn->forward(x).squeeze(-1);auto o=std::get<0>(rnn->forward(x));return head->forward(o.select(1,o.size(1)-1)).squeeze(-1);}
};
int main(int argc,char** argv){try{
    if(argc!=6)throw std::invalid_argument("Pass family seed stage daily.csv out.csv");
    const std::string family=argv[1],stage=argv[3];const int seed=std::stoi(argv[2]);const bool lstm=family=="lstm";
    if(!lstm&&family!="ffn")throw std::invalid_argument("family must be ffn or lstm");
    if(stage!="dev"&&stage!="confirm")throw std::invalid_argument("stage must be dev or confirm");
    if(std::ifstream(argv[5]).good())throw std::invalid_argument("Refusing existing output");
    torch::set_num_threads(1);torch::set_num_interop_threads(1);torch::manual_seed(seed);
    const std::string fitEnd=stage=="dev"?"2014-12-31":"2018-12-31",scoreStart=stage=="dev"?"2015-01-01":"2019-01-01",scoreEnd=stage=="dev"?"2018-12-31":"2021-12-31";
    auto days=load(argv[4]);const int n=days.size(),spin=128,seq=90;
    // exponential-kernel features (identical to daily_simulation_reference.py): 9 kernels + squares of the first 4 + annual harmonics
    std::vector<std::vector<double>> feat(n,std::vector<double>(15,0.));
    for(size_t k=0;k<9;++k){const double a=std::exp(-1./kTaus[k]);double acc=0;for(int i=0;i<n;++i){acc=a*acc+(1-a)*days[i].rain;feat[i][k]=acc;}}
    for(int i=0;i<n;++i){for(int k=0;k<4;++k)feat[i][9+k]=feat[i][k]*feat[i][k];const double w=2*M_PI*days[i].doy/365.25;feat[i][13]=std::sin(w);feat[i][14]=std::cos(w);}
    std::vector<int> fit,score;for(int i=spin;i<n;++i){if(!days[i].valid)continue;if(days[i].date<=fitEnd)fit.push_back(i);else if(days[i].date>=scoreStart&&days[i].date<=scoreEnd)score.push_back(i);}
    if(fit.empty()||score.empty())throw std::runtime_error("Empty fit or score set");
    if(stage=="dev"&&days[score.back()].date>="2019-01-01")throw std::runtime_error("Development stage may not score 2019+");
    // TRAIN-only scalers
    const int F=lstm?3:15;std::vector<double> mu(15,0.),sd(15,0.);for(int j=0;j<15;++j){for(int i:fit)mu[j]+=feat[i][j];mu[j]/=fit.size();for(int i:fit)sd[j]+=std::pow(feat[i][j]-mu[j],2);sd[j]=std::max(std::sqrt(sd[j]/fit.size()),1e-9);}
    double rm=0,rs=0;for(int i:fit)rm+=days[i].rain;rm/=fit.size();for(int i:fit)rs+=std::pow(days[i].rain-rm,2);rs=std::max(std::sqrt(rs/fit.size()),1e-9);
    double qm=0,qs=0;for(int i:fit)qm+=days[i].q;qm/=fit.size();for(int i:fit)qs+=std::pow(days[i].q-qm,2);qs=std::sqrt(qs/fit.size());
    auto sample=[&](int i,float* dst){if(!lstm){for(int j=0;j<15;++j)dst[j]=(feat[i][j]-mu[j])/sd[j];return;}
        for(int t=0;t<seq;++t){const int k=i-seq+1+t;dst[t*3]=(days[k].rain-rm)/rs;dst[t*3+1]=feat[k][13];dst[t*3+2]=feat[k][14];}};
    const int per=lstm?seq*F:15;
    auto build=[&](const std::vector<int>& idx){torch::Tensor x=lstm?torch::zeros({(int64_t)idx.size(),seq,F}):torch::zeros({(int64_t)idx.size(),15});float* p=x.data_ptr<float>();for(size_t r=0;r<idx.size();++r)sample(idx[r],p+r*per);return x;};
    auto xf=build(fit),xs=build(score);torch::Tensor yf=torch::zeros({(int64_t)fit.size()});for(size_t r=0;r<fit.size();++r)yf[r]=(float)((days[fit[r]].q-qm)/qs);
    Net net(lstm,lstm?F:15);torch::optim::Adam opt(net.parameters(),torch::optim::AdamOptions(2e-3).weight_decay(1e-4));
    const int epochs=lstm?150:600,batch=128;double last=0;net.train();
    for(int e=0;e<epochs;++e){auto perm=torch::randperm(fit.size());double tot=0;int cnt=0;for(size_t s=0;s<fit.size();s+=batch){auto id=perm.slice(0,s,std::min(s+batch,fit.size()));auto x=xf.index_select(0,id),y=yf.index_select(0,id);opt.zero_grad();auto loss=torch::mse_loss(net.forward(x),y);loss.backward();opt.step();tot+=loss.item<double>()*id.size(0);cnt+=id.size(0);}last=tot/cnt;}
    net.eval();torch::NoGradGuard g;auto pred=net.forward(xs);
    std::ofstream out(argv[5]);out<<"date,observed,predicted\n"<<std::setprecision(10);
    for(size_t r=0;r<score.size();++r)out<<days[score[r]].date<<','<<days[score[r]].q<<','<<std::max(0.,(double)pred[r].item<float>()*qs+qm)<<'\n';
    out.close();std::cout<<"DONE family="<<family<<" seed="<<seed<<" stage="<<stage<<" fit_days="<<fit.size()<<" score_days="<<score.size()<<" final_train_loss_std="<<last<<"\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
