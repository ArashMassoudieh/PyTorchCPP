#pragma once
// Rain-driven daily simulation model: exponential-kernel "linear reservoir bank" + squares + annual harmonics, ridge fit.
// C++ port of experiments/gistohq_sligo/daily_simulation_reference.py (the frozen reference of the daily/monthly study).
// Rain only (no observed discharge input) => a simulation, not a forecast. Header-only, no libtorch.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace hydro_daily {
inline const std::vector<double>& kernelTaus(){static const std::vector<double> t{.5,1,2,4,8,16,32,64,128};return t;}
constexpr int kSpinUpDays=128;
inline std::vector<std::vector<double>> designMatrix(const std::vector<double>& rain,const std::vector<int>& dayOfYear){
    if(rain.size()!=dayOfYear.size())throw std::invalid_argument("rain/day-of-year length mismatch");
    const auto& taus=kernelTaus();const size_t n=rain.size(),nk=taus.size();
    std::vector<std::vector<double>> X(n,std::vector<double>(nk+4+2));
    for(size_t k=0;k<nk;++k){
        const double a=std::exp(-1./taus[k]);double acc=0;
        for(size_t i=0;i<n;++i){acc=a*acc+(1-a)*rain[i];X[i][k]=acc;}
    }
    for(size_t i=0;i<n;++i){
        for(size_t k=0;k<4;++k)X[i][nk+k]=X[i][k]*X[i][k];
        const double w=2*M_PI*dayOfYear[i]/365.25;X[i][nk+4]=std::sin(w);X[i][nk+5]=std::cos(w);
    }
    return X;
}
class DailyKernelModel{
public:
    // Fits on days with fitMask[i] && finite q[i] && i>=kSpinUpDays. Standardises with fit-window mean / population std.
    void fit(const std::vector<double>& rain,const std::vector<int>& dayOfYear,const std::vector<double>& q,const std::vector<bool>& fitMask){
        if(q.size()!=rain.size()||fitMask.size()!=rain.size())throw std::invalid_argument("series length mismatch");
        const auto X=designMatrix(rain,dayOfYear);const size_t p=X[0].size();std::vector<size_t> rows;
        for(size_t i=kSpinUpDays;i<rain.size();++i)if(fitMask[i]&&std::isfinite(q[i]))rows.push_back(i);
        if(rows.size()<p+10)throw std::invalid_argument("too few fit days");
        mean_.assign(p,0.);sd_.assign(p,0.);
        for(auto i:rows)for(size_t j=0;j<p;++j)mean_[j]+=X[i][j];
        for(auto& m:mean_)m/=rows.size();
        for(auto i:rows)for(size_t j=0;j<p;++j)sd_[j]+=(X[i][j]-mean_[j])*(X[i][j]-mean_[j]);
        for(auto& s:sd_){s=std::sqrt(s/rows.size());if(s<=0)s=1;}
        const size_t m=p+1;std::vector<std::vector<double>> A(m,std::vector<double>(m+1,0.));
        for(auto i:rows){
            std::vector<double> z(m);for(size_t j=0;j<p;++j)z[j]=(X[i][j]-mean_[j])/sd_[j];z[p]=1.;
            for(size_t a=0;a<m;++a){for(size_t b=0;b<m;++b)A[a][b]+=z[a]*z[b];A[a][m]+=z[a]*q[i];}
        }
        for(size_t a=0;a<p;++a)A[a][a]+=1e-3*rows.size();   // ridge on features, not the intercept
        weights_=solve(A);fitted_=true;
    }
    std::vector<double> predict(const std::vector<double>& rain,const std::vector<int>& dayOfYear) const{
        if(!fitted_)throw std::logic_error("model not fitted");
        const auto X=designMatrix(rain,dayOfYear);const size_t p=weights_.size()-1;std::vector<double> out(rain.size());
        for(size_t i=0;i<rain.size();++i){double v=weights_[p];for(size_t j=0;j<p;++j)v+=weights_[j]*(X[i][j]-mean_[j])/sd_[j];out[i]=std::max(0.,v);}
        return out;
    }
private:
    static std::vector<double> solve(std::vector<std::vector<double>> A){
        const size_t m=A.size();
        for(size_t c=0;c<m;++c){
            size_t piv=c;for(size_t r=c+1;r<m;++r)if(std::fabs(A[r][c])>std::fabs(A[piv][c]))piv=r;
            if(std::fabs(A[piv][c])<1e-12)throw std::runtime_error("singular normal equations");
            std::swap(A[c],A[piv]);
            for(size_t r=0;r<m;++r){if(r==c)continue;const double f=A[r][c]/A[c][c];for(size_t k=c;k<=m;++k)A[r][k]-=f*A[c][k];}
        }
        std::vector<double> w(m);for(size_t i=0;i<m;++i)w[i]=A[i][m]/A[i][i];return w;
    }
    std::vector<double> mean_,sd_,weights_;bool fitted_=false;
};
}
