#pragma once
// Friendly, strict checker for the daily CSV used by the Forecast dialog and by loadDailyCsv.
// Format: header starting day_start_utc,rain_mm,q_mm_h (more columns allowed); one row per calendar day, no gaps or duplicates; the day is the first 10 characters (YYYY-MM-DD);
// rain a plain non-negative number; discharge empty (no observation) or a plain non-negative number. "Plain number" = digits with an optional sign, decimal point and exponent, nothing else.
// Problems are reported in plain language with line numbers (at most kMaxReported, then a count of the rest).
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
namespace hydro_daily {
struct CsvCheck{bool ok=false;std::vector<std::string> problems;size_t rows=0,rowsWithFlow=0;std::string first,last;};
inline bool plainNumber(const std::string& t,double& v){
    if(t.empty()||t.find_first_not_of("0123456789+-.eE")!=std::string::npos)return false;
    char* e=nullptr;v=std::strtod(t.c_str(),&e);return e!=t.c_str()&&*e=='\0'&&std::isfinite(v);
}
inline long long civilDayNumber(int y,int m,int d){y-=m<=2;const long long era=(y>=0?y:y-399)/400;const unsigned yoe=unsigned(y-era*400);const unsigned doy=(153*(m+(m>2?-3:9))+2)/5+d-1;return era*146097+(long long)(yoe*365+yoe/4-yoe/100+doy)-719468;}
inline bool validCivilDate(int y,int m,int d){
    if(m<1||m>12||d<1)return false;
    static const int dim[]={31,28,31,30,31,30,31,31,30,31,30,31};
    const bool leap=(y%4==0&&y%100!=0)||y%400==0;return d<=dim[m-1]+((m==2&&leap)?1:0);
}
inline CsvCheck checkDailyCsv(const std::string& path,size_t minRows=528){
    constexpr size_t kMaxReported=8;CsvCheck r;size_t extra=0;
    auto problem=[&](const std::string& m){if(r.problems.size()<kMaxReported)r.problems.push_back(m);else ++extra;};
    std::ifstream in(path);if(!in){r.problems.push_back("The file could not be opened.");return r;}
    std::string line;std::getline(in,line);if(!line.empty()&&line.back()=='\r')line.pop_back();
    if(line.rfind("day_start_utc,rain_mm,q_mm_h",0)!=0){r.problems.push_back("The first line must start with: day_start_utc,rain_mm,q_mm_h (found: \""+line.substr(0,60)+"\").");return r;}
    long long prev=0;size_t lineNo=1;bool have=false;
    while(std::getline(in,line)){
        ++lineNo;if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line.empty()){if(in.peek()==EOF)break;problem("Line "+std::to_string(lineNo)+": empty line inside the data.");continue;}
        std::vector<std::string> f;size_t s=0;for(size_t i=0;i<=line.size();++i)if(i==line.size()||line[i]==','){f.push_back(line.substr(s,i-s));s=i+1;}
        const std::string where="Line "+std::to_string(lineNo)+": ";
        if(f.size()<3){problem(where+"expected at least 3 columns (day, rain, flow).");continue;}
        const std::string& d=f[0];auto dig=[&](size_t i){return d.size()>i&&d[i]>='0'&&d[i]<='9';};
        if(d.size()<10||!dig(0)||!dig(1)||!dig(2)||!dig(3)||d[4]!='-'||!dig(5)||!dig(6)||d[7]!='-'||!dig(8)||!dig(9)||(d.size()>10&&d[10]!=' '&&d[10]!='T')){problem(where+"the day \""+d.substr(0,30)+"\" must start with YYYY-MM-DD.");continue;}
        const int y=std::stoi(d.substr(0,4)),m=std::stoi(d.substr(5,2)),dd=std::stoi(d.substr(8,2));
        if(!validCivilDate(y,m,dd)){problem(where+d.substr(0,10)+" is not a real calendar date.");continue;}
        const long long dn=civilDayNumber(y,m,dd);
        if(have&&dn!=prev+1){problem(where+(dn==prev?"duplicate day ":(dn<prev?"day out of order ":"missing day(s) before "))+d.substr(0,10)+" (one row per day, no gaps).");}
        prev=dn;have=true;if(r.first.empty())r.first=d.substr(0,10);r.last=d.substr(0,10);++r.rows;
        double v;
        if(!plainNumber(f[1],v))problem(where+"rain \""+f[1].substr(0,20)+"\" is not a plain number.");else if(v<0)problem(where+"rain is negative.");
        if(!f[2].empty()){if(!plainNumber(f[2],v))problem(where+"flow \""+f[2].substr(0,20)+"\" is not a plain number (leave it empty if there is no observation).");else if(v<0)problem(where+"flow is negative.");else ++r.rowsWithFlow;}
    }
    if(r.rows<minRows)problem("The file has "+std::to_string(r.rows)+" days; at least "+std::to_string(minRows)+" are needed (about 1.5 years, so the model can warm up and be tested).");
    if(extra)r.problems.push_back("...and "+std::to_string(extra)+" more problem(s).");
    r.ok=r.problems.empty();return r;
}
}
