// Friendly daily-CSV checker: each malformed case must be reported with a line number and a plain message; valid variants accepted; the REAL daily.csv accepted.
#include "../models/daily_csv_check.h"
#include <cstdio>
#include <iostream>
using namespace hydro_daily;
static int fails=0,checks=0;
static void expect(const char* name,bool ok){++checks;if(!ok){std::cerr<<"FAIL: "<<name<<"\n";++fails;}}
static std::string writeTmp(const std::string& tag,const std::string& body){const std::string p="/tmp/daily_check_"+tag+".csv";std::ofstream f(p);f<<body;return p;}
static std::string makeCsv(int days,const std::string& mutateLine="",int mutateAt=-1,bool drop=false,bool dup=false){
    std::string out="day_start_utc,rain_mm,q_mm_h,q_source,q_flag\n";long long dn=civilDayNumber(2010,1,1);
    for(int i=0;i<days;++i){
        const long long z=dn+i+719468;const long long era=(z>=0?z:z-146096)/146097;const unsigned doe=unsigned(z-era*146097);const unsigned yoe=(doe-doe/1460+doe/36524-doe/146096)/365;const long long yy=(long long)yoe+era*400;const unsigned doy=doe-(365*yoe+yoe/4-yoe/100);const unsigned mp=(5*doy+2)/153;const unsigned d=doy-(153*mp+2)/5+1;const unsigned m=mp<10?mp+3:mp-9;const int y=int(yy+(m<=2));
        char b[160];std::snprintf(b,sizeof b,"%04d-%02u-%02u 05:00:00+00:00,%.2f,%.4f,src,\n",y,m,d,(i%7)*0.9,0.05+(i%11)*0.01);
        if(i==mutateAt){if(drop)continue;if(!mutateLine.empty()){out+=mutateLine+"\n";continue;}}
        out+=b;if(i==mutateAt&&dup)out+=b;
    }
    return out;
}
static bool has(const CsvCheck& c,const std::string& frag){for(const auto& p:c.problems)if(p.find(frag)!=std::string::npos)return true;return false;}
int main(int argc,char** argv){
    { auto c=checkDailyCsv(writeTmp("ok",makeCsv(700)));expect("valid file accepted",c.ok&&c.rows==700&&c.first=="2010-01-01"&&c.rowsWithFlow==700); }
    { auto c=checkDailyCsv(writeTmp("crlf",[&]{std::string s=makeCsv(700),o;for(char ch:s){if(ch=='\n')o+='\r';o+=ch;}return o;}()));expect("CRLF accepted",c.ok); }
    { auto c=checkDailyCsv(writeTmp("short",makeCsv(300)));expect("too short reported",!c.ok&&has(c,"at least 528")); }
    { auto c=checkDailyCsv(writeTmp("hdr",std::string("date,rain,flow\n")+makeCsv(700).substr(makeCsv(700).find('\n')+1)));expect("wrong header reported",!c.ok&&has(c,"must start with: day_start_utc")); }
    { auto c=checkDailyCsv(writeTmp("junk",makeCsv(700,"2010-01-20 05:00:00+00:00,1.5abc,0.1,src,",19)));expect("trailing junk in rain reported with line",!c.ok&&has(c,"Line 21")&&has(c,"not a plain number")); }
    { auto c=checkDailyCsv(writeTmp("qjunk",makeCsv(700,"2010-01-20 05:00:00+00:00,1.0,0.1x,src,",19)));expect("junk in flow reported",!c.ok&&has(c,"flow")&&has(c,"not a plain number")); }
    { auto c=checkDailyCsv(writeTmp("neg",makeCsv(700,"2010-01-20 05:00:00+00:00,1.0,-0.2,src,",19)));expect("negative flow reported",!c.ok&&has(c,"flow is negative")); }
    { auto c=checkDailyCsv(writeTmp("negr",makeCsv(700,"2010-01-20 05:00:00+00:00,-1.0,0.2,src,",19)));expect("negative rain reported",!c.ok&&has(c,"rain is negative")); }
    { auto c=checkDailyCsv(writeTmp("dup",makeCsv(700,"",19,false,true)));expect("duplicate day reported",!c.ok&&has(c,"duplicate day")); }
    { auto c=checkDailyCsv(writeTmp("gap",makeCsv(700,"",19,true)));expect("missing day reported",!c.ok&&has(c,"missing day(s)")); }
    { auto c=checkDailyCsv(writeTmp("cal",makeCsv(700,"2010-02-30 05:00:00+00:00,1.0,0.2,src,",40)));expect("impossible calendar date reported",!c.ok&&has(c,"not a real calendar date")); }
    { auto c=checkDailyCsv(writeTmp("nan",makeCsv(700,"2010-01-20 05:00:00+00:00,nan,0.2,src,",19)));expect("nan reported",!c.ok&&has(c,"not a plain number")); }
    { auto c=checkDailyCsv(writeTmp("cols",makeCsv(700,"2010-01-20 05:00:00+00:00,1.0",19)));expect("too few columns reported",!c.ok&&has(c,"at least 3 columns")); }
    { auto c=checkDailyCsv(writeTmp("empty-q",makeCsv(700,"2010-01-20 05:00:00+00:00,1.0,,src,",19)));expect("empty flow allowed",c.ok&&c.rowsWithFlow==699); }
    { auto c=checkDailyCsv(writeTmp("day-only",[&]{std::string s=makeCsv(700),o;size_t p=0;while(true){size_t q=s.find(" 05:00:00+00:00",p);if(q==std::string::npos){o+=s.substr(p);break;}o+=s.substr(p,q-p);p=q+15;}return o;}()));expect("plain YYYY-MM-DD days accepted",c.ok); }
    { std::string many=makeCsv(700);for(int i=0;i<12;++i){size_t p=many.find("\n",many.find("\n",many.find("\n")+1)+1);many.insert(p+1,"junk,line,x\n");}auto c=checkDailyCsv(writeTmp("many",many));expect("problem list is capped with a count",!c.ok&&c.problems.size()==9&&has(c,"more problem(s)")); }
    { auto c=checkDailyCsv("/nonexistent/nope.csv");expect("missing file reported",!c.ok&&has(c,"could not be opened")); }
    if(argc>1){auto c=checkDailyCsv(argv[1]);std::cout<<"real file: ok="<<c.ok<<" rows="<<c.rows<<" first="<<c.first<<" last="<<c.last<<" withFlow="<<c.rowsWithFlow<<"\n";expect("REAL daily.csv accepted (5491 rows, 5398 with flow)",c.ok&&c.rows==5491&&c.rowsWithFlow==5398);}
    std::cout<<(fails?"FAILED ":"ALL TESTS PASSED ")<<(checks-fails)<<"/"<<checks<<"\n";return fails?1:0;
}
