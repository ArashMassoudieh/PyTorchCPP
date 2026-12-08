// Plain-language check of an hourly package folder: positive control on a tiny valid package plus every failure the user can realistically cause.
#include "../models/hourly_package_check.h"
#include <filesystem>
#include <fstream>
#include <iostream>
namespace fs=std::filesystem;
static int fails=0,checks=0;
static void expect(const char* name,bool ok){++checks;if(!ok){std::cerr<<"FAIL: "<<name<<"\n";++fails;}}
static bool says(const hydro_hourly::PackageCheck& c,const char* k){for(const auto& p:c.problems)if(p.find(k)!=std::string::npos)return true;return false;}
static void makePackage(const fs::path& root,bool withDischarge=true,bool withManifest=true){
    fs::remove_all(root);fs::create_directories(root/"observations");
    if(withManifest)std::ofstream(root/"manifest.json")<<R"({"schema_name":"HydroPINNExport","schema_version":"1.2","profile":"water-balance-v1","site_id":"demo","study_start":"2024-01-01T00:00:00Z","study_end":"2024-01-01T01:00:00Z","catchment_area_m2":1000000})";
    std::ofstream(root/"variables.json")<<R"([{"name":"PRECTOTCORR","units":["mm/day"]},{"name":"T2M","units":["C"]},{"name":"RH2M","units":["%"]},{"name":"WS2M","units":["m/s"]},{"name":"ALLSKY_SFC_SW_DWN","units":["MJ/hr"]},{"name":"EVPTRNS","units":["MJ/m^2/day"]})"<<(withDischarge?R"(,{"name":"00060","units":["ft3/s"]})":"")<<"]";
    std::ofstream(root/"observations/temporal_1.csv")<<"timestamp,PRECTOTCORR,T2M,RH2M,WS2M,ALLSKY_SFC_SW_DWN\n2024-01-01T00:00:00Z,24,10,50,2,1\n2024-01-01T01:00:00Z,48,11,51,3,2\n";
    std::ofstream(root/"observations/temporal_2.csv")<<"timestamp,EVPTRNS\n2024-01-01T00:00:00Z,58.8\n";
    if(withDischarge){std::ofstream d(root/"observations/temporal_3.csv");d<<"timestamp,00060\n";for(int m=0;m<120;m+=5){const int h=m/60,w=m%60;d<<"2024-01-01T0"<<h<<':'<<(w<10?"0":"")<<w<<":00Z,10\n";}}
}
int main(){
    using namespace hydro_hourly;const fs::path root="/tmp/hourly_package_check_test";
    makePackage(root);{auto c=checkHourlyPackage(root.string());expect("valid package accepted",c.ok&&c.problems.empty());expect("valid package: 2 usable hours, dates reported",c.usableHours==2&&c.first=="2024-01-01 00:00 UTC"&&c.last=="2024-01-01 01:00 UTC");expect("tiny package carries a 'less than one year' notice",c.notices.size()==1&&c.notices[0].find("less than one year")!=std::string::npos);}
    {auto c=checkHourlyPackage("/tmp/hourly_package_check_test_does_not_exist");expect("missing folder: plain message",!c.ok&&says(c,"does not exist")&&!says(c,"GIStoOHQ package directory"));}
    {const fs::path f="/tmp/hourly_package_check_a_file.txt";std::ofstream(f)<<"x";auto c=checkHourlyPackage(f.string());expect("a file instead of a folder",!c.ok&&says(c,"a file, not a folder"));}
    makePackage(root,true,false);{auto c=checkHourlyPackage(root.string());expect("no manifest.json: says so and how to fix",!c.ok&&says(c,"no manifest.json")&&says(c,"package folder itself"));}
    makePackage(root,false);{auto c=checkHourlyPackage(root.string());expect("package without observed flow is refused in plain words",!c.ok&&c.problems.size()==1&&(says(c,"observed streamflow")||says(c,"observed")));}
    makePackage(root);fs::remove_all(root/"observations");{auto c=checkHourlyPackage(root.string());expect("no data files: plain message",!c.ok&&says(c,"no data files")&&!c.technical.empty());}
    makePackage(root);std::ofstream(root/"manifest.json")<<R"({"schema_name":"SomethingElse"})";{auto c=checkHourlyPackage(root.string());expect("wrong kind of package: not silently accepted",!c.ok&&!c.problems.empty());}
    makePackage(root);std::ofstream(root/"manifest.json")<<R"({"schema_name":"HydroPINNExport","schema_version":"1.2","profile":"water-balance-v1","site_id":"d","study_start":"yesterday","study_end":"2024-01-01T01:00:00Z","catchment_area_m2":1000000})";{auto c=checkHourlyPackage(root.string());expect("bad date in manifest: plain message",!c.ok&&says(c,"not a valid UTC date-time"));}
    expect("friendlyReason fallback keeps the original text",friendlyReason("odd failure").find("odd failure")!=std::string::npos);
    std::cout<<(fails?"FAILED ":"ALL TESTS PASSED ")<<(checks-fails)<<"/"<<checks<<"\n";return fails?1:0;
}
