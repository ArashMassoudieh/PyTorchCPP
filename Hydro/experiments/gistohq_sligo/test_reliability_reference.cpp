#include "hydrofusion_reliability_reference.h"
#include <iostream>
using namespace hydrofusion;
int main(){int n=0;auto check=[&](bool ok){if(!ok)throw std::runtime_error("Reliability gate assertion");++n;};CausalPhysicalOriginContext c;c.origin_x=100;c.rainfall_valid_end_x=99;c.rainfall_release_x=100;c.current_hour_mean=2;c.next_hour_mean=3;c.segment_age_hours=5;
 auto a=reliabilityAnchoredReference(2,1,c);check(a.value==3&&a.weight==1);c.current_hour_mean=9;c.next_hour_mean=11;auto b=reliabilityAnchoredReference(1,1,c);check(std::abs(b.value-1.4)<1e-14&&std::abs(b.weight-.2)<1e-14);c.current_hour_mean=1;c.next_hour_mean=0;check(reliabilityAnchoredReference(0,1,c).value==0);
 const double huge=std::numeric_limits<double>::max();c.current_hour_mean=c.next_hour_mean=huge;auto stable=reliabilityAnchoredReference(huge,huge,c);check(stable.value==huge&&stable.weight==1);
 for(int bad=0;bad<7;++bad){auto x=c;double q=1,ref=1;if(bad==0)ref=0;if(bad==1)ref=std::numeric_limits<double>::quiet_NaN();if(bad==2)q=-1;if(bad==3)x.current_hour_mean=std::numeric_limits<double>::infinity();if(bad==4)x.origin_x=kSealStartX;if(bad==5){q=huge;ref=huge;x.current_hour_mean=0;x.next_hour_mean=huge;}if(bad==6)x.rainfall_release_x=101;bool rejected=false;try{reliabilityAnchoredReference(q,ref,x);}catch(const std::exception&){rejected=true;}check(rejected);}
 std::cout<<"PASS "<<n<<" reliability reference checks\n";
}
