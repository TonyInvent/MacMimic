#include "policy_gamepad_linux.hpp"
#include <iostream>
int main(int argc,char** argv){
  const bool kernel_map=argc==3 && std::string(argv[2])=="--kernel-map";
  const bool controls=argc==3 && std::string(argv[2])=="--controls";
  if(argc!=2 && !kernel_map && !controls)return 2;
  sprite_policy::LinuxGamepad pad(argv[1],controls,kernel_map || controls);
  if(controls) {
    std::cout<<"Input only. Center sticks, release and squeeze LT, then move both sticks. "
               "Release LT and hold LB+RB for three seconds to finish."<<std::endl;
    for(int i=0;i<600;++i) {
      auto s=pad.snapshot();
      if(s.button_map_fault) return 1;
      if(i%5==0) std::cout<<"connected="<<s.connected<<" permitted="<<s.permitted
        <<" LT="<<s.lt<<" forward_axis="<<s.forward<<" lateral_axis="<<s.lateral
        <<" turn_axis="<<s.turn<<std::endl;
      if(s.disable_requested){std::cout<<"DISABLE_COMBO_CONFIRMED_NO_CAN"<<std::endl;return 0;}
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return 1;
  }
  const auto begin=sprite_policy::gamepad_now();
  std::cout<<"NO CAN. Release LB/RB first, then hold BOTH continuously for3s. Timeout20s."<<std::endl;
  while(sprite_policy::gamepad_now()-begin<20000000000ULL){
    if(pad.snapshot().disable_requested){std::cout<<"DISABLE_COMBO_CONFIRMED_NO_CAN"<<std::endl;return 0;}
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::cerr<<"Combo not confirmed; no hardware accessed\n";return 1;
}
