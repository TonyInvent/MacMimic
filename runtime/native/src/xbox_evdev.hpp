#pragma once
#include "policy_gamepad.hpp"
#include <linux/input.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <array>
#include <cerrno>

namespace sprite_policy {
// The Bluetooth Series controller's generic HID report maps RX to ABS_Z and LT to ABS_BRAKE.
class XboxEvdev {
  struct Axis { unsigned code, slot; input_absinfo range{}; };
  std::array<Axis,4> axes_{{{ABS_X,0},{ABS_Y,1},{ABS_Z,2},{ABS_BRAKE,5}}};
  using KeyBits = std::array<unsigned char,KEY_MAX/8+1>;
  static bool pressed(const KeyBits& bits,unsigned code) {
    return (bits[code/8] & (1u << (code%8))) != 0;
  }
  static void axis_event(GamepadPermission& input,const Axis& axis,int value,bool initial) {
    const double span=double(axis.range.maximum)-axis.range.minimum;
    const double normalized=2.*(double(value)-axis.range.minimum)/span-1.;
    input.event(axis.slot,std::clamp(normalized,-1.,1.),initial);
  }
public:
  void initialize(int fd,GamepadPermission& input,GamepadDisableCombo& combo) {
    input_id id{};
    KeyBits keys{};
    if(ioctl(fd,EVIOCGID,&id)<0 || id.bustype!=BUS_BLUETOOTH || id.vendor!=0x045e ||
       id.product!=0x0b13 || ioctl(fd,EVIOCGBIT(EV_KEY,sizeof(keys)),keys.data())<0 ||
       !pressed(keys,BTN_TL) || !pressed(keys,BTN_TR))
      throw std::runtime_error("Unsupported Xbox evdev identity or bumper map");
    for(auto& axis:axes_) {
      if(ioctl(fd,EVIOCGABS(axis.code),&axis.range)<0 || axis.range.maximum<=axis.range.minimum)
        throw std::runtime_error("Missing Xbox evdev axis range");
      axis_event(input,axis,axis.range.value,true);
    }
    if(ioctl(fd,EVIOCGKEY(sizeof(keys)),keys.data())<0)
      throw std::runtime_error("Cannot read initial Xbox evdev bumper state");
    combo.event(true,pressed(keys,BTN_TL),true);
    combo.event(false,pressed(keys,BTN_TR),true);
  }
  bool drain(int fd,GamepadPermission& input,GamepadDisableCombo& combo) const {
    for(int i=0;i<256;++i) {
      input_event event{};
      const auto bytes=read(fd,&event,sizeof(event));
      if(bytes<0 && (errno==EAGAIN || errno==EWOULDBLOCK))return true;
      if(bytes!=sizeof(event) || (event.type==EV_SYN && event.code==SYN_DROPPED))return false;
      if(event.type==EV_ABS) {
        for(const auto& axis:axes_)
          if(event.code==axis.code)axis_event(input,axis,event.value,false);
      } else if(event.type==EV_KEY && (event.code==BTN_TL || event.code==BTN_TR)) {
        combo.event(event.code==BTN_TL,event.value!=0,false);
      }
    }
    return false; // Discard a backlogged stream and require a fresh permission sequence.
  }
};
}
