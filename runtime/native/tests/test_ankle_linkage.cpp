// Offline only. Exercise the same actor conversion and CAN preview as Xbox V1.
#define main sprite_transport_main
#include "../src/sprite_can_shadow.cpp"
#undef main
#include "../src/policy_feedback.hpp"

static void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

static void grid() {
  for (int side : {0, 1}) {
    // Unloaded calibration point from NablaMimic's left/right_ankle.csv.
    auto sample = ankle::forward(side, {-.087, .262}).value;
    check(std::abs(sample.x - (side ? -.130 : -.396)) < .003 &&
          std::abs(sample.y - (side ? -.394 : -.132)) < .003, "ankle signs or dimensions");
    for (int p=0; p<=40; ++p) for (int r=0; r<=40; ++r) {
      const ankle::Vec q{-.386 + .811*p/40, -.386 + .772*r/40};
      const auto f = ankle::forward(side, q);
      const auto b = ankle::inverse(side, f.value);
      check(std::abs(b.value.x-q.x)<1e-10 && std::abs(b.value.y-q.y)<1e-10, "inverse");
      constexpr double h=1e-6;
      const auto plus=ankle::forward(side,{q.x+h,q.y-2*h}).value;
      const auto minus=ankle::forward(side,{q.x-h,q.y+2*h}).value;
      const auto v=f.derivative.apply({1.,-2.});
      check(std::abs(v.x-(plus.x-minus.x)/(2*h))<1e-6 &&
            std::abs(v.y-(plus.y-minus.y)/(2*h))<1e-6, "linkage Jacobian");
      const auto t=b.derivative.transpose({3.,4.});
      check(std::abs(t.x*v.x+t.y*v.y+5.)<1e-9, "ankle virtual work");
    }
  }
  for (double u : {3.2, 3., std::numeric_limits<double>::infinity()}) {
    bool failed=false;
    try { (void)ankle::inverse(0,{u,0.}); } catch (const std::runtime_error&) { failed=true; }
    check(failed,"invalid encoder branch accepted");
  }
  bool rejected=false;
  try { (void)ankle::state_hash(0,0); } catch (const std::runtime_error&) { rejected=true; }
  check(rejected,"unreviewed order accepted");
}

int main(int argc, char** argv) try {
  grid();
  if (argc==1) return 0;
  check(argc==3,"expected reviewed profile and kinematics paths");
  const std::string profile=argv[1];
  auto motors=load_motors(profile+"/motors.tsv");
  auto kin=load_kinematics(argv[2],motors);
  const auto limits=load_joint_safety(profile+"/joints.tsv");
  const auto hash=ordered_joint_name_hash(limits);
  check(hash==ordered_joint_name_hash(kin.joint_names),"joint order");
  check(ankle::state_hash(ordered_name_hash(motors),hash)!=ordered_name_hash(motors),"IPC binding");
  kin.geometry_ankles=true;
  use_peak_pd_command_caps(motors);
  sprite_policy::FeedbackMap actor;
  actor.geometry_ankles=true;
  actor.motor_zero=kin.motor_offset;
  std::array<double,69> sensor{};
  sensor[65]=1.;
  for (int i=0;i<31;++i) {
    std::copy_n(kin.motor_to_joint[i].begin(),31,actor.motor_to_joint.begin()+31*i);
    sensor[i]=motors[i].last_position=kin.motor_offset[i];
  }
  IpcSocket ipc;
  ipc.has_target=true;
  double q_error=0.,v_error=0.,peak=0.;
  int frames=0;
  // Each row contains q, dq, actor target, Kp and Kd in contract order.
  std::array<double,155> row{};
  while (std::cin.peek()!=EOF) {
    check(bool(std::cin.read(reinterpret_cast<char*>(row.data()),sizeof(row))),"truncated input");
    for (double x:row) check(std::isfinite(x),"invalid input");
    for (int s : {0,1}) {
      int j=ankle::joint(s), m=ankle::motor(s);
      const auto f=ankle::forward(s,{row[j],row[j+1]});
      const auto v=f.derivative.apply({row[31+j],row[32+j]});
      sensor[m]=motors[m].last_position=f.value.x;
      sensor[m+1]=motors[m+1].last_position=f.value.y;
      sensor[31+m]=motors[m].last_velocity=v.x;
      sensor[32+m]=motors[m+1].last_velocity=v.y;
    }
    const auto body=actor.convert(sensor);
    std::array<double,31> q{},dq{};
    measured_joints(motors,kin,q,dq);
    for (int j : {4,5,10,11}) {
      check(body[j]==q[j] && body[31+j]==dq[j],"actor and CAN disagree");
      q_error=std::max(q_error,std::abs(q[j]-row[j]));
      v_error=std::max(v_error,std::abs(dq[j]-row[31+j]));
      ipc.latest_target.position_rad[j]=std::clamp(row[62+j],limits[j].position_min,limits[j].position_max);
      ipc.latest_target.kp[j]=row[93+j];
      ipc.latest_target.kd[j]=row[124+j];
    }
    preview_final_motor_commands(motors,ipc,kin,false,true,true);
    // This fixture stays below paired saturation. Recover the requested joint
    // torques independently from the actual motor preview using G transpose.
    for (int s : {0,1}) {
      const int j=ankle::joint(s), m=ankle::motor(s);
      const auto g=ankle::forward(s,{q[j],q[j+1]}).derivative;
      const auto joint=g.transpose({motors[m].preview_feedforward_torque,
                                    motors[m+1].preview_feedforward_torque});
      const auto pd=[&](int i) {
        const double effort=row[93+i]*(ipc.latest_target.position_rad[i]-row[i])-row[124+i]*row[31+i];
        return std::clamp(effort,-kin.joint_effort_limit[i],kin.joint_effort_limit[i]);
      };
      check(std::abs(joint.x-pd(j))<1e-8 && std::abs(joint.y-pd(j+1))<1e-8,"ankle torque mapping");
    }
    for (int m : {4,5,12,13}) {
      auto& motor=motors[m];
      check(motor.preview_kp==0. && motor.preview_kd==0.,"unexpected drive PD");
      (void)protected_policy_payload(motor,false,true);
      peak=std::max(peak,std::abs(motor.preview_feedforward_torque));
    }
    ++frames;
  }
  check(frames==1700 && peak>0. && q_error<1e-9 && v_error<1e-8,"ankle replay failed");
  std::cout<<"{\"frames\":"<<frames<<",\"max_position_error_rad\":"<<q_error
           <<",\"max_velocity_error_rad_s\":"<<v_error<<",\"peak_preview_nm\":"<<peak<<"}\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
