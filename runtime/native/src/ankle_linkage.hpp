// OpenSprite geometry from nablamimic-open-sprite-sim2real/runtime/native.
// Raw A/B encoder radians already include the crank convention. Do not
// subtract the legacy linear fit's motor_zero_rad from these measurements.
#pragma once
#include <cstdint>
#include <array>
#include <cmath>
#include <stdexcept>

// Generated from FreeCAD by calibration/extract_freecad.py. Lengths in mm.
namespace ankle {
struct Link { double cx,cy,cz, ry,rz, fx,fy,fz, length; };
inline constexpr Link links[4] = {
    {25.5500000000, -0.0000000000, 125.0000000000, 20.0000000000, -0.0000092593, 25.5000000000, 20.0000000000, -10.0000000000, 135.0000000000}, // LEFT A
    {25.5500000000, 0.0000000000, 65.0000000000, -20.0000000000, -0.0000166667, 25.5000000000, -20.0000000000, -10.0000000000, 75.0000000000}, // LEFT B
    {25.5500000000, 0.0000000000, 125.0000000000, -20.0000000000, -0.0000092593, 25.5000000000, -20.0000000000, -10.0000000000, 135.0000000000}, // RIGHT A
    {25.5500000000, 0.0000000000, 65.0000000000, 20.0000000000, -0.0000166667, 25.5000000000, 20.0000000000, -10.0000000000, 75.0000000000}, // RIGHT B
};
}
namespace ankle {
constexpr int joint(int side) { return side ? 10 : 4; }
constexpr int motor(int side) { return side ? 12 : 4; }
struct Vec { double x, y; };
struct Matrix {
    double a,b,c,d;
    Vec apply(Vec v) const { return {a*v.x+b*v.y,c*v.x+d*v.y}; }
    Vec transpose(Vec v) const { return {a*v.x+c*v.y,b*v.x+d*v.y}; }
    Matrix inverse() const {
        const double det=a*d-b*c;
        if (!std::isfinite(det) || std::abs(det)<1e-8)
            throw std::runtime_error("Invalid ankle Jacobian");
        return {d/det,-b/det,-c/det,a/det};
    }
};
struct State { Vec value; Matrix derivative; };

// Local frame at the pitch/roll intersection. CAD lengths are in mm.
// The foot moves by Ry(pitch) Rx(roll). Positive encoder angle rotates
// the corresponding neutral crank about -X on both sides.
struct Point {
    double x,y,z;
    Point operator-(Point b) const { return {x-b.x,y-b.y,z-b.z}; }
    double dot(Point b) const { return x*b.x+y*b.y+z*b.z; }
};
struct Anchor { Point a,dp,dr; };
struct Foot {
    double cp,sp,cr,sr;
    explicit Foot(Vec q):cp(std::cos(q.x)),sp(std::sin(q.x)),
                         cr(std::cos(q.y)),sr(std::sin(q.y)) {}
    Anchor operator()(const Link& l) const {
        const double y=cr*l.fy-sr*l.fz, z=sr*l.fy+cr*l.fz;
        const Point a{cp*l.fx+sp*z,y,-sp*l.fx+cp*z};
        return {a,{a.z,0.,-a.x},{sp*y,-z,cp*y}};
    }
};
struct Crank { Point p,du; };
inline Crank crank(const Link& l,double u) {
    const double c=std::cos(u),s=std::sin(u);
    const double y=l.ry*c+l.rz*s,z=l.rz*c-l.ry*s;
    return {{l.cx,l.cy+y,l.cz+z},{0.,z,-y}};
}

// F=(|p-a|^2-L^2)/(2L). The two rows of H=-dF/dq and the diagonal
// D=dF/du give G=du/dq=D^-1 H on the neutral assembly branch.
struct Row { double residual,dp,dr,du; };
inline Row closure(const Link& l,const Anchor& a,const Crank& c) {
    const auto d=c.p-a.a;
    return {(d.dot(d)-l.length*l.length)/(2*l.length),
            d.dot(a.dp)/l.length,d.dot(a.dr)/l.length,d.dot(c.du)/l.length};
}
inline Matrix jacobian(const Link* l,const Row& a,const Row& b) {
    if (!(a.du*l[0].ry < -1.e-7 && b.du*l[1].ry < -1.e-7))
        throw std::runtime_error("Singular or opposite ankle assembly");
    const Matrix g{a.dp/a.du,a.dr/a.du,b.dp/b.du,b.dr/b.du};
    const double norm2=g.a*g.a+g.b*g.b+g.c*g.c+g.d*g.d;
    if (!(std::abs(g.a*g.d-g.b*g.c)>1e-8*norm2))
        throw std::runtime_error("Singular ankle transmission");
    return g;
}
inline const Link* pair(int side,Vec x) {
    if ((side!=0 && side!=1) || !std::isfinite(x.x) || !std::isfinite(x.y))
        throw std::runtime_error("Invalid ankle input");
    return links+2*side;
}

// Solve A cos(u) + B sin(u) = C analytically. Select the solution
// continuously connected to zero, including the measured crank offset.
inline double angle(const Link& l,const Anchor& foot) {
    const Point v=foot.a-Point{l.cx,l.cy,l.cz};
    const double a=v.y*l.ry+v.z*l.rz, b=v.y*l.rz-v.z*l.ry;
    const double c=(v.dot(v)+l.ry*l.ry+l.rz*l.rz-l.length*l.length)*.5;
    const double disc=a*a+b*b-c*c;
    if (!(disc>0.)) throw std::runtime_error("Ankle pose outside rod reach");
    const double d=std::copysign(std::sqrt(disc),l.ry);
    return std::atan2(b*c-a*d,a*c+b*d);
}
inline State forward(int side,Vec q) {
    const Link* l=pair(side,q);
    const Foot foot(q);
    const auto a=foot(l[0]),b=foot(l[1]);
    const Vec u{angle(l[0],a),angle(l[1],b)};
    const auto ra=closure(l[0],a,crank(l[0],u.x));
    const auto rb=closure(l[1],b,crank(l[1],u.y));
    return {u,jacobian(l,ra,rb)};
}

// Solve both length constraints directly for measured A/B angles. No
// polynomial or affine fallback. The neutral tangent only initializes Newton.
inline State inverse(int side,Vec u) {
    const Link* l=pair(side,u);
    if (std::abs(u.x)>=3.141592653589793 || std::abs(u.y)>=3.141592653589793)
        throw std::runtime_error("Ankle angle outside encoder branch");
    const auto ca=crank(l[0],u.x),cb=crank(l[1],u.y);
    static const Matrix initial[2]={forward(0,{0.,0.}).derivative.inverse(),
                                    forward(1,{0.,0.}).derivative.inverse()};
    Vec q=initial[side].apply(u);
    for (int k=0;k<12;++k) {
        const Foot foot(q);
        const auto a=closure(l[0],foot(l[0]),ca),b=closure(l[1],foot(l[1]),cb);
        if (std::abs(a.residual)<1.e-11 && std::abs(b.residual)<1.e-11) {
            const auto g=jacobian(l,a,b);
            const double det=g.a*g.d-g.b*g.c;
            const double ref=initial[side].a*initial[side].d-initial[side].b*initial[side].c;
            if (!(det*ref>0.) || std::abs(q.x)>=1.5707963267948966 ||
                std::abs(q.y)>=1.5707963267948966)
                throw std::runtime_error("Ankle pose outside neutral branch");
            return {q,g.inverse()};
        }
        const auto step=Matrix{a.dp,a.dr,b.dp,b.dr}.inverse().apply({a.residual,b.residual});
        q.x+=step.x; q.y+=step.y;
    }
    throw std::runtime_error("Ankle rod closure did not converge");
}


// The fixed slices above apply only to reviewed motors.tsv and the V1 contract.
// Tag state packets so mixed linear/geometry processes fail before takeover.
inline std::uint64_t state_hash(std::uint64_t motors, std::uint64_t joints) {
    if (motors != 17218397699209599939ULL || joints != 17325335851961314422ULL)
        throw std::runtime_error("Geometry ankle motor or joint order mismatch");
    return motors ^ 0x47454f4d30303031ULL; // GEOM0001
}

using Blocks=std::array<Matrix,2>;
template<class Position, class Velocity, class Output>
inline Blocks feedback(Position position, Velocity velocity, Output* pos, Output* vel) {
    Blocks blocks{};
    for (int side=0;side<2;++side) {
        const int i=motor(side),j=joint(side);
        const auto s=inverse(side,{position(i),position(i+1)});
        const auto v=s.derivative.apply({velocity(i),velocity(i+1)});
        pos[j]=s.value.x; pos[j+1]=s.value.y; vel[j]=v.x; vel[j+1]=v.y;
        blocks[side]=s.derivative;
    }
    return blocks;
}

template<class Joints>
inline double effort(const Blocks& blocks,const Joints& torque,int i) {
    const int side=i>=12;
    const int j=joint(side);
    const auto t=blocks[side].transpose({torque[j],torque[j+1]});
    if (i==motor(side)) return t.x;
    if (i==motor(side)+1) return t.y;
    throw std::runtime_error("Unexpected ankle motor index");
}
} // namespace ankle
