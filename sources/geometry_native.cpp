// Full three-iteration rigid-root solver. No BLAS, threads or fast-math.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BoolArr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

static void mm(const double* a, const double* b, double* out) {
    double r[9] = {};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k) r[i*3+j]+=a[i*3+k]*b[k*3+j];
    std::copy(r,r+9,out);
}
static void skew(const double* p,double* s) {
    double a[9]={0,-p[2],p[1],p[2],0,-p[0],-p[1],p[0],0}; std::copy(a,a+9,s);
}
static double norm3(const double* p) { return std::sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]); }
static void exp3(const double* w,double* out) {
    double th=norm3(w), k[3], s[9], s2[9];
    for(int i=0;i<3;++i) k[i]=th<1e-12?w[i]:w[i]/th;
    skew(k,s); mm(s,s,s2);
    for(int i=0;i<9;++i) out[i]=(i%4==0?1.:0.)+(th<1e-12?s[i]:std::sin(th)*s[i]+(1-std::cos(th))*s2[i]);
}
static bool lu6(double* h,double* g,double* x) {
    // Partial-pivot LU; damping and failure semantics match reference.
    for(int k=0;k<6;++k) {
        int pivot=k;
        for(int i=k+1;i<6;++i) if(std::abs(h[i*6+k])>std::abs(h[pivot*6+k])) pivot=i;
        if(h[pivot*6+k]==0.) return false;
        if(pivot!=k) { for(int j=0;j<6;++j) std::swap(h[k*6+j],h[pivot*6+j]); std::swap(g[k],g[pivot]); }
        for(int i=k+1;i<6;++i) {
            double f=h[i*6+k]/h[k*6+k];
            for(int j=k+1;j<6;++j) h[i*6+j]-=f*h[k*6+j];
            g[i]-=f*g[k];
        }
    }
    for(int i=5;i>=0;--i) { double v=g[i]; for(int j=i+1;j<6;++j) v-=h[i*6+j]*x[j]; x[i]=v/h[i*6+i]; }
    return true;
}

static py::tuple solve(Arr points,Arr uv,Arr score,BoolArr valid,Arr camera_r,Arr camera_t,
                       Arr intrinsics,Arr r0,Arr t0,int iters,double huber,double rs,double ts,
                       double damping,double max_t,double max_r_deg) {
    if(points.ndim()!=2 || points.shape(0)!=21 || points.shape(1)!=3 || uv.ndim()!=3 ||
       uv.shape(0)!=2 || uv.shape(1)!=21 || uv.shape(2)!=2 || score.ndim()!=2 ||
       score.shape(0)!=2 || score.shape(1)!=21 || valid.ndim()!=2 || valid.shape(0)!=2 || valid.shape(1)!=21 ||
       camera_r.size()!=18 || camera_t.size()!=6 || intrinsics.size()!=4 || r0.size()!=9 || t0.size()!=3)
        throw std::invalid_argument("root solver requires 21 joints and two eyes");
    std::array<double,63> P; std::array<double,84> obs; std::array<double,42> weights;
    std::array<double,18> cr; std::array<double,6> ct; std::array<double,4> intr;
    std::array<bool,42> mask;
    std::copy(points.data(),points.data()+63,P.begin()); std::copy(uv.data(),uv.data()+84,obs.begin());
    std::copy(score.data(),score.data()+42,weights.begin()); std::copy(camera_r.data(),camera_r.data()+18,cr.begin());
    std::copy(camera_t.data(),camera_t.data()+6,ct.begin()); std::copy(intrinsics.data(),intrinsics.data()+4,intr.begin());
    double R[9], t[3]; std::copy(r0.data(),r0.data()+9,R); std::copy(t0.data(),t0.data()+3,t);
    int residual_count=0, distinct=0, iterations=0;
    bool seen[21]={}, attempted=false, failed=false, converged=false;
    const char* reason=nullptr;
    double first=0, final=0, last=0;
    bool have_first=false, have_final=false, have_last=false;
    for(int i=0;i<42;++i) {
        mask[i]=valid.data()[i] && std::isfinite(obs[i*2]) && std::isfinite(obs[i*2+1]);
        if(mask[i]) { ++residual_count; seen[i%21]=true; }
    }
    for(bool v:seen) distinct+=v;
    {
        py::gil_scoped_release release;
        if(residual_count==0) reason="insufficient_observation";
        else if(distinct<4) reason="insufficient_distinct_joints";
        else {
            attempted=true;
            const double max_r=max_r_deg*std::acos(-1.)/180.;
            for(int it=0;it<iters;++it) {
                double H[36]={}, g[6]={}, sum_r=0, sum_w=0;
                int used=0;
                for(int e=0;e<2;++e) for(int j=0;j<21;++j) {
                    int idx=e*21+j; if(!mask[idx]) continue;
                    double q[3]={}, X[3], p[3]={};
                    for(int a=0;a<3;++a) for(int b=0;b<3;++b) q[a]+=R[a*3+b]*P[j*3+b];
                    for(int a=0;a<3;++a) X[a]=q[a]+t[a];
                    for(int a=0;a<3;++a) { p[a]=ct[e*3+a]; for(int b=0;b<3;++b) p[a]+=cr[e*9+a*3+b]*X[b]; }
                    if(!(p[2]>1e-4)) continue;
                    ++used;
                    double z=p[2], residual[2]={intr[0]*p[0]/z+intr[2]-obs[idx*2],intr[1]*p[1]/z+intr[3]-obs[idx*2+1]};
                    double duv[6]={intr[0]/z,0,-intr[0]*p[0]/(z*z),0,intr[1]/z,-intr[1]*p[1]/(z*z)};
                    double S[9], rot[9]; skew(q,S); mm(cr.data()+e*9,S,rot);
                    sum_r+=weights[idx]*(residual[0]*residual[0]+residual[1]*residual[1]); sum_w+=weights[idx];
                    for(int axis=0;axis<2;++axis) {
                        double J[6]={};
                        for(int a=0;a<3;++a) for(int b=0;b<3;++b) {
                            J[a]-=duv[axis*3+b]*rot[b*3+a]*rs;
                            J[a+3]+=duv[axis*3+b]*cr[e*9+b*3+a]*ts;
                        }
                        double r=residual[axis], absr=std::abs(r);
                        double w=weights[idx]*(absr<=huber?1.:huber/std::max(absr,1e-9));
                        double sw=std::sqrt(std::max(w,0.));
                        for(double &v:J) v*=sw;
                        for(int a=0;a<6;++a) { g[a]+=J[a]*(r*sw); for(int b=0;b<6;++b) H[a*6+b]+=J[a]*J[b]; }
                    }
                }
                if(used==0) { reason="all_points_behind_camera"; break; }
                if(used<2) { reason="insufficient_observation"; break; }
                if(it==0) { first=std::sqrt(sum_r/std::max(sum_w,1e-12)); have_first=true; }
                for(int a=0;a<6;++a) { H[a*6+a]+=damping; g[a]=-g[a]; }
                double delta[6]={};
                if(!lu6(H,g,delta)) { failed=true; reason="linear_solve_failed"; break; }
                bool finite=true; for(double v:delta) finite=finite&&std::isfinite(v);
                if(!finite) { failed=true; reason="non_finite_update"; break; }
                double dw[3],dt[3]; for(int a=0;a<3;++a) { dw[a]=rs*delta[a]; dt[a]=ts*delta[a+3]; }
                double nw=norm3(dw),nt=norm3(dt);
                if(nw>max_r) for(double &v:dw) v*=max_r/nw;
                if(nt>max_t) for(double &v:dt) v*=max_t/nt;
                last=std::max(nw/max_r,nt/max_t); have_last=true;
                double dR[9]; exp3(dw,dR); mm(dR,R,R);
                for(int a=0;a<3;++a) t[a]+=dt[a];
                ++iterations;
            }
            if(iterations>0 && have_last) {
                double sum_r=0,sum_w=0; int used=0;
                for(int e=0;e<2;++e) for(int j=0;j<21;++j) {
                    int idx=e*21+j; if(!mask[idx]) continue;
                    double X[3], p[3];
                    for(int a=0;a<3;++a) { X[a]=t[a]; for(int b=0;b<3;++b) X[a]+=R[a*3+b]*P[j*3+b]; }
                    for(int a=0;a<3;++a) { p[a]=ct[e*3+a]; for(int b=0;b<3;++b) p[a]+=cr[e*9+a*3+b]*X[b]; }
                    if(!(p[2]>1e-4)) continue;
                    double u=intr[0]*p[0]/p[2]+intr[2]-obs[idx*2], v=intr[1]*p[1]/p[2]+intr[3]-obs[idx*2+1];
                    sum_r+=weights[idx]*(u*u+v*v); sum_w+=weights[idx]; ++used;
                }
                if(used) { final=std::sqrt(sum_r/std::max(sum_w,1e-12)); have_final=true; }
                converged=iterations>=iters && !failed && last<.1 && have_final && final<=(have_first?first:0.)+1e-9;
            }
        }
    }
    py::array_t<double> Rout({3,3}), tout(3);
    std::copy(R,R+9,Rout.mutable_data()); std::copy(t,t+3,tout.mutable_data());
    py::dict info;
    info["solver_attempted"]=attempted; info["solver_iterations"]=iterations;
    info["residual_point_count"]=residual_count; info["distinct_joints"]=distinct;
    info["solver_failed"]=failed; info["solver_converged"]=converged; info["solver_impl"]="native_v2";
    info["solver_skip_reason"]=reason?py::cast(reason):py::none();
    info["solver_rms_px_first"]=have_first?py::cast(first):py::none();
    info["solver_rms_px_final"]=have_final?py::cast(final):py::none();
    info["solver_last_step_norm"]=have_last?py::cast(last):py::none();
    return py::make_tuple(Rout,tout,info);
}

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<long long, py::array::c_style | py::array::forcecast>;
class Mano {
    std::vector<float> vt,sd,pd,jr,weights;
    std::array<int,16> parents;
    std::array<int,21> remap;
    std::array<int,5> tips;
    static std::vector<float> copy(FArr a, size_t n) {
        if(static_cast<size_t>(a.size())!=n) throw std::invalid_argument("invalid MANO constant size");
        return std::vector<float>(a.data(),a.data()+n);
    }
public:
    Mano(FArr v,FArr s,FArr p,FArr j,FArr w,IArr par,IArr map,IArr tip):
        vt(copy(v,778*3)),sd(copy(s,778*3*10)),pd(copy(p,135*778*3)),jr(copy(j,16*778)),weights(copy(w,778*16)) {
        if(par.size()!=16 || map.size()!=21 || tip.size()!=5) throw std::invalid_argument("invalid MANO indexing");
        for(int i=0;i<16;++i) {
            parents[i]=static_cast<int>(par.data()[i]);
            if(i>0 && (parents[i]<0 || parents[i]>=i)) throw std::invalid_argument("invalid MANO parent");
        }
        for(int i=0;i<21;++i) { remap[i]=static_cast<int>(map.data()[i]); if(remap[i]<0||remap[i]>=21) throw std::invalid_argument("invalid joint map"); }
        for(int i=0;i<5;++i) { tips[i]=static_cast<int>(tip.data()[i]); if(tips[i]<0||tips[i]>=778) throw std::invalid_argument("invalid fingertip"); }
        // Vertex-major pose basis improves locality; no values are approximated.
        std::vector<float> source=pd;
        for(int i=0;i<778*3;++i) for(int k=0;k<135;++k) pd[i*135+k]=source[k*778*3+i];
    }
    py::tuple forward(FArr beta,FArr pose,bool wrist_relative) const {
        if(beta.size()!=10 || pose.size()!=45) throw std::invalid_argument("MANO beta10/pose45 required");
        std::array<float,10> b; std::array<float,45> ang;
        std::copy(beta.data(),beta.data()+10,b.begin()); std::copy(pose.data(),pose.data()+45,ang.begin());
        py::array_t<float> verts({778,3}), joints({21,3});
        float *out=verts.mutable_data(), *jo=joints.mutable_data();
        {
            py::gil_scoped_release release;
            float shaped[778*3], rest[16*3]={}, rotations[16*9], feature[135], chain[16*16]={};
            for(int i=0;i<778*3;++i) {
                float sum=0.f; for(int k=0;k<10;++k) sum+=b[k]*sd[i*10+k]; shaped[i]=vt[i]+sum;
            }
            for(int j=0;j<16;++j) for(int c=0;c<3;++c)
                for(int v=0;v<778;++v) rest[j*3+c]+=jr[j*778+v]*shaped[v*3+c];
            // Same epsilon convention as NumPy/torch Rodrigues, including zero pose.
            for(int j=0;j<16;++j) {
                float r[3]={}; if(j>0) for(int c=0;c<3;++c) r[c]=ang[(j-1)*3+c];
                float norm=0.f; for(float x:r) norm+=(x+1e-8f)*(x+1e-8f); norm=std::sqrt(norm);
                float d[3]; for(int c=0;c<3;++c) d[c]=r[c]/norm;
                float K[9]={0.f,-d[2],d[1],d[2],0.f,-d[0],-d[1],d[0],0.f};
                float sn=std::sin(norm),cs=std::cos(norm);
                for(int a=0;a<3;++a) for(int c=0;c<3;++c) {
                    float sum=0.f; for(int k=0;k<3;++k) sum+=K[a*3+k]*K[k*3+c];
                    float value=(a==c?1.f:0.f)+sn*K[a*3+c]+(1.f-cs)*sum;
                    rotations[j*9+a*3+c]=value;
                    if(j>0) feature[(j-1)*9+a*3+c]=value-(a==c?1.f:0.f);
                }
            }
            for(int j=0;j<16;++j) {
                float local[16]={}; local[15]=1.f;
                for(int a=0;a<3;++a) {
                    for(int c=0;c<3;++c) local[a*4+c]=rotations[j*9+a*3+c];
                    local[a*4+3]=rest[j*3+a]-(j>0?rest[parents[j]*3+a]:0.f);
                }
                if(j==0) std::copy(local,local+16,chain);
                else for(int a=0;a<4;++a) for(int c=0;c<4;++c)
                    for(int k=0;k<4;++k) chain[j*16+a*4+c]+=chain[parents[j]*16+a*4+k]*local[k*4+c];
            }
            float all_joints[21*3];
            for(int j=0;j<16;++j) for(int c=0;c<3;++c) all_joints[j*3+c]=chain[j*16+c*4+3];
            for(int j=0;j<16;++j) for(int c=0;c<3;++c) {
                float offset=0.f; for(int k=0;k<3;++k) offset+=chain[j*16+c*4+k]*rest[j*3+k];
                chain[j*16+c*4+3]-=offset;
            }
            // Evaluate every vertex, not only fingertip or regressed joints.
            for(int v=0;v<778;++v) {
                float point[4]={0.f,0.f,0.f,1.f};
                for(int c=0;c<3;++c) {
                    float offset=0.f; for(int k=0;k<135;++k) offset+=feature[k]*pd[(v*3+c)*135+k];
                    point[c]=shaped[v*3+c]+offset;
                }
                for(int c=0;c<3;++c) {
                    float T[4]={};
                    for(int k=0;k<4;++k) for(int j=0;j<16;++j) T[k]+=weights[v*16+j]*chain[j*16+c*4+k];
                    float value=0.f; for(int k=0;k<4;++k) value+=T[k]*point[k]; out[v*3+c]=value;
                }
            }
            for(int j=0;j<5;++j) for(int c=0;c<3;++c) all_joints[(16+j)*3+c]=out[tips[j]*3+c];
            for(int j=0;j<21;++j) for(int c=0;c<3;++c) jo[j*3+c]=all_joints[remap[j]*3+c];
            if(wrist_relative) {
                float wrist[3]; std::copy(jo,jo+3,wrist);
                for(int v=0;v<778;++v) for(int c=0;c<3;++c) out[v*3+c]-=wrist[c];
                for(int j=0;j<21;++j) for(int c=0;c<3;++c) jo[j*3+c]-=wrist[c];
            }
        }
        return py::make_tuple(verts,joints);
    }
};

PYBIND11_MODULE(geometry_native,m) {
    m.def("solve_root",&solve);
    py::class_<Mano>(m,"Mano")
        .def(py::init<FArr,FArr,FArr,FArr,FArr,IArr,IArr,IArr>())
        .def("forward",&Mano::forward);
}
