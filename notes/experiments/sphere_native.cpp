// Experimental NumPy bindings; not a production backend.
// Links S2 (Apache-2.0), Abseil (Apache-2.0), HPGeom (GPL-3.0-or-later).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <s2/s2point_index.h>
#include <s2/s2closest_point_query.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <thread>
#include <unordered_map>
#include <vector>
extern "C" {
#include "healpix_geom.h"
}
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Rows = std::vector<int64_t>;
using Pair = std::pair<Rows, Rows>;
static void check(const Array& a) {
  if (a.ndim()!=2 || a.shape(1)!=3) throw std::invalid_argument("Expected (N,3) XYZ");
}
static py::tuple output(const std::vector<Pair>& parts) {
  size_t n=0; for (auto& p:parts) n+=p.first.size();
  py::array_t<int64_t> a(n), b(n); size_t off=0;
  for(auto& p:parts) {
    std::copy(p.first.begin(),p.first.end(),a.mutable_data()+off);
    std::copy(p.second.begin(),p.second.end(),b.mutable_data()+off);
    off+=p.first.size();
  }
  return py::make_tuple(a,b);
}
template<class F> static py::tuple batch(size_t n, int threads, F run) {
  if(threads<1) throw std::invalid_argument("threads must be positive");
  threads=std::min<size_t>(threads,std::max<size_t>(1,n));
  std::vector<Pair> parts(threads); std::vector<std::exception_ptr> errors(threads);
  {
    py::gil_scoped_release release;
    auto work=[&](int t){try {run(n*t/threads,n*(t+1)/threads,parts[t]);}
      catch(...){errors[t]=std::current_exception();}};
    if(threads==1)work(0);
    else {std::vector<std::thread> pool; for(int t=0;t<threads;++t)pool.emplace_back(work,t);
      for(auto& t:pool)t.join();}
  }
  for(auto& e:errors)if(e)std::rethrow_exception(e);
  return output(parts);
}
class S2Index {
  S2PointIndex<int64_t> index;
public:
  S2Index(Array xyz) {check(xyz); auto x=xyz.unchecked<2>();
    py::gil_scoped_release release;
    for(ssize_t i=0;i<x.shape(0);++i)index.Add(S2Point(x(i,0),x(i,1),x(i,2)),i);
  }
  py::tuple radius(Array xyz,double chord,int threads,int k=0) const {
    check(xyz); auto x=xyz.unchecked<2>();
    return batch(x.shape(0),threads,[&](size_t lo,size_t hi,Pair& p){
      S2ClosestPointQuery<int64_t> query(&index);
      query.mutable_options()->set_conservative_max_distance(S1ChordAngle::FromLength2(chord*chord));
      if(k>0)query.mutable_options()->set_max_results(k);
      std::vector<S2ClosestPointQuery<int64_t>::Result> hits;
      for(size_t i=lo;i<hi;++i){
        S2ClosestPointQuery<int64_t>::PointTarget target(S2Point(x(i,0),x(i,1),x(i,2)));
        query.FindClosestPoints(&target,&hits);
        for(auto& h:hits){p.first.push_back(i);p.second.push_back(h.data());}
      }
    });
  }
  py::tuple knn(Array xyz,int k,int threads) const {
    if(k<1)throw std::invalid_argument("k must be positive");
    return radius(xyz,2.0,threads,k);
  }
};
class HPIndex {
  healpix_info hpx;
  std::unordered_map<int64_t,Rows> cells;
  std::vector<double> points;
public:
  HPIndex(Array xyz,int64_t nside,bool nest):hpx(healpix_info_from_nside(nside,nest?NEST:RING)) {
    check(xyz); if(nside<1 || (nside&(nside-1)) || nside>(1<<27))
      throw std::invalid_argument("nside must be a power of two <=2**27");
    auto x=xyz.unchecked<2>();
    py::gil_scoped_release release;
    points.assign(xyz.data(),xyz.data()+xyz.size()); cells.reserve(x.shape(0));
    for(ssize_t i=0;i<x.shape(0);++i){vec3 v={x(i,0),x(i,1),x(i,2)};cells[vec2pix(&hpx,&v)].push_back(i);}
  }
  py::tuple radius(Array xyz,double chord,int threads,bool grouped,int fact=4) const {
    check(xyz); auto x=xyz.unchecked<2>();
    if(fact!=1 && fact!=4)throw std::invalid_argument("fact must be 1 or 4");
    return batch(x.shape(0),threads,[&](size_t lo,size_t hi,Pair& p){
      auto hp=hpx; int status=1; char err[1024]={0};
      auto raw=i64rangeset_new(&status,err);
      std::unique_ptr<i64rangeset,decltype(&i64rangeset_delete)> range(raw,i64rangeset_delete);
      if(!status)throw std::runtime_error(err);
      // A small candidate-only angular padding also protects against direction
      // conversion rounding; the Python caller applies the exact chord cutoff.
      double angle=2*asin(std::min(1.0,chord/2))+1e-12;
      double limit=std::pow(chord+1e-12,2);
      std::unordered_map<int64_t,Rows> cached;
      auto gather=[&](double theta,double phi,double radius,Rows& candidates){
        i64rangeset_clear(raw,&status,err);
        query_disc(&hp,theta,phi,std::min(M_PI,radius),fact,raw,&status,err);
        if(!status)throw std::runtime_error(err);
        for(size_t k=0;k<raw->stack->size;k+=2)
          for(int64_t pix=raw->stack->data[k];pix<raw->stack->data[k+1];++pix){
            auto it=cells.find(pix);if(it!=cells.end())candidates.insert(candidates.end(),it->second.begin(),it->second.end());
          }
      };
      Rows temporary;
      for(size_t i=lo;i<hi;++i){
        vec3 v={x(i,0),x(i,1),x(i,2)};
        const Rows* candidates;
        if(grouped){
          auto pix=vec2pix(&hp,&v);auto found=cached.find(pix);
          if(found==cached.end()){
            double theta,phi;pix2ang(&hp,pix,&theta,&phi); Rows rows;
            gather(theta,phi,angle+max_pixrad(&hp),rows);
            found=cached.emplace(pix,std::move(rows)).first;
          }
          candidates=&found->second;
        }else{
          pointing direction;pointing_from_vec3(&v,&direction);temporary.clear();
          gather(direction.theta,direction.phi,angle,temporary);candidates=&temporary;
        }
        for(auto j:*candidates){double d=0;for(int k=0;k<3;++k){double delta=x(i,k)-points[j*3+k];d+=delta*delta;}
          if(d<=limit){p.first.push_back(i);p.second.push_back(j);}}
      }
    });
  }
};
PYBIND11_MODULE(sphere_native,m){
 py::class_<S2Index>(m,"S2Index").def(py::init<Array>())
   .def("radius",&S2Index::radius,py::arg("xyz"),py::arg("chord"),py::arg("threads"),py::arg("k")=0)
   .def("knn",&S2Index::knn);
 py::class_<HPIndex>(m,"HPIndex").def(py::init<Array,int64_t,bool>(),py::arg("xyz"),py::arg("nside"),py::arg("nest")=true)
   .def("radius",&HPIndex::radius,py::arg("xyz"),py::arg("chord"),py::arg("threads"),py::arg("grouped"),py::arg("fact")=4);
}
