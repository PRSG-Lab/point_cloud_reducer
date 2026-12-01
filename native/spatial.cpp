#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct Cell {int64_t x,y,z; bool operator==(const Cell& q)const{return x==q.x&&y==q.y&&z==q.z;}};
static uint64_t mix(uint64_t z){z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);return z^(z>>31);}
struct Hash {size_t operator()(const Cell& c)const{return mix(uint64_t(c.x))^mix(uint64_t(c.y)+17)^mix(uint64_t(c.z)+31);}};
struct Point {double x,y,z; uint64_t id;};
struct Sampler {
 double r; uint64_t limit; std::vector<Point> pts;
 std::unordered_map<Cell,std::vector<size_t>,Hash> cells; std::string error;
 Sampler(double r_,uint64_t l):r(r_),limit(l){}
 int64_t index(double x){double v=std::floor(x/r); if(!std::isfinite(v)||std::abs(v)>9.22e18)throw std::runtime_error("공간 셀 인덱스 범위를 벗어난 거리입니다.");return int64_t(v);}
 void add(double x,double y,double z,uint64_t id){
  if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(z))throw std::runtime_error("유한하지 않은 좌표입니다.");
  Cell c{index(x),index(y),index(z)};
  for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){
   auto it=cells.find(Cell{c.x+dx,c.y+dy,c.z+dz});if(it==cells.end())continue;
   for(size_t j:it->second){const Point& p=pts[j];if(std::hypot(x-p.x,y-p.y,z-p.z)<r)return;}
  }
  if(pts.size()>=limit)throw std::runtime_error("공간색인의 메모리 예산을 초과했습니다. 더 큰 거리 또는 메모리 예산을 선택하세요.");
  cells[c].push_back(pts.size());pts.push_back(Point{x,y,z,id});
 }
};
API void* pcr_create(double r,uint64_t limit){try{if(!(r>0)||!std::isfinite(r))return nullptr;return new Sampler(r,limit);}catch(...){return nullptr;}}
API int pcr_add(void* v,const double* xyz,const uint64_t* ids,uint64_t n){auto* s=(Sampler*)v;try{for(uint64_t i=0;i<n;i++)s->add(xyz[3*i],xyz[3*i+1],xyz[3*i+2],ids[i]);return 0;}catch(const std::exception& e){s->error=e.what();return 1;}catch(...){s->error="공간 엔진 오류";return 1;}}
API uint64_t pcr_count(void* v){return ((Sampler*)v)->pts.size();}
API void pcr_ids(void* v,uint64_t* ids){auto* s=(Sampler*)v;for(size_t i=0;i<s->pts.size();i++)ids[i]=s->pts[i].id;}
API const char* pcr_error(void* v){return ((Sampler*)v)->error.c_str();}
API void pcr_free(void* v){delete (Sampler*)v;}
struct Record {uint64_t key,id; double x,y,z;};
static_assert(sizeof(Record)==40,"cache record must be 40 bytes");
struct Head {Record r; size_t run;};
struct Later {bool operator()(const Head&a,const Head&b)const{return a.r.key!=b.r.key?a.r.key>b.r.key:a.r.id>b.r.id;}};
API int pcr_merge(const char** paths,int n,const char* output,const char* cancel,char* err,int errlen){
 try {
  std::vector<std::ifstream> files; files.reserve(n);
  std::priority_queue<Head,std::vector<Head>,Later> q;
  for(int i=0;i<n;i++){files.emplace_back(std::filesystem::u8path(paths[i]),std::ios::binary);if(!files.back())throw std::runtime_error("캐시 읽기 실패");Record r;if(files.back().read((char*)&r,sizeof r))q.push(Head{r,size_t(i)});}
  std::ofstream out(std::filesystem::u8path(output),std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("캐시 병합 쓰기 실패");
  uint64_t count=0;
  while(!q.empty()){
   if((count++&65535)==0&&cancel&&*cancel&&std::ifstream(std::filesystem::u8path(cancel)).good())throw std::runtime_error("CANCELLED");
   Head h=q.top();q.pop();out.write((char*)&h.r,sizeof h.r);if(!out)throw std::runtime_error("캐시 저장공간 부족 또는 쓰기 실패");
   Record r;if(files[h.run].read((char*)&r,sizeof r))q.push(Head{r,h.run});else if(files[h.run].gcount()!=0||!files[h.run].eof())throw std::runtime_error("캐시 레코드가 잘렸거나 읽기 오류입니다.");
  }
  out.close();if(!out)throw std::runtime_error("캐시 닫기 오류");return 0;
 }catch(const std::exception&e){std::strncpy(err,e.what(),errlen-1);err[errlen-1]=0;return 1;}
}
