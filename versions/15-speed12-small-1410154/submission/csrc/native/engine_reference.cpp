#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>
#include <stdexcept>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include "manifest_reference.inc"
#include "stream.inc"
#include "writer.inc"
extern "C" int prep_wait(void*);
extern "C" const float* prep_input(void*);
extern "C" const float* prep_weights(void*);
extern "C" size_t prep_dim(void*,int);
static unsigned last_bdf;
extern "C" unsigned hsa_device_bdf(){return last_bdf;}
static double clock_now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void check(hsa_status_t s,const char* tag){
 if(s!=HSA_STATUS_SUCCESS){const char* msg=nullptr;hsa_status_string(s,&msg);throw std::runtime_error(std::string(tag)+": "+(msg?msg:"error")+" ["+std::to_string(unsigned(s))+"]");}
}
struct Kernel{uint64_t object=0;uint32_t group=0,priv=0,args=0;};
struct Native {
 bool initialized=false,has_exec=false,has_reader=false;
 hsa_agent_t gpu{},cpu{};unsigned gpu_count=0;
 hsa_region_t host_region{},gpu_region{};
 hsa_queue_t* queue=nullptr;hsa_signal_t done{};
 hsa_executable_t executable{};hsa_code_object_reader_t reader{};
 std::vector<char> code;
 std::atomic<unsigned> fault{0};
 void* host_mem=nullptr;void* gpu_mem=nullptr;
 unsigned char* args_base=nullptr;unsigned slot=0;uint64_t last_index=0;
 float* full_input=nullptr;float* weights=nullptr;float* arena=nullptr;uint8_t* mask=nullptr;
 float* host_weights=nullptr;float* host_input=nullptr;uint8_t* output=nullptr;
 Kernel kernels[13];uint64_t frequency=1000000000;
 static hsa_status_t agent(hsa_agent_t a,void* ptr){
  auto*p=static_cast<Native*>(ptr);hsa_device_type_t t;
  if(hsa_agent_get_info(a,HSA_AGENT_INFO_DEVICE,&t)!=HSA_STATUS_SUCCESS)return HSA_STATUS_ERROR;
  if(t==HSA_DEVICE_TYPE_GPU){p->gpu=a;p->gpu_count++;}
  if(t==HSA_DEVICE_TYPE_CPU&&!p->cpu.handle)p->cpu=a;
  return HSA_STATUS_SUCCESS;
 }
 struct RegionSelect{bool host;hsa_region_t* result;};
 static hsa_status_t region(hsa_region_t r,void* ptr){
  auto*s=static_cast<RegionSelect*>(ptr);hsa_region_segment_t seg;bool allowed=false;uint32_t flags=0;
  if(hsa_region_get_info(r,HSA_REGION_INFO_SEGMENT,&seg)!=HSA_STATUS_SUCCESS||seg!=HSA_REGION_SEGMENT_GLOBAL)return HSA_STATUS_SUCCESS;
  if(hsa_region_get_info(r,HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED,&allowed)!=HSA_STATUS_SUCCESS||!allowed)return HSA_STATUS_SUCCESS;
  if(hsa_region_get_info(r,HSA_REGION_INFO_GLOBAL_FLAGS,&flags)!=HSA_STATUS_SUCCESS)return HSA_STATUS_SUCCESS;
  if(!s->result->handle&&((s->host&&(flags&HSA_REGION_GLOBAL_FLAG_KERNARG))||(!s->host&&(flags&HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED))))*s->result=r;
  return HSA_STATUS_SUCCESS;
 }
 static void queue_error(hsa_status_t s,hsa_queue_t*,void* p){static_cast<Native*>(p)->fault.store(unsigned(s));std::fprintf(stderr,"HSA_QUEUE_ERROR %u\n",unsigned(s));}
 void init(){
  check(hsa_init(),"hsa_init");initialized=true;
  check(hsa_iterate_agents(agent,this),"agents");
  if(gpu_count!=1||!cpu.handle)throw std::runtime_error("Expected exactly one allocated GPU agent and one CPU");
  char name[64]={};check(hsa_agent_get_info(gpu,HSA_AGENT_INFO_NAME,name),"agent name");
  if(std::string(name)!="gfx936")throw std::runtime_error(std::string("Expected gfx936, got ")+name);
  check(hsa_agent_get_info(gpu,static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),&last_bdf),"BDF");
  RegionSelect hs{true,&host_region},gs{false,&gpu_region};
  check(hsa_agent_iterate_regions(cpu,region,&hs),"CPU regions");check(hsa_agent_iterate_regions(gpu,region,&gs),"GPU regions");
  if(!host_region.handle||!gpu_region.handle)throw std::runtime_error("Missing allocatable memory regions");
  check(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY,&frequency),"frequency");
 }
 void make_queue(){
  check(hsa_queue_create(gpu,256,HSA_QUEUE_TYPE_SINGLE,queue_error,this,UINT32_MAX,UINT32_MAX,&queue),"queue create");
  check(hsa_signal_create(1,0,nullptr,&done),"signal create");
 }
 void load(const char* path){
  std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot open code object");
  auto size=f.tellg();if(size<=0)throw std::runtime_error("empty code object");
  code.resize(size_t(size));f.seekg(0);f.read(code.data(),size);if(!f)throw std::runtime_error("truncated code object");
  check(hsa_code_object_reader_create_from_memory(code.data(),code.size(),&reader),"code reader");has_reader=true;
  hsa_profile_t profile;check(hsa_agent_get_info(gpu,HSA_AGENT_INFO_PROFILE,&profile),"profile");
  check(hsa_executable_create_alt(profile,HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,nullptr,&executable),"executable create");has_exec=true;
  check(hsa_executable_load_agent_code_object(executable,gpu,reader,nullptr,nullptr),"load executable");
  check(hsa_executable_freeze(executable,nullptr),"freeze executable");
  for(unsigned i=0;i<13;i++){
   hsa_executable_symbol_t symbol{};check(hsa_executable_get_symbol_by_name(executable,kSymbols[i],&gpu,&symbol),kSymbols[i]);
   auto& k=kernels[i];
   check(hsa_executable_symbol_get_info(symbol,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,&k.object),"kernel object");
   check(hsa_executable_symbol_get_info(symbol,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,&k.group),"kernel LDS");
   check(hsa_executable_symbol_get_info(symbol,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,&k.priv),"kernel scratch");
   check(hsa_executable_symbol_get_info(symbol,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,&k.args),"kernel args");
   if(k.args!=kArgSizes[i]||k.args>256)throw std::runtime_error("kernel ABI size mismatch");
  }
 }
 static size_t align(size_t x){return (x+255)&~size_t(255);}
 void allocate(size_t n){
  const size_t wb=656772,ib=n*16384*4,ab=(size_t(100)*128*128*56+101)*4,mb=100*128*128;
  size_t ao=align(wb),mo=align(ao+ab);
  check(hsa_memory_allocate(gpu_region,align(mo+mb)+ib,&gpu_mem),"GPU arena allocate");
  full_input=reinterpret_cast<float*>(static_cast<unsigned char*>(gpu_mem)+align(mo+mb));weights=static_cast<float*>(gpu_mem);arena=reinterpret_cast<float*>(static_cast<unsigned char*>(gpu_mem)+ao);mask=static_cast<unsigned char*>(gpu_mem)+mo;
  size_t hi=align(wb),ho=(hi+4095)&~size_t(4095),ha=align(ho+n*128*128);
  check(hsa_memory_allocate(host_region,ha+32*256,&host_mem),"host staging allocate");
  check(hsa_amd_agents_allow_access(1,&gpu,nullptr,host_mem),"allow GPU access to staging");
  host_weights=static_cast<float*>(host_mem);
  output=static_cast<unsigned char*>(host_mem)+ho;args_base=static_cast<unsigned char*>(host_mem)+ha;
 }
 template<class T>static void put(void* p,unsigned off,T v){std::memcpy(static_cast<char*>(p)+off,&v,sizeof(v));}
 unsigned char* args(){if(slot>=32)throw std::runtime_error("argument arena capacity");auto*p=args_base+(slot++)*256;std::memset(p,0,256);return p;}
 void dispatch(unsigned id,unsigned char* args,unsigned gx,unsigned gy,unsigned gz,unsigned bx=256,bool last=false){
  if(fault.load())throw std::runtime_error("queue fault");
  auto idx=hsa_queue_add_write_index_relaxed(queue,1);last_index=idx;
  auto* p=static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address)+(idx&(queue->size-1));
  uint16_t invalid=HSA_PACKET_TYPE_INVALID<<HSA_PACKET_HEADER_TYPE;
  __atomic_store_n(&p->header,invalid,__ATOMIC_RELAXED);
  p->setup=3<<HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  p->workgroup_size_x=bx;p->workgroup_size_y=1;p->workgroup_size_z=1;
  p->reserved0=0;p->grid_size_x=gx*bx;p->grid_size_y=gy;p->grid_size_z=gz;
  p->private_segment_size=kernels[id].priv;p->group_segment_size=kernels[id].group;
  p->kernel_object=kernels[id].object;p->kernarg_address=args;p->reserved2=0;p->completion_signal=last?done:hsa_signal_t{0};
  unsigned acquire_scope=HSA_FENCE_SCOPE_SYSTEM,release_scope=HSA_FENCE_SCOPE_SYSTEM;
#ifdef NATIVE_AGENT_FENCE
  acquire_scope=(slot==1)?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
  release_scope=last?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
#endif
  const uint16_t header=(HSA_PACKET_TYPE_KERNEL_DISPATCH<<HSA_PACKET_HEADER_TYPE)|(1<<HSA_PACKET_HEADER_BARRIER)|
   (acquire_scope<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|(release_scope<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&p->header,header,__ATOMIC_RELEASE);
 }
 void mmac(int layer,int side,const float* in,float* tmp,int n,const float* skip=nullptr,int ca=0){
  static const int CI[]={1,16,16,32,32,32,32,64,96,32,64,32,48,16,16};
  static const int CO[]={16,16,32,32,32,32,64,64,32,32,32,32,16,16,1};
  size_t off=0;for(int i=0;i<layer;i++)off+=size_t(CI[i])*CO[i]*9+CO[i];
  const float* w=weights+off;const float* b=w+size_t(CI[layer])*CO[layer]*9;
  auto*a=args();put(a,0,in);put(a,8,w);put(a,16,b);put(a,24,tmp);put(a,32,CI[layer]);put(a,36,CO[layer]);put(a,40,uint8_t(1));put(a,48,skip);put(a,56,ca);put(a,64,static_cast<const int*>(nullptr));
  unsigned id=side==16?6:side==32?7:side==64?8:9;if(skip)id+=3; // 32/64/128 fused => 10/11/12.
  unsigned width=side<32?16:32;dispatch(id,a,(side/4)*(side/width),CO[layer]/((side==32||side==64)?32:16),n);
 }
 void block(int layer,int side,const float* in,float* tmp,float* out,int n){mmac(layer,side,in,tmp,n);mmac(layer+1,side,tmp,out,n);}
 void pool(const float* in,float* out,int n,int c,int side){
  auto*a=args();put(a,0,in);put(a,8,out);put(a,16,int64_t(n));put(a,24,int64_t(c));put(a,32,int64_t(side));put(a,40,int64_t(side));
  size_t total=size_t(n)*c*(side/2)*(side/2);dispatch(2,a,std::min<size_t>(65535,(total+255)/256),1,1);
 }
 void forward(const float* input,int n,size_t offset){
  slot=0;hsa_signal_store_screlease(done,1);
  size_t plane=size_t(n)*128*128;
  float* din=arena+16*plane;float*c1=arena+32*plane;float*p1=arena+8*plane;float*c2=arena+20*plane;float*p2=arena+4*plane;
  float*c3=arena+16*plane;float*p3=arena+2*plane;float*c4=arena+18*plane;float*c5=arena+28*plane;float*c6=arena+48*plane;float*c7=arena;
  din=full_input+offset*16384;
  auto*a=args();put(a,0,din);put(a,8,static_cast<const float*>(weights));put(a,16,static_cast<const float*>(weights+16*9));put(a,24,arena);dispatch(0,a,64,2,n);
  mmac(1,128,arena,c1,n);
  pool(c1,p1,n,16,128);block(2,64,p1,arena,c2,n);
  pool(c2,p2,n,32,64);block(4,32,p2,arena,c3,n);
  pool(c3,p3,n,32,32);block(6,16,p3,arena,c4,n);
  float* qkv=arena;float* context=qkv+size_t(n)*48*256;
  a=args();put(a,0,static_cast<const float*>(c4));put(a,8,qkv);dispatch(3,a,48,n,1);
  a=args();put(a,0,static_cast<const float*>(qkv));put(a,8,context);dispatch(5,a,32,n,1);
  a=args();put(a,0,c4);put(a,8,static_cast<const float*>(context));dispatch(4,a,64,n,1);
  mmac(8,32,c4,arena,n,c3,64);mmac(9,32,arena,c5,n);
  mmac(10,64,c5,arena,n,c2,32);mmac(11,64,arena,c6,n);
  mmac(12,128,c6,arena+16*plane,n,c1,32);mmac(13,128,arena+16*plane,c7,n);
  static const int CI[]={1,16,16,32,32,32,32,64,96,32,64,32,48,16};
  static const int CO[]={16,16,32,32,32,32,64,64,32,32,32,32,16,16};
  size_t off=0;for(int i=0;i<14;i++)off+=size_t(CI[i])*CO[i]*9+CO[i];
  const float* hw=weights+off;const float* hb=hw+16;
  a=args();put(a,0,static_cast<const float*>(c7));put(a,8,hw);put(a,16,hb);put(a,24,mask);put(a,32,n*128*128);put(a,36,-4.3896317482e-01f);put(a,40,static_cast<const int*>(nullptr));
  dispatch(1,a,std::min<size_t>(65535,(plane+255)/256),1,1,256,true);
  wait();check(hsa_memory_copy(output+offset*128*128,mask,plane),"mask D2H");
 }
 void wait(){
  hsa_signal_store_screlease(queue->doorbell_signal,last_index);
  double until=clock_now()+10;
  while(hsa_signal_wait_scacquire(done,HSA_SIGNAL_CONDITION_LT,1,frequency/10,HSA_WAIT_STATE_ACTIVE)!=0){
   if(fault.load()||clock_now()>until)throw std::runtime_error("GPU completion timeout/fault");
  }
 }
 void release_device() noexcept{
  if(queue){hsa_queue_destroy(queue);queue=nullptr;}
  if(done.handle){hsa_signal_destroy(done);done.handle=0;}
  if(gpu_mem){hsa_memory_free(gpu_mem);gpu_mem=nullptr;}
  
  if(has_exec){hsa_executable_destroy(executable);has_exec=false;}
  if(has_reader){hsa_code_object_reader_destroy(reader);has_reader=false;}
  }
 void cleanup() noexcept{release_device();if(host_mem){hsa_memory_free(host_mem);host_mem=nullptr;}
 if(initialized){hsa_shut_down();initialized=false;}
 }
 ~Native(){cleanup();}
};
extern "C" int run_hsa(const char*,const char* output_path,const char*,const char* code_path,void* prepared){
 try{
  bool profile=std::getenv("HSA_PROFILE")!=nullptr;double origin=clock_now();
  auto mark=[&](const char* s){if(profile)std::fprintf(stderr,"HSA_STAGE %s %.6f\n",s,(clock_now()-origin)*1000);};
  MaskOutput sink;size_t n=0;
  auto opening=std::async(std::launch::async,[&](){
   int rc=prep_wait(prepared);if(rc)throw std::runtime_error("prepare "+std::to_string(rc));
   n=prep_dim(prepared,0);if(!n||prep_dim(prepared,1)!=128||prep_dim(prepared,2)!=128)throw std::runtime_error("input shape");
   return sink.open(output_path,n,128,128);
  });
  Native p;p.init();mark("init");p.make_queue();mark("queue");p.load(code_path);mark("code");
  if(!opening.get())throw std::runtime_error("output open");mark("output_open");
  p.allocate(n);mark("allocate");
  std::memcpy(p.host_weights,prep_weights(prepared),656772);check(hsa_memory_copy(p.weights,p.host_weights,656772),"weights H2D");mark("weight_copy");

    void* normalized = const_cast<float*>(prep_input(prepared));
    size_t bytes = n * 16384 * sizeof(float);
    void* agent_view = nullptr;
    check(hsa_amd_memory_lock(normalized, bytes, &p.gpu, 1, &agent_view),
          "lock normalized input");
    auto copied = hsa_memory_copy(p.full_input, agent_view, bytes);
    auto unlocked = hsa_amd_memory_unlock(normalized);
    check(copied, "bulk registered H2D");
    check(unlocked, "unlock normalized input");

  {
   OutputWorker writers[2];std::future<bool> completed[2];const float* input=prep_input(prepared);
   for(size_t off=0;off<n;off+=100){
    int bn=std::min<size_t>(100,n-off);p.forward(input+off*128*128,bn,off);mark("batch");
    auto slot=(off/100)%2;auto &previous=completed[slot];
    if(previous.valid()&&!previous.get())throw std::runtime_error("output append");
    previous=writers[slot].submit([&sink,&p,off,bn](){return sink.write_at(p.output+off*16384,off*16384,size_t(bn)*16384);});
   }
   p.release_device();
   for(auto &pending:completed)if(pending.valid()&&!pending.get())throw std::runtime_error("last output append");
  }
  mark("last_written");
  auto closing=std::async(std::launch::async,[&](){return sink.finish(output_path);});
  p.cleanup();mark("cleanup");if(!closing.get())throw std::runtime_error("output close");mark("output_done");return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"run_hsa: %s\n",e.what());return 70;}
}
