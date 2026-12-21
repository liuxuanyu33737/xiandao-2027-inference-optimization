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
#include "manifest.inc"
#include "stream.inc"
#include "writer.inc"
extern "C" int prep_wait(void*);
extern "C" int prep_ready(void*);
extern "C" const void*prep_code(void*,int,size_t*);
extern "C" void*prep_output(void*);
extern "C" const float* prep_input(void*);
extern "C" void prep_retire_uploaded(void*);
extern "C" const float* prep_weights(void*);
extern "C" size_t prep_dim(void*,int);
static unsigned last_bdf;
extern "C" __attribute__((visibility("default"))) unsigned hsa_device_bdf(){return last_bdf;}
static double clock_now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
#include "thunk_manifest.inc"
#include "head_manifest.inc"
#include <hsakmt/hsakmt.h>
#include <hsa/amd_hsa_signal.h>
static void kcheck(HSAKMT_STATUS s,const char*tag){if(s)throw std::runtime_error(std::string(tag)+" "+std::to_string(s));}
struct KAllocation{void*p;size_t bytes;bool local;};
struct UnsupportedTopology:std::runtime_error{using std::runtime_error::runtime_error;};
struct Kernel{uint64_t object=0;uint32_t group=0,priv=0,args=0;};
struct Native {
 bool opened=false,snapshot=false,queued=false;HSAuint32 node=0;HsaQueueResource resource{};
 hsa_queue_t description{};hsa_queue_t*queue=&description;hsa_signal_t done{};amd_signal_t* signal=nullptr;
 uint64_t next_index=0,last_index=0;std::atomic<unsigned> fault{0};
 unsigned char*args_base=nullptr;unsigned slot=0;uint64_t frequency=1000000000;
 float*full_input=nullptr;float*weights=nullptr;uint16_t*arena=nullptr;uint8_t*mask=nullptr;
 float*host_weights=nullptr;float*host_input=nullptr;uint8_t*output=nullptr;uint8_t*output_agent=nullptr;unsigned char*args_agent_base=nullptr;void*ordinary_agent=nullptr;
 void*shared_output=nullptr;bool shared_registered=false,shared_mapped=false;size_t shared_bytes=0;
 Kernel kernels[17];std::vector<KAllocation> allocation;void*ordinary=nullptr;size_t ordinary_bytes=0;bool ordinary_registered=false,ordinary_mapped=false;unsigned*bad_cpu=nullptr;unsigned*bad_gpu=nullptr;
 void*input_staging=nullptr;
 void*registered_input=nullptr;bool input_registered=false,input_mapped=false;
 static size_t align(size_t n){return (n+4095)&~size_t(4095);}
 void init(){
  kcheck(hsaKmtOpenKFD(),"open driver");opened=true;HsaSystemProperties sys{};kcheck(hsaKmtAcquireSystemProperties(&sys),"acquire topology");snapshot=true;
  unsigned found=0;for(unsigned i=0;i<sys.NumNodes;i++){HsaNodeProperties p{};kcheck(hsaKmtGetNodeProperties(i,&p),"node properties");if(p.NumFComputeCores){node=i;found++;last_bdf=p.LocationId;}}
  if(found!=1)throw UnsupportedTopology("Expected exactly one allocated GPU in thunk topology, found "+std::to_string(found));
 }
 void* alloc(size_t bytes,bool local,bool exec=false,bool accessible=false){
  bytes=align(bytes);void*p=nullptr;HsaMemFlags flags{};flags.ui32.HostAccess=accessible||!local;flags.ui32.NonPaged=1;flags.ui32.NoSubstitute=local;flags.ui32.ExecuteAccess=exec;
  kcheck(hsaKmtAllocMemory(local?node:0,bytes,flags,&p),"allocate memory");allocation.push_back({p,bytes,local});
  HsaMemMapFlags map{};HSAuint64 va=0;kcheck(hsaKmtMapMemoryToGPUNodes(p,bytes,&va,map,1,&node),"map allocated GPU");
  if(va&&va!=reinterpret_cast<uint64_t>(p))throw std::runtime_error("Unexpected GPU alias");return p;
 }
 void make_queue(){
  auto*p=static_cast<unsigned char*>(alloc(16384,false));std::memset(p,0,16384);description.base_address=p;description.size=64;
  auto*pack=static_cast<hsa_kernel_dispatch_packet_t*>(description.base_address);for(unsigned i=0;i<64;i++)pack[i].header=HSA_PACKET_TYPE_INVALID<<HSA_PACKET_HEADER_TYPE;
  resource.Queue_read_ptr_aql=reinterpret_cast<HSAuint64*>(p+8192);resource.Queue_write_ptr_aql=reinterpret_cast<HSAuint64*>(p+8256);
  kcheck(hsaKmtCreateQueue(node,HSA_QUEUE_COMPUTE_AQL,100,HSA_QUEUE_PRIORITY_NORMAL,p,4096,nullptr,&resource),"create queue");queued=true;
  signal=reinterpret_cast<amd_signal_t*>(p+8448);signal->kind=AMD_SIGNAL_KIND_USER;signal->value=1;done.handle=reinterpret_cast<uint64_t>(signal);
 }
 void load(const char*path,void*prepared){
  size_t size=0;const char*file=static_cast<const char*>(prep_code(prepared,0,&size));if(!file||size!=kFileSize)throw std::runtime_error("code object length changed; rebuild manifest");
  auto*code=static_cast<char*>(alloc(kImageSize,true,true,true));std::memset(code,0,align(kImageSize));
  for(auto&s:kSegments)std::memcpy(code+s.address,file+s.offset,s.bytes);
  for(unsigned i=0;i<13;i++){kernels[i]={reinterpret_cast<uint64_t>(code)+kOffsets[i],kGroupSizes[i],0,kArgSizes[i]};}
  size_t copybytes=0;const char*copyfile=static_cast<const char*>(prep_code(prepared,1,&copybytes));if(!copyfile||copybytes!=kCopyFileSize)throw std::runtime_error("copy code object mismatch");
  auto*ccode=static_cast<char*>(alloc(kCopyImageSize,true,true,true));std::memset(ccode,0,align(kCopyImageSize));for(auto&s:kCopySegments)std::memcpy(ccode+s.address,copyfile+s.offset,s.bytes);
  kernels[13]={reinterpret_cast<uint64_t>(ccode)+kCopyOffset,kCopyGroup,0,32};
  kernels[14]={reinterpret_cast<uint64_t>(ccode)+kNormOffset,kNormGroup,0,32};
  size_t headbytes=0;const char*hfile=static_cast<const char*>(prep_code(prepared,2,&headbytes));if(!hfile||headbytes!=kHeadFileSize)throw std::runtime_error("head code mismatch");
  auto*hcode=static_cast<char*>(alloc(kHeadImageSize,true,true,true));std::memset(hcode,0,align(kHeadImageSize));for(auto&seg:kHeadSegments)std::memcpy(hcode+seg.address,hfile+seg.offset,seg.bytes);
  for(unsigned j=0;j<2;j++)kernels[15+j]={reinterpret_cast<uint64_t>(hcode)+kHeadOffsets[j],kHeadGroups[j],0,32};

 }
 void allocate(size_t n,void*shared=nullptr){
  const size_t wb=656772,ib=n*16384*4,ab=(size_t(96)*128*128*56+97)*2,mb=n*128*128;
  size_t io=align(wb),mo=align(io+ib);auto*device=static_cast<unsigned char*>(alloc(mo+96*128*128,true));weights=reinterpret_cast<float*>(device);full_input=reinterpret_cast<float*>(device+io);mask=device+mo;
  if(shared){
   shared_output=shared;shared_bytes=align(mb);
   auto status=hsaKmtRegisterMemoryToNodes(shared_output,shared_bytes,1,&node);
   if(status==HSAKMT_STATUS_SUCCESS){
    shared_registered=true;HsaMemMapFlags flags{};HSAuint64 va=0;
    status=hsaKmtMapMemoryToGPUNodes(shared_output,shared_bytes,&va,flags,1,&node);
    if(status==HSAKMT_STATUS_SUCCESS){shared_mapped=true;output=static_cast<uint8_t*>(shared_output);output_agent=va?reinterpret_cast<uint8_t*>(va):output;}
    else{kcheck(hsaKmtDeregisterMemory(shared_output),"deregister unsupported shared output");shared_registered=false;}
   }
   if(!shared_mapped&&std::getenv("OVERLAP_PROFILE"))std::fprintf(stderr,"SHARED_OUTPUT_STAGING_FALLBACK\n");
  }
  size_t ho=align(wb),ao=align(ho+(shared_mapped?0:mb));ordinary_bytes=align(ao+32*256+4096);
  if(posix_memalign(&ordinary,4096,ordinary_bytes))throw std::runtime_error("ordinary output allocation");std::memset(ordinary,0,ordinary_bytes);
  kcheck(hsaKmtRegisterMemoryToNodes(ordinary,ordinary_bytes,1,&node),"register ordinary output");ordinary_registered=true;
  HsaMemMapFlags map{};HSAuint64 va=0;kcheck(hsaKmtMapMemoryToGPUNodes(ordinary,ordinary_bytes,&va,map,1,&node),"map ordinary output");ordinary_mapped=true;
  ordinary_agent=va?reinterpret_cast<void*>(va):ordinary;host_weights=static_cast<float*>(ordinary);if(!shared_mapped){output=static_cast<unsigned char*>(ordinary)+ho;output_agent=static_cast<unsigned char*>(ordinary_agent)+ho;}args_base=static_cast<unsigned char*>(ordinary)+ao;args_agent_base=static_cast<unsigned char*>(ordinary_agent)+ao;
  bad_cpu=reinterpret_cast<unsigned*>(args_base+32*256);bad_gpu=reinterpret_cast<unsigned*>(args_agent_base+32*256);
  arena=static_cast<uint16_t*>(alloc(ab,true));
 }
 void enqueue_copy(void*dst,const void*src,size_t bytes,bool last){
  if(bytes%16)throw std::runtime_error("unaligned copy size");auto*a=args();put(a,0,src);put(a,8,dst);put(a,16,uint32_t(bytes/16));dispatch(13,a,256,1,1,256,last);
 }
 void copy_bytes(void*dst,const void*src,size_t bytes){slot=0;__atomic_store_n(&signal->value,1,__ATOMIC_RELEASE);enqueue_copy(dst,src,bytes,true);wait();}
 void upload_input(const void*ptr,size_t bytes){
  uintptr_t address=reinterpret_cast<uintptr_t>(ptr),start=address&~uintptr_t(4095);size_t delta=address-start,registered_bytes=align(bytes+delta);
  registered_input=reinterpret_cast<void*>(start);HsaMemFlags readonly{};readonly.ui32.ReadOnly=1;readonly.ui32.HostAccess=1;
  HsaMemMapFlags map{};HSAuint64 va=0;
  HSAKMT_STATUS ro_status=(address%16==0)?hsaKmtRegisterMemoryWithFlags(registered_input,registered_bytes,readonly):static_cast<HSAKMT_STATUS>(1);
  if(ro_status==HSAKMT_STATUS_SUCCESS){
   input_registered=true;
   auto mapped=hsaKmtMapMemoryToGPUNodes(registered_input,registered_bytes,&va,map,1,&node);
   if(mapped==HSAKMT_STATUS_SUCCESS)input_mapped=true;
   else{kcheck(hsaKmtDeregisterMemory(registered_input),"deregister unavailable read-only map");input_registered=false;}
  }
  if(!input_mapped){
   if(posix_memalign(&input_staging,4096,bytes))throw std::runtime_error("input staging allocation");
   std::memcpy(input_staging,ptr,bytes);registered_input=input_staging;start=reinterpret_cast<uintptr_t>(input_staging);delta=0;va=0;
   kcheck(hsaKmtRegisterMemoryToNodes(registered_input,bytes,1,&node),"register input staging");input_registered=true;
   kcheck(hsaKmtMapMemoryToGPUNodes(registered_input,bytes,&va,map,1,&node),"map input staging");input_mapped=true;
   if(std::getenv("OVERLAP_PROFILE"))std::fprintf(stderr,"INPUT_STAGING_FALLBACK\n");
  }
  copy_bytes(full_input,reinterpret_cast<void*>((va?va:start)+delta),bytes);
  slot=0;*bad_cpu=0;__atomic_store_n(&signal->value,1,__ATOMIC_RELEASE);auto*a=args();put(a,0,full_input);put(a,8,bad_gpu);dispatch(14,a,bytes/(16384*4),1,1,256,true);submit();
  kcheck(hsaKmtUnmapMemoryToGPU(registered_input),"unmap input");input_mapped=false;kcheck(hsaKmtDeregisterMemory(registered_input),"deregister input");input_registered=false;registered_input=nullptr;
  if(input_staging){std::free(input_staging);input_staging=nullptr;}
  complete();if(*bad_cpu)throw std::runtime_error("Input contains nonfinite values");
 }
 void submit(){__atomic_store_n(resource.Queue_write_ptr_aql,last_index+1,__ATOMIC_RELEASE);__sync_synchronize();*reinterpret_cast<volatile uint64_t*>(resource.Queue_DoorBell_aql)=last_index;}
 void complete(){double deadline=clock_now()+10;while(__atomic_load_n(&signal->value,__ATOMIC_ACQUIRE)!=0){if(clock_now()>deadline)throw std::runtime_error("GPU completion timeout");__builtin_ia32_pause();}}
 void wait(){submit();complete();}
 void release_device()noexcept{
  if(queued){hsaKmtDestroyQueue(resource.QueueId);queued=false;}
  for(auto&i:allocation)if(i.p&&i.local){hsaKmtUnmapMemoryToGPU(i.p);hsaKmtFreeMemory(i.p,i.bytes);i.p=nullptr;}
 }
 void cleanup()noexcept{
  release_device();if(input_mapped){hsaKmtUnmapMemoryToGPU(registered_input);input_mapped=false;}if(input_registered){hsaKmtDeregisterMemory(registered_input);input_registered=false;}
  if(input_staging){std::free(input_staging);input_staging=nullptr;}
  if(shared_mapped){hsaKmtUnmapMemoryToGPU(shared_output);shared_mapped=false;}
  if(shared_registered){hsaKmtDeregisterMemory(shared_output);shared_registered=false;}
  if(ordinary_mapped){hsaKmtUnmapMemoryToGPU(ordinary);ordinary_mapped=false;}if(ordinary_registered){hsaKmtDeregisterMemory(ordinary);ordinary_registered=false;}if(ordinary){std::free(ordinary);ordinary=nullptr;}
  for(auto i=allocation.rbegin();i!=allocation.rend();i++)if(i->p){hsaKmtUnmapMemoryToGPU(i->p);hsaKmtFreeMemory(i->p,i->bytes);i->p=nullptr;}
  if(snapshot){hsaKmtReleaseSystemProperties();snapshot=false;}if(opened){hsaKmtCloseKFD();opened=false;}
 }
 ~Native(){cleanup();}
 template<class T>static void put(void* p,unsigned off,T v){std::memcpy(static_cast<char*>(p)+off,&v,sizeof(v));}
 unsigned char* args(){if(slot>=32)throw std::runtime_error("argument arena capacity");auto*p=args_base+(slot++)*256;std::memset(p,0,256);return p;}
 void dispatch(unsigned id,unsigned char* args,unsigned gx,unsigned gy,unsigned gz,unsigned bx=256,bool last=false){
  if(fault.load())throw std::runtime_error("queue fault");
  auto idx=next_index++;last_index=idx;
  auto* p=static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address)+(idx&(queue->size-1));
  uint16_t invalid=HSA_PACKET_TYPE_INVALID<<HSA_PACKET_HEADER_TYPE;
  __atomic_store_n(&p->header,invalid,__ATOMIC_RELAXED);
  p->setup=3<<HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  p->workgroup_size_x=bx;p->workgroup_size_y=1;p->workgroup_size_z=1;
  p->reserved0=0;p->grid_size_x=gx*bx;p->grid_size_y=gy;p->grid_size_z=gz;
  p->private_segment_size=kernels[id].priv;p->group_segment_size=kernels[id].group;
  p->kernel_object=kernels[id].object;p->kernarg_address=args_agent_base+(args-args_base);p->reserved2=0;p->completion_signal=last?done:hsa_signal_t{0};
  unsigned acquire_scope=HSA_FENCE_SCOPE_SYSTEM,release_scope=HSA_FENCE_SCOPE_SYSTEM;
#ifdef NATIVE_AGENT_FENCE
  acquire_scope=(slot==1)?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
  release_scope=last?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT;
#endif
  const uint16_t header=(HSA_PACKET_TYPE_KERNEL_DISPATCH<<HSA_PACKET_HEADER_TYPE)|(1<<HSA_PACKET_HEADER_BARRIER)|
   (acquire_scope<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|(release_scope<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&p->header,header,__ATOMIC_RELEASE);
 }
 void mmac(int layer,int side,const uint16_t* in,uint16_t* tmp,int n,const uint16_t* skip=nullptr,int ca=0,uint16_t* pooled=nullptr){
  static const int CI[]={1,16,16,32,32,32,32,64,96,32,64,32,48,16,16};
  static const int CO[]={16,16,32,32,32,32,64,64,32,32,32,32,16,16,1};
  size_t off=0;for(int i=0;i<layer;i++)off+=size_t(CI[i])*CO[i]*9+CO[i];
  const float* w=weights+off;const float* b=w+size_t(CI[layer])*CO[layer]*9;
  auto*a=args();put(a,0,in);put(a,8,w);put(a,16,b);put(a,24,tmp);put(a,32,CI[layer]);put(a,36,CO[layer]);put(a,40,uint8_t(1));put(a,48,pooled?pooled:skip);put(a,56,ca);put(a,64,static_cast<const int*>(nullptr));
  unsigned id=side==16?6:side==32?7:side==64?8:9;if(skip)id+=3; // 32/64/128 fused => 10/11/12.
  unsigned width=side>=64?64:(side<32?16:32);dispatch(id,a,(side/4)*(side/width),CO[layer]/((side==32||side==64)?32:16),n);
 }
 void block(int layer,int side,const uint16_t* in,uint16_t* tmp,uint16_t* out,int n){mmac(layer,side,in,tmp,n);mmac(layer+1,side,tmp,out,n);}
 void pool(const uint16_t* in,uint16_t* out,int n,int c,int side){
  auto*a=args();put(a,0,in);put(a,8,out);put(a,16,int64_t(n));put(a,24,int64_t(c));put(a,32,int64_t(side));put(a,40,int64_t(side));
  size_t total=size_t(n)*(c/4)*(side/2)*(side/2);dispatch(2,a,std::min<size_t>(65535,(total+255)/256),1,1);
 }
 void forward(int n,size_t offset){
  slot=0;__atomic_store_n(&signal->value,1,__ATOMIC_RELEASE);
  size_t plane=size_t(n)*128*128;
  const float* din=full_input+offset*16384;uint16_t*c1=arena+32*plane;uint16_t*p1=arena+16*plane;uint16_t*c2=arena+20*plane;uint16_t*p2=arena+14*plane;
  uint16_t*c3=arena+16*plane;uint16_t*p3=arena+2*plane;uint16_t*c4=arena+18*plane;uint16_t*c5=arena+28*plane;uint16_t*c6=arena+48*plane;uint16_t*c7=arena;
  din=full_input+offset*16384;
  auto*a=args();put(a,0,din);put(a,8,static_cast<const float*>(weights));put(a,16,static_cast<const float*>(weights+16*9));put(a,24,arena);dispatch(0,a,64,1,n);
  mmac(1,128,arena,c1,n,nullptr,0,p1);
  mmac(2,64,p1,arena,n);mmac(3,64,arena,c2,n,nullptr,0,p2);
  mmac(4,32,p2,arena,n);mmac(5,32,arena,c3,n,nullptr,0,p3);
  block(6,16,p3,arena,c4,n);
  float* qkv=reinterpret_cast<float*>(arena);float* context=qkv+size_t(n)*48*256;
  a=args();put(a,0,static_cast<const uint16_t*>(c4));put(a,8,qkv);dispatch(3,a,6,n,1);
  a=args();put(a,0,static_cast<const float*>(qkv));put(a,8,context);dispatch(5,a,16,n,1);
  a=args();put(a,0,c4);put(a,8,static_cast<const float*>(context));dispatch(4,a,8,n,1);
  mmac(8,32,c4,arena,n,c3,64);mmac(9,32,arena,c5,n);
  mmac(10,64,c5,arena,n,c2,32);mmac(11,64,arena,c6,n);
  mmac(12,128,c6,arena+16*plane,n,c1,32);mmac(13,128,arena+16*plane,c7,n,nullptr,-1);
  auto*projected=c7;
  a=args();put(a,0,projected);put(a,8,mask);put(a,16,int(plane));put(a,20,-3.7309575081e-01f);dispatch(16,a,std::min<size_t>(65535,(plane+255)/256),1,1);
  enqueue_copy(output_agent+offset*128*128,mask,plane,true);wait();
 }
};
extern "C" __attribute__((visibility("default"))) int run_hsa(const char*,const char* output_path,const char*,const char* code_path,void* prepared){
 try{
  bool profile=std::getenv("HSA_PROFILE")!=nullptr;double origin=clock_now();
  auto mark=[&](const char* s){if(profile)std::fprintf(stderr,"HSA_STAGE %s %.6f\n",s,(clock_now()-origin)*1000);};
  MaskOutput sink;size_t n=0;
  Native p;p.init();mark("init");
  auto input_count=[&](){int rc=prep_wait(prepared);if(rc)throw std::runtime_error("prepare "+std::to_string(rc));size_t count=prep_dim(prepared,0);if(!count||prep_dim(prepared,1)!=128||prep_dim(prepared,2)!=128)throw std::runtime_error("input shape");return count;};
  std::shared_future<size_t> ready;std::future<bool> opening;
  int immediate=prep_ready(prepared);if(profile)std::fprintf(stderr,"PREP_READY_BRANCH %s\n",immediate?"immediate":"pending");
  if(immediate){
   n=input_count();if(!sink.open(output_path,n,128,128,prep_output(prepared)))throw std::runtime_error("output open");
  }else{
   ready=std::async(std::launch::async,input_count).share();
   opening=std::async(std::launch::async,[&](){size_t count=ready.get();return sink.open(output_path,count,128,128,prep_output(prepared));});
  }
  p.make_queue();mark("queue");if(ready.valid())(void)ready.get();p.load(code_path,prepared);mark("code");if(!n)n=ready.get();mark("input_ready");
  p.allocate(n,prep_output(prepared));mark("allocate");
  std::memcpy(p.host_weights,prep_weights(prepared),656772);p.copy_bytes(p.weights,p.ordinary_agent,(656772+15)&~size_t(15));mark("weight_copy");

  p.upload_input(prep_input(prepared),n*16384*sizeof(float));mark("input_copy");

  std::future<void> retired;
  auto retire_once=[&](){
   try{
    retired=std::async(std::launch::async,[prepared,profile](){
     double t=profile?clock_now():0.;
     prep_retire_uploaded(prepared);
     if(profile)std::fprintf(stderr,"RETIRED_MS %.6f\n",(clock_now()-t)*1000.);
    });
   }catch(const std::system_error&){/* thread unavailable, original synchronous cleanup */}
  };
  retire_once();
  for(size_t off=0;off<n;off+=96){
   int bn=std::min<size_t>(96,n-off);p.forward(bn,off);mark("batch");if(off==0&&opening.valid()&&!opening.get())throw std::runtime_error("output open");
   if(!sink.write_at(p.output+off*16384,off*16384,size_t(bn)*16384))throw std::runtime_error("output append");
  }
  mark("last_written");
  if(!sink.finish(output_path))throw std::runtime_error("output close");mark("output_done");
  if(retired.valid())retired.get();
  p.cleanup();mark("cleanup");return 0;
 }catch(const UnsupportedTopology&){return 78;}catch(const std::exception&e){std::fprintf(stderr,"run_hsa: %s\n",e.what());return 70;}
}
