#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cerrno>
#include "overlap_ipc.h"
class MaskOutput {
 unsigned char*memory=nullptr;size_t capacity=0,total=0;bool borrowed=false;
 static bool notify(uint64_t kind,uint64_t offset,uint64_t length){
  IpcMessage message{kind,offset,length};ssize_t rc;
  do{rc=::write(IPC_NOTIFY_FD,&message,sizeof(message));}while(rc<0&&errno==EINTR);
  return rc==sizeof(message);
 }
public:
 ~MaskOutput(){if(memory&&!borrowed)::munmap(memory,capacity);}
 bool open(const char*,size_t n,size_t h,size_t w,void*shared=nullptr){
  struct stat s;if(fstat(IPC_MEMORY_FD,&s)||n>SIZE_MAX/h/w)return false;
  total=n*h*w;capacity=s.st_size;if(capacity<total)return false;
  if(shared){memory=static_cast<unsigned char*>(shared);borrowed=true;return notify(1,n,(uint64_t(h)<<32)|w);}
  void*p=mmap(nullptr,capacity,PROT_READ|PROT_WRITE,MAP_SHARED,IPC_MEMORY_FD,0);
  if(p==MAP_FAILED)return false;memory=static_cast<unsigned char*>(p);
  return notify(1,n,(uint64_t(h)<<32)|w);
 }
 bool write_at(const uint8_t*data,size_t offset,size_t length){
  if(!memory||offset>total||length>total-offset)return false;
  if(data!=memory+offset)std::memcpy(memory+offset,data,length);
  return notify(2,offset,length);
 }
 bool finish(const char*){return notify(3,0,0);}
};
