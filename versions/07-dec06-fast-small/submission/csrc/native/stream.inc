#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
class MaskOutput {
 std::string pending;int fd=-1;size_t remaining=0;
 static bool write_all(int fd,const void*raw,size_t n){
  const char*p=static_cast<const char*>(raw);
  while(n){ssize_t k=::write(fd,p,n);if(k<0&&errno==EINTR)continue;if(k<=0)return false;p+=k;n-=k;}return true;
 }
 public:
 ~MaskOutput(){if(fd>=0)::close(fd);if(!pending.empty())unlink(pending.c_str());}
 bool open(const char*path,size_t n,size_t h,size_t w){
  pending=path;fd=::open(path,O_WRONLY|O_CREAT|O_TRUNC|O_DIRECT,0666);if(fd<0){pending.clear();return false;}
  std::string head="{'descr': '|u1', 'fortran_order': False, 'shape': ("+std::to_string(n)+", "+std::to_string(h)+", "+std::to_string(w)+"), }";
  head.append(4096-11-head.size(),' ');head.push_back('\n');
  void*buf=nullptr;if(posix_memalign(&buf,4096,4096))return false;std::memset(buf,0,4096);
  unsigned char pre[10]={0x93,'N','U','M','P','Y',1,0,static_cast<unsigned char>(head.size()&255),static_cast<unsigned char>(head.size()>>8)};
  std::memcpy(buf,pre,10);std::memcpy(static_cast<char*>(buf)+10,head.data(),head.size());
  bool ok=write_all(fd,buf,4096);std::free(buf);remaining=n*h*w;return ok;
 }
 bool append(const uint8_t*data,size_t n){
  if(n>remaining||n%4096)return false;bool ok;
  if(reinterpret_cast<uintptr_t>(data)%4096){void*p=nullptr;if(posix_memalign(&p,4096,n))return false;std::memcpy(p,data,n);ok=write_all(fd,p,n);std::free(p);}
  else ok=write_all(fd,data,n);
  if(ok)remaining-=n;return ok;
 }
 bool write_at(const uint8_t* data,size_t offset,size_t length){
        if(offset>remaining || length>remaining-offset)return false;
        off_t pos=4096+offset;
        while(length){
            ssize_t n=pwrite(fd,data,length,pos);
            if(n<0 && errno==EINTR)continue;
            if(n<=0)return false;
            pos+=n;data+=n;length-=n;
        }
        return true;
    }
    bool finish(const char*){int rc=::close(fd);fd=-1;if(rc)return false;pending.clear();return true;}
};
