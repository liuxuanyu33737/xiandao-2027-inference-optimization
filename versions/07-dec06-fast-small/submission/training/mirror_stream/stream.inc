#include <unistd.h>

class MaskOutput {
    std::string pending;
    FILE* file=nullptr;
public:
    MaskOutput() = default;
    MaskOutput(const MaskOutput&) = delete;
    ~MaskOutput() {
        if(file) std::fclose(file);
        if(!pending.empty()) unlink(pending.c_str());
    }
    bool open(const char* path,size_t n,size_t h,size_t w) {
        pending=std::string(path)+".XXXXXX";
        int fd=mkstemp(pending.data());
        if(fd<0){pending.clear();return false;}
        file=fdopen(fd,"wb");
        if(!file){close(fd);return false;}
        std::string header="{'descr': '|u1', 'fortran_order': False, 'shape': ("+
            std::to_string(n)+", "+std::to_string(h)+", "+std::to_string(w)+"), }";
        header.append((64-(11+header.size())%64)%64,' ');
        header.push_back('\n');
        unsigned char prefix[10]={0x93,'N','U','M','P','Y',1,0,
            static_cast<unsigned char>(header.size()&255),static_cast<unsigned char>(header.size()>>8)};
        return std::fwrite(prefix,1,10,file)==10 && std::fwrite(header.data(),1,header.size(),file)==header.size();
    }
    bool append(const uint8_t* data,size_t n){return std::fwrite(data,1,n,file)==n;}
    bool finish(const char* path) {
        bool ok=std::fclose(file)==0;
        file=nullptr;
        if(!ok || std::rename(pending.c_str(),path)!=0)return false;
        pending.clear();
        return true;
    }
};
