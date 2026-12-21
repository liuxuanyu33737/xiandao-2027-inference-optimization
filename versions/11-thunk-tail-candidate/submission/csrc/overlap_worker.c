#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include "overlap_ipc.h"
static unsigned long long now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (unsigned long long)t.tv_sec*1000000000ull+t.tv_nsec;}
int main(int argc,char**argv){
 unsigned long long t0=now(),t1=0,t2=0,t3=0;
 if(argc!=5)return 64;
 char prep_path[PATH_MAX],engine_path[PATH_MAX],weights[PATH_MAX],code[PATH_MAX];
 if(snprintf(prep_path,sizeof(prep_path),"%s/lib/libprepare_cpu.so",argv[1])>=sizeof(prep_path)||
    snprintf(engine_path,sizeof(engine_path),"%s/lib/libhsa_engine.so",argv[1])>=sizeof(engine_path)||
    snprintf(weights,sizeof(weights),"%s/weights/model.bin",argv[1])>=sizeof(weights)||
    snprintf(code,sizeof(code),"%s/lib/model.hsaco",argv[1])>=sizeof(code))return 64;
 void*prep=dlopen(prep_path,RTLD_NOW|RTLD_LOCAL);if(!prep){fprintf(stderr,"prepare load: %s\n",dlerror());return 71;}
 void*(*start)(const char*,const char*,unsigned)=dlsym(prep,"prep_start");
 void(*destroy)(void*)=dlsym(prep,"prep_destroy");
 int(*normalize)(void*)=dlsym(prep,"prep_normalize_raw");
 if(!start||!destroy||!normalize)return 71;
 void*state=start(argv[2],weights,3);if(!state)return 71;t1=now();
 void*engine=dlopen(engine_path,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);int rc=71;
 if(!engine)fprintf(stderr,"engine load: %s\n",dlerror());
 else{
  int(*run)(const char*,const char*,const char*,const char*,void*)=dlsym(engine,"run_hsa");
  t2=now();if(run)rc=run(argv[2],argv[3],weights,code,state);
  if(rc==78){
   rc=normalize(state);
   if(!rc){
    snprintf(engine_path,sizeof(engine_path),"%s/lib/libhsa_reference.so",argv[1]);
    snprintf(code,sizeof(code),"%s/lib/model_reference.hsaco",argv[1]);
    void*fallback=dlopen(engine_path,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);
    if(!fallback){fprintf(stderr,"fallback load: %s\n",dlerror());rc=71;}
    else{run=dlsym(fallback,"run_hsa");rc=run?run(argv[2],argv[3],weights,code,state):71;}
   }
  }
 }
 t3=now();destroy(state);
 if(getenv("OVERLAP_PROFILE"))fprintf(stderr,"WORKER_STAMPS %llu %llu %llu %llu %llu\n",t0,t1,t2,t3,now());
 /* All inference and user-space resource cleanup has completed. */
 IpcMessage ack={4,(uint64_t)rc,0};ssize_t sent;
 do{sent=write(IPC_NOTIFY_FD,&ack,sizeof(ack));}while(sent<0&&errno==EINTR);
 if(sent!=sizeof(ack))return 71;
 /* Normal main return: all GPU/driver/process teardown is awaited by parent. */
 return rc;
}
