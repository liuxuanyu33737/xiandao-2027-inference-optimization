#define _GNU_SOURCE
#define _LARGEFILE64_SOURCE
#include <sys/mman.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <errno.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#ifndef ENABLE_HINT
#define ENABLE_HINT 0
#endif
#ifndef TOUCH_MODE
#define TOUCH_MODE 0
#endif
static void*(*map_fn)(void*,size_t,int,int,int,off_t);
static void*(*map64_fn)(void*,size_t,int,int,int,off64_t);
static uint64_t attempts,bytes,successes,touches,workers_used;
struct part{char*ptr;size_t bytes;};
static void fill_range(void*ptr,size_t n){
#if TOUCH_MODE>=3
 long page_query=sysconf(_SC_PAGESIZE);size_t page=page_query>0?(size_t)page_query:4096;
 volatile unsigned char*p=ptr;
 for(size_t i=0;i<n;i+=page)p[i]=0;
#else
 memset(ptr,0,n);
#endif
}
static void*zero_part(void*arg){struct part*p=arg;fill_range(p->ptr,p->bytes);return 0;}
static void prefault(void*p,size_t n){
 unsigned workers=1;
#if TOUCH_MODE==2 || TOUCH_MODE==4
 cpu_set_t allowed;
 if(sched_getaffinity(0,sizeof(allowed),&allowed)==0){unsigned count=CPU_COUNT(&allowed);workers=count<4?count:4;if(!workers)workers=1;}
#endif
 if(workers==1){fill_range(p,n);__sync_fetch_and_add(&workers_used,1);return;}
 const size_t huge=2ull*1024*1024;
 size_t chunk=(((n+workers-1)/workers)+huge-1)&~(huge-1);
 pthread_t thread[3];struct part args[3];int started[3]={};unsigned used=1;
 for(unsigned i=1;i<workers;++i){
  size_t offset=i*chunk;if(offset>=n)break;
  args[i-1].ptr=(char*)p+offset;args[i-1].bytes=n-offset<chunk?n-offset:chunk;
  if(pthread_create(&thread[i-1],0,zero_part,&args[i-1])==0){started[i-1]=1;++used;}
  else zero_part(&args[i-1]);
 }
 fill_range(p,n<chunk?n:chunk);
 for(unsigned i=0;i<workers-1;++i)if(started[i])pthread_join(thread[i],0);
 __sync_fetch_and_add(&workers_used,used);
}
static void hint(void*p,size_t n,int prot,int flags,void*caller){
 if(!(ENABLE_HINT||TOUCH_MODE)||p==MAP_FAILED||n<32ull*1024*1024||n>128ull*1024*1024||
    (prot&(PROT_READ|PROT_WRITE))!=(PROT_READ|PROT_WRITE)||!(flags&MAP_PRIVATE)||!(flags&MAP_ANONYMOUS))return;
 Dl_info info;
 if(!dladdr(caller,&info)||!info.dli_fname||!strstr(info.dli_fname,"libhsa-runtime64"))return;
 int saved=errno;__sync_fetch_and_add(&attempts,1);__sync_fetch_and_add(&bytes,n);
 if(ENABLE_HINT&&madvise(p,n,MADV_HUGEPAGE)==0)__sync_fetch_and_add(&successes,1);
 if(TOUCH_MODE){prefault(p,n);__sync_fetch_and_add(&touches,1);}
 errno=saved;
}
void*mmap(void*a,size_t n,int p,int f,int d,off_t o){
 if(!map_fn)map_fn=dlvsym(RTLD_NEXT,"mmap","GLIBC_2.2.5");
 void*r=map_fn(a,n,p,f,d,o);hint(r,n,p,f,__builtin_return_address(0));return r;
}
void*mmap64(void*a,size_t n,int p,int f,int d,off64_t o){
 if(!map64_fn)map64_fn=dlvsym(RTLD_NEXT,"mmap64","GLIBC_2.2.5");
 void*r=map64_fn(a,n,p,f,d,o);hint(r,n,p,f,__builtin_return_address(0));return r;
}
void thp_hint_stats(uint64_t*out){out[0]=attempts;out[1]=bytes;out[2]=successes;}
void thp_hint_stats_ex(uint64_t*out){thp_hint_stats(out);out[3]=touches;out[4]=workers_used;}
#ifdef QUEUE_PAGES_DIAGNOSTIC
__attribute__((destructor))static void stats(){fprintf(stderr,"QUEUE_PAGES attempts=%lu bytes=%lu advice=%lu prefault_regions=%lu worker_total=%lu\n",attempts,bytes,successes,touches,workers_used);}

#endif
