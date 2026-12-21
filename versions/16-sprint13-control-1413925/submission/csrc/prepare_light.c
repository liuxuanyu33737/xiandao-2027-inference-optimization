#define _GNU_SOURCE
#include "overlap_ipc.h"
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
typedef struct {char* ip;char* wp;float *x,*w;size_t dims[3];unsigned cap;pthread_t thread;int started,joined,rc;void*file_map;size_t file_map_bytes;void*output_map;size_t output_bytes;void*codes[3];size_t code_bytes[3];int work_done;} Prep;
typedef struct {const float*src;float*dst;size_t first,last;int rc;} Task;
static void* norm(void*raw){
 Task*t=raw;
 for(size_t b=t->first;b<t->last;b++){
  const float*v=t->src+b*16384;float*z=t->dst+b*16384;double sum=0;
  for(size_t i=0;i<16384;i++){if(!isfinite(v[i])){t->rc=16;return 0;}sum+=(double)v[i];}
  double mean=sum/16384.0,sq=0;
  for(size_t i=0;i<16384;i++){double d=(double)v[i]-mean;sq+=d*d;}
  double sd=sqrt(sq/16384.0);
  if(sd==0)memset(z,0,16384*4);
  else for(size_t i=0;i<16384;i++)z[i]=(float)(((double)v[i]-mean)/sd);
 }
 return 0;
}
static int header(FILE*f,size_t*dims,long*offset){
 unsigned char pre[12];if(fread(pre,1,8,f)!=8||memcmp(pre,"\223NUMPY",6))return 10;
 uint32_t h=0;
 if(pre[6]==1){uint16_t a;if(fread(&a,2,1,f)!=1)return 10;h=a;}
 else if(pre[6]==2||pre[6]==3){if(fread(&h,4,1,f)!=1)return 10;}else return 10;
 if(!h||h>100000)return 10;
 char*s=calloc(h+1,1);if(!s)return 19;
 int rc=10;
 if(fread(s,1,h,f)!=h)goto end;
 if(!strstr(s,"'<f4'")&&!strstr(s,"\"<f4\"")&&!strstr(s,"'|f4'"))goto end;
 if(strstr(s,"'fortran_order': True")||strstr(s,"\"fortran_order\": True"))goto end;
 char*p=strstr(s,"'shape': (");if(!p)p=strstr(s,"\"shape\": (");if(!p)goto end;
 p=strchr(p,'(')+1;
 for(int k=0;k<3;k++){while(*p==' '||*p==',')p++;char*q;unsigned long long a=strtoull(p,&q,10);if(q==p||!a)goto end;dims[k]=a;p=q;}
 while(*p==' '||*p==',')p++;if(*p!=')'||dims[1]!=128||dims[2]!=128||dims[0]>(1ull<<31)/16384)goto end;
 *offset=ftell(f);rc=0;
 end:free(s);return rc;
}
static int code_read(Prep*p){
 char directory[PATH_MAX],path[PATH_MAX];if(strlen(p->wp)>=sizeof(directory))return 21;strcpy(directory,p->wp);char*q=strrchr(directory,'/');if(!q)return 21;*q=0;q=strrchr(directory,'/');if(!q)return 21;*q=0;
 const char*names[]={"model.hsaco","transfer.hsaco","head_project.hsaco"};
 for(int k=0;k<3;k++){
  if(snprintf(path,sizeof(path),"%s/lib/%s",directory,names[k])>=(int)sizeof(path))return 21;
  FILE*f=fopen(path,"rb");if(!f)return 21;if(fseek(f,0,SEEK_END)){fclose(f);return 21;}long bytes=ftell(f);if(bytes<=0||bytes>16777216){fclose(f);return 21;}rewind(f);
  p->codes[k]=malloc(bytes);p->code_bytes[k]=bytes;if(!p->codes[k]||fread(p->codes[k],1,bytes,f)!=(size_t)bytes){fclose(f);return 21;}fclose(f);
 }
 return 0;
}

static void* work(void*raw){
 Prep*p=raw;FILE*f=fopen(p->wp,"rb");if(!f){p->rc=12;return 0;}
 struct stat st;if(fstat(fileno(f),&st)||st.st_size!=656772){fclose(f);p->rc=12;return 0;}
 p->w=malloc(st.st_size);if(!p->w||fread(p->w,1,st.st_size,f)!=(size_t)st.st_size){fclose(f);p->rc=12;return 0;}fclose(f);
 f=fopen(p->ip,"rb");if(!f){p->rc=10;return 0;}
 long off=0;p->rc=header(f,p->dims,&off);if(p->rc){fclose(f);return 0;}
 size_t bytes=p->dims[0]*16384*4;
 if(fstat(fileno(f),&st)||st.st_size<off+(long)bytes){fclose(f);p->rc=10;return 0;}
 void*mapping=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fileno(f),0);
 if(mapping==MAP_FAILED){fclose(f);p->rc=10;return 0;}
 p->file_map=mapping;p->file_map_bytes=st.st_size;p->x=(float*)((char*)mapping+off);fclose(f);
 // A validated shape lets the parent create a new file while pages are fetched.
 IpcMessage shape={5,p->dims[0],(128ull<<32)|128ull};
 ssize_t sent;do{sent=write(IPC_NOTIFY_FD,&shape,sizeof(shape));}while(sent<0&&errno==EINTR);
 if(sent!=sizeof(shape)){p->rc=10;return 0;}
 volatile const unsigned char*pages=mapping;for(size_t i=0;i<(size_t)st.st_size;i+=4096)(void)pages[i];
 struct stat output_stat;size_t masks=p->dims[0]*16384;
 if(!fstat(IPC_MEMORY_FD,&output_stat)&&output_stat.st_size>=(off_t)masks){
  void*output=mmap(NULL,masks,PROT_READ|PROT_WRITE,MAP_SHARED,IPC_MEMORY_FD,0);
  if(output!=MAP_FAILED){p->output_map=output;p->output_bytes=masks;volatile unsigned char*pages=output;for(size_t i=0;i<masks;i+=4096)pages[i]=0;}
 }

 p->rc=code_read(p);return 0;
}
static void*work_marked(void*raw){work(raw);Prep*p=raw;__atomic_store_n(&p->work_done,1,__ATOMIC_RELEASE);return NULL;}
void* prep_start(const char*ip,const char*wp,unsigned cap){
 Prep*p=calloc(1,sizeof(Prep));if(!p)return 0;p->ip=strdup(ip);p->wp=strdup(wp);p->cap=cap;
 if(!p->ip||!p->wp){free(p->ip);free(p->wp);free(p);return 0;}
 p->started=pthread_create(&p->thread,0,work_marked,p)==0;if(!p->started)work_marked(p);return p;
}
int prep_wait(void*raw){Prep*p=raw;if(p->started&&!p->joined){pthread_join(p->thread,0);p->joined=1;}return p->rc;}
const float*prep_input(void*p){return ((Prep*)p)->x;}
const float*prep_weights(void*p){return ((Prep*)p)->w;}
size_t prep_dim(void*p,int i){return i>=0&&i<3?((Prep*)p)->dims[i]:0;}

/* Called only after the device reads have completed and input is deregistered.
   Leave failed unmaps in the Prep object for the ordinary teardown retry. */
void prep_retire_uploaded(void*raw){
 Prep*p=raw;
 if(p->file_map&&munmap(p->file_map,p->file_map_bytes)==0){
  p->file_map=NULL;p->x=NULL;p->file_map_bytes=0;
 }
 
 free(p->w);p->w=NULL;
 for(int k=0;k<3;k++){free(p->codes[k]);p->codes[k]=NULL;p->code_bytes[k]=0;}
}

void prep_destroy(void*raw){Prep*p=raw;if(!p)return;prep_wait(p);if(p->file_map)munmap(p->file_map,p->file_map_bytes);else free(p->x);if(p->output_map)munmap(p->output_map,p->output_bytes);for(int k=0;k<3;k++)free(p->codes[k]);free(p->w);free(p->ip);free(p->wp);free(p);}

int prep_normalize_raw(void*raw){Prep*p=raw;if(prep_wait(raw))return p->rc;if(p->file_map){size_t bytes=p->dims[0]*16384*4;void*memory=NULL;if(posix_memalign(&memory,4096,bytes))return p->rc=19;memcpy(memory,p->x,bytes);munmap(p->file_map,p->file_map_bytes);p->file_map=NULL;p->x=memory;}
 const float*src=p->x;
 cpu_set_t cpus;unsigned cap=1;
 if(!sched_getaffinity(0,sizeof(cpus),&cpus)){int n=CPU_COUNT(&cpus)-1;cap=n>0?(unsigned)n:1;}
 if(cap>p->cap)cap=p->cap;if(cap>p->dims[0])cap=p->dims[0];if(cap>3)cap=3;if(!cap)cap=1;
 Task tasks[3];pthread_t ts[3];int started[3]={0};
 for(unsigned k=0;k<cap;k++){tasks[k]=(Task){src,p->x,p->dims[0]*k/cap,p->dims[0]*(k+1)/cap,0};if(k)started[k]=pthread_create(ts+k,0,norm,tasks+k)==0;}
 norm(tasks);
 for(unsigned k=1;k<cap;k++){if(started[k])pthread_join(ts[k],0);else norm(tasks+k);}
 for(unsigned k=0;k<cap;k++)p->rc|=tasks[k].rc;

return p->rc;}

void*prep_output(void*raw){return ((Prep*)raw)->output_map;}

const void*prep_code(void*raw,int k,size_t*bytes){Prep*p=raw;if(k<0||k>=3){*bytes=0;return NULL;}*bytes=p->code_bytes[k];return p->codes[k];}

int prep_ready(void*raw){return __atomic_load_n(&((Prep*)raw)->work_done,__ATOMIC_ACQUIRE);}
