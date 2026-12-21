#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x03080000
#include <Python.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <pthread.h>
#include "overlap_ipc.h"
extern char**environ;
PyMODINIT_FUNC PyInit__dec_entry(void);
static pthread_mutex_t lifecycle_lock=PTHREAD_MUTEX_INITIALIZER;
static pid_t pending_child=-1;
static int collect_pending(void){
 if(pending_child<=0)return 0;
 int status=0;pid_t rc;
 do{rc=waitpid(pending_child,&status,0);}while(rc<0&&errno==EINTR);
 pending_child=-1;
 return rc<0||!WIFEXITED(status)||WEXITSTATUS(status)!=0;
}
static void complete_at_python_exit(void){
 struct timespec t;unsigned long long before=0,after=0;
 if(getenv("OVERLAP_PROFILE")){clock_gettime(CLOCK_MONOTONIC,&t);before=(unsigned long long)t.tv_sec*1000000000ull+t.tv_nsec;}
 pthread_mutex_lock(&lifecycle_lock);int failed=collect_pending();pthread_mutex_unlock(&lifecycle_lock);
 if(getenv("OVERLAP_PROFILE")){clock_gettime(CLOCK_MONOTONIC,&t);after=(unsigned long long)t.tv_sec*1000000000ull+t.tv_nsec;fprintf(stderr,"FINAL_EXIT_WAIT %llu %llu %d\n",before,after,failed);}

 if(failed){
  fprintf(stderr,"native worker failed during final exit\n");
  /* Fatal error path only: normal C exit runs remaining C destructors. */
  exit(71);
 }
}

static int write_at(int fd,const void*raw,size_t length,off_t off){
 const char*p=raw;while(length){ssize_t n=pwrite(fd,p,length,off);if(n<0&&errno==EINTR)continue;if(n<=0)return -1;p+=n;length-=n;off+=n;}return 0;
}
#include "output_pool.h"
static int read_message(int fd,IpcMessage*msg){
 char*p=(char*)msg;size_t left=sizeof(*msg);while(left){ssize_t n=read(fd,p,left);if(n<0&&errno==EINTR)continue;if(n<=0)return -1;p+=n;left-=n;}return 0;
}
static int execute(const char*root,const char*input,const char*output,char*error,size_t errlen){
 uint64_t stamps[8]={0};unsigned used=0;
 #define STAMP() do{struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);stamps[used++]=(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}while(0)
 STAMP();
 int mem=-1,pipefd[2]={-1,-1},file=-1,rc=1,status=0;pid_t child=-1;void*map=MAP_FAILED;size_t capacity=0,total=0,written=0;int finished=0;size_t issued=0;struct output_pool pool;int pool_started=0;
 char executable[PATH_MAX],temp[PATH_MAX]={0};struct stat st;
 if(stat(input,&st)||st.st_size<=0||st.st_size>(1ull<<34)){snprintf(error,errlen,"input file unavailable or too large");goto end;}
 capacity=((size_t)st.st_size/4+4095)&~(size_t)4095;
 mem=memfd_create("inference-masks",MFD_CLOEXEC);if(mem<0||ftruncate(mem,capacity))goto system_error;
 map=mmap(NULL,capacity,PROT_READ|PROT_WRITE,MAP_SHARED,mem,0);if(map==MAP_FAILED)goto system_error;
 if(pipe2(pipefd,O_CLOEXEC))goto system_error;
 /* Keep source descriptors distinct from the two child destinations. */
 int m2=fcntl(mem,F_DUPFD_CLOEXEC,210);if(m2<0)goto system_error;close(mem);mem=m2;
 int p2=fcntl(pipefd[1],F_DUPFD_CLOEXEC,210);if(p2<0)goto system_error;close(pipefd[1]);pipefd[1]=p2;
 if(snprintf(executable,sizeof(executable),"%s/bin/infer_worker",root)>=sizeof(executable)){snprintf(error,errlen,"worker path too long");goto end;}
 /* Explicit system ELF loader also supports ZIP extractors that discard executable bits. */
 const char*loader="/lib64/ld-linux-x86-64.so.2";
 char*args[]={(char*)loader,executable,(char*)root,(char*)input,(char*)output,"ipc",NULL};
 posix_spawn_file_actions_t actions;int spawn_rc=posix_spawn_file_actions_init(&actions);if(spawn_rc){errno=spawn_rc;goto system_error;}
 posix_spawn_file_actions_adddup2(&actions,mem,IPC_MEMORY_FD);
 posix_spawn_file_actions_adddup2(&actions,pipefd[1],IPC_NOTIFY_FD);
 spawn_rc=posix_spawn(&child,loader,&actions,NULL,args,environ);posix_spawn_file_actions_destroy(&actions);
 if(spawn_rc){child=-1;errno=spawn_rc;goto system_error;}close(pipefd[1]);pipefd[1]=-1;STAMP();
 for(;;){
  IpcMessage message;if(read_message(pipefd[0],&message)){snprintf(error,errlen,"worker ended before complete output");goto end;}
  if(message.kind==1 && file>=0){
   if(message.offset!=total/16384||message.length!=((128ull<<32)|128ull)){snprintf(error,errlen,"output shape changed");goto end;}
   continue;
  }
  if(message.kind==1||message.kind==5){
   if(file>=0||!message.offset||(message.length>>32)!=128||(uint32_t)message.length!=128||message.offset>capacity/16384){snprintf(error,errlen,"invalid worker shape");goto end;}
   total=message.offset*16384;
   if(snprintf(temp,sizeof(temp),"%s",output)>=sizeof(temp)){temp[0]=0;snprintf(error,errlen,"output path too long");goto end;}
   file=open(temp,O_WRONLY|O_CREAT|(message.kind==5?O_EXCL:O_TRUNC)|O_DIRECT|O_CLOEXEC,0666);
   if(file<0){temp[0]=0;if(message.kind==5&&errno==EEXIST)continue;goto system_error;}
   if(ftruncate(file,4096+total))goto system_error;
   void*head=NULL;if(posix_memalign(&head,4096,4096)){errno=ENOMEM;goto system_error;}
   memset(head,' ',4096);unsigned char pre[10]={0x93,'N','U','M','P','Y',1,0,246,15};memcpy(head,pre,10);
   int len=snprintf((char*)head+10,4085,"{'descr': '|u1', 'fortran_order': False, 'shape': (%llu, 128, 128), }",(unsigned long long)message.offset);
   if(len<0||len>=4085){free(head);snprintf(error,errlen,"output shape header overflow");goto end;}
   ((char*)head)[10+len]=' ';((char*)head)[4095]='\n';int q=write_at(file,head,4096,0);free(head);if(q)goto system_error;
   if(output_pool_start(&pool,file,map))goto system_error;pool_started=1;
  }else if(message.kind==2){
   if(file<0||message.offset>total||message.length>total-message.offset||message.offset%4096||message.length%4096){snprintf(error,errlen,"invalid worker data block");goto end;}
   if(message.offset!=written){snprintf(error,errlen,"out-of-order output block");goto end;}
   written+=message.length;
   // Stop nonfinal writes at whole filesystem block boundaries.
   size_t cut=written==total?written:((written+4096)/524288)*524288;
   if(written!=total)cut=cut>4096?cut-4096:0;
   if(cut>issued&&output_pool_submit(&pool,issued,cut-issued))goto system_error;
   issued=cut;
  }else if(message.kind==3){if(file<0||written!=total){snprintf(error,errlen,"incomplete worker masks");goto end;}finished=1;break;}
  else{snprintf(error,errlen,"invalid worker message");goto end;}
 }
 output_pool_seal(&pool);
 if(output_pool_wait(&pool))goto system_error;
 STAMP();if(close(file)){file=-1;goto system_error;}file=-1;STAMP();
 /* Wait for all user-space inference and cleanup before returning.
    Only normal kernel/process exit may overlap Python finalization. */
 IpcMessage ack;
 if(read_message(pipefd[0],&ack)||ack.kind!=4||ack.offset!=0||ack.length!=0){snprintf(error,errlen,"worker cleanup acknowledgement missing or failed");goto end;}
 pid_t done;
 do{done=waitpid(child,&status,WNOHANG);}while(done<0&&errno==EINTR);
 if(done<0)goto system_error;
 if(done==child){if(!WIFEXITED(status)||WEXITSTATUS(status)!=0){child=-1;snprintf(error,errlen,"worker exit failed");goto end;}}
 else pending_child=child;
 child=-1;STAMP();
 temp[0]=0;rc=0;goto end;
system_error:snprintf(error,errlen,"system error: %s",strerror(errno));
end:
 if(pool_started){output_pool_destroy(&pool);pool_started=0;}
 if(file>=0)close(file);if(temp[0])unlink(temp);
 if(child>0){/* Only abort this call's own child, never another task. */if(!finished)kill(child,SIGTERM);while(waitpid(child,&status,0)<0&&errno==EINTR){}}
 if(pipefd[0]>=0)close(pipefd[0]);if(pipefd[1]>=0)close(pipefd[1]);if(map!=MAP_FAILED)munmap(map,capacity);if(mem>=0)close(mem);
 STAMP();if(getenv("OVERLAP_PROFILE")){fprintf(stderr,"PARENT_STAMPS");for(unsigned i=0;i<used;i++)fprintf(stderr," %llu",(unsigned long long)stamps[i]);fputc('\n',stderr);}
 return rc;
}
static PyObject*infer(PyObject*self,PyObject*args,PyObject*kwargs){
 const char*input,*output,*device;char*keys[]={"input_path","output_path","device",NULL};
 if(!PyArg_ParseTupleAndKeywords(args,kwargs,"sss",keys,&input,&output,&device))return NULL;
 if(strcmp(device,"cuda:0")&&strcmp(device,"cuda")){PyErr_SetString(PyExc_ValueError,"single allocated DCU required");return NULL;}
 Dl_info info;char root[PATH_MAX],error[1024]={0};
 if(!dladdr((void*)PyInit__dec_entry,&info)||!info.dli_fname||strlen(info.dli_fname)>=sizeof(root)){PyErr_SetString(PyExc_RuntimeError,"cannot locate entry");return NULL;}
 strcpy(root,info.dli_fname);char*slash=strrchr(root,'/');if(!slash){PyErr_SetString(PyExc_RuntimeError,"entry path must be absolute");return NULL;}*slash=0;
 int rc;
 Py_BEGIN_ALLOW_THREADS
 pthread_mutex_lock(&lifecycle_lock);
 if(collect_pending()){snprintf(error,sizeof(error),"previous worker exit failed");rc=1;}
 else rc=execute(root,input,output,error,sizeof(error));
 pthread_mutex_unlock(&lifecycle_lock);
 Py_END_ALLOW_THREADS
 if(rc){PyErr_Format(PyExc_RuntimeError,"native worker inference failed: %s",error);return NULL;}return Py_BuildValue("");
}
static PyMethodDef methods[]={{"main",(PyCFunction)infer,METH_VARARGS|METH_KEYWORDS,"Complete inference, including worker exit."},{NULL,NULL,0,NULL}};
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"_dec_entry",NULL,-1,methods};
PyMODINIT_FUNC PyInit__dec_entry(void){
 static int registered;
 if(!registered){if(Py_AtExit(complete_at_python_exit)){PyErr_SetString(PyExc_RuntimeError,"cannot register mandatory worker cleanup");return NULL;}registered=1;}
 return PyModule_Create(&mod);
}
