#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x03080000
#include <Python.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <pthread.h>
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static void*engine;
extern void* prep_start(const char*,const char*,unsigned);
extern void prep_destroy(void*);
extern int prep_normalize_raw(void*);
static int(*run)(const char*,const char*,const char*,const char*,void*);
PyMODINIT_FUNC PyInit__dec_entry(void);
static PyObject* infer(PyObject*self,PyObject*args,PyObject*kwargs){
 const char*input;const char*output;const char*device;char*keys[]={"input_path","output_path","device",NULL};
 if(!PyArg_ParseTupleAndKeywords(args,kwargs,"sss",keys,&input,&output,&device))return NULL;
 if(strcmp(device,"cuda:0")&&strcmp(device,"cuda")){PyErr_SetString(PyExc_ValueError,"single allocated DCU required");return NULL;}
 Dl_info info;char root[PATH_MAX],pfile[PATH_MAX],efile[PATH_MAX],weights[PATH_MAX],code[PATH_MAX],error[1024]={0};int rc=0;
 if(!dladdr((void*)PyInit__dec_entry,&info)||!info.dli_fname||strlen(info.dli_fname)>=sizeof(root)){PyErr_SetString(PyExc_RuntimeError,"cannot locate entry library");return NULL;}
 strcpy(root,info.dli_fname);char*slash=strrchr(root,'/');if(!slash){PyErr_SetString(PyExc_RuntimeError,"entry path must be absolute");return NULL;}*slash=0;
 if(snprintf(pfile,sizeof(pfile),"%s/lib/libprepare_cpu.so",root)>=(int)sizeof(pfile)||snprintf(efile,sizeof(efile),"%s/lib/libhsa_engine.so",root)>=(int)sizeof(efile)||snprintf(weights,sizeof(weights),"%s/weights/model.bin",root)>=(int)sizeof(weights)||snprintf(code,sizeof(code),"%s/lib/model.hsaco",root)>=(int)sizeof(code)){PyErr_SetString(PyExc_RuntimeError,"package path too long");return NULL;}
 Py_BEGIN_ALLOW_THREADS
 pthread_mutex_lock(&lock);
 {
   void*state=prep_start(input,weights,3);
   if(!state){snprintf(error,sizeof(error),"CPU prepare failed");rc=71;}
   else {
    if(!engine)engine=dlopen(efile,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);
    if(!engine){snprintf(error,sizeof(error),"%s",dlerror());rc=71;}
    else {if(!run)run=(int(*)(const char*,const char*,const char*,const char*,void*))dlsym(engine,"run_hsa");
     if(!run){snprintf(error,sizeof(error),"native ABI missing");rc=71;}else rc=run(input,output,weights,code,state);
    }
    if(rc==78){
     rc=prep_normalize_raw(state);
     if(!rc){
      static void*fallback=NULL;char ff[PATH_MAX];snprintf(ff,sizeof(ff),"%s/lib/libhsa_reference.so",root);
      if(!fallback)fallback=dlopen(ff,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);
      if(!fallback){snprintf(error,sizeof(error),"fallback load: %s",dlerror());rc=71;}
      else{int(*fn)(const char*,const char*,const char*,const char*,void*)=dlsym(fallback,"run_hsa");if(!fn)rc=71;else rc=fn(input,output,weights,code,state);}
     }
    }
    prep_destroy(state);
   }
 }
 pthread_mutex_unlock(&lock);
 Py_END_ALLOW_THREADS
 if(rc){PyErr_Format(PyExc_RuntimeError,"native inference failed: %d %s",rc,error);return NULL;}
 return Py_BuildValue("");
}
static PyMethodDef methods[]={{"main",(PyCFunction)infer,METH_VARARGS|METH_KEYWORDS,"Run complete fresh HSA inference."},{NULL,NULL,0,NULL}};
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"_dec_entry",NULL,-1,methods};
PyMODINIT_FUNC PyInit__dec_entry(void){return PyModule_Create(&mod);}
