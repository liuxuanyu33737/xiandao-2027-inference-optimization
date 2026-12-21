#ifndef OUTPUT_POOL_H
#define OUTPUT_POOL_H
#include <pthread.h>
struct output_job{size_t offset,length;};
struct output_pool{
 pthread_mutex_t mutex;pthread_cond_t changed,ready;pthread_t threads[8];
 struct output_job jobs[8];unsigned head,count,active,threads_started;int stopping,error,fd;const char*memory;
};
static void*output_thread(void*raw){
 struct output_pool*p=raw;
 for(;;){
  pthread_mutex_lock(&p->mutex);while(!p->count&&!p->stopping)pthread_cond_wait(&p->ready,&p->mutex);
  if(!p->count&&p->stopping){pthread_mutex_unlock(&p->mutex);return NULL;}
  struct output_job job=p->jobs[p->head];p->head=(p->head+1)%8;p->count--;p->active++;if(p->count==7)pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
  int rc=write_at(p->fd,p->memory+job.offset,job.length,4096+job.offset),err=errno;
  pthread_mutex_lock(&p->mutex);p->active--;if(rc&&!p->error)p->error=err?err:EIO;if(p->error||(!p->count&&!p->active))pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
 }
}
static int output_pool_start(struct output_pool*p,int fd,const void*memory){
 memset(p,0,sizeof(*p));p->fd=fd;p->memory=memory;
 int rc=pthread_mutex_init(&p->mutex,NULL);if(rc){errno=rc;return -1;}
 rc=pthread_cond_init(&p->changed,NULL);if(rc){pthread_mutex_destroy(&p->mutex);errno=rc;return -1;}
 rc=pthread_cond_init(&p->ready,NULL);if(rc){pthread_cond_destroy(&p->changed);pthread_mutex_destroy(&p->mutex);errno=rc;return -1;}
 for(unsigned k=0;k<8;k++)if(!pthread_create(p->threads+p->threads_started,NULL,output_thread,p))p->threads_started++;
 return 0;
}
static int output_pool_submit(struct output_pool*p,size_t offset,size_t length){
 if(!p->threads_started)return write_at(p->fd,p->memory+offset,length,4096+offset);
 pthread_mutex_lock(&p->mutex);while(p->count==8&&!p->error)pthread_cond_wait(&p->changed,&p->mutex);
 if(p->error){int err=p->error;pthread_mutex_unlock(&p->mutex);errno=err;return -1;}
 p->jobs[(p->head+p->count)%8]=(struct output_job){offset,length};p->count++;pthread_cond_signal(&p->ready);pthread_mutex_unlock(&p->mutex);return 0;
}
static void output_pool_seal(struct output_pool*p){pthread_mutex_lock(&p->mutex);p->stopping=1;pthread_cond_broadcast(&p->ready);pthread_mutex_unlock(&p->mutex);}
static int output_pool_wait(struct output_pool*p){
 pthread_mutex_lock(&p->mutex);while(p->count||p->active)pthread_cond_wait(&p->changed,&p->mutex);int err=p->error;pthread_mutex_unlock(&p->mutex);if(err){errno=err;return -1;}return 0;
}
static void output_pool_destroy(struct output_pool*p){
 pthread_mutex_lock(&p->mutex);p->stopping=1;pthread_cond_broadcast(&p->ready);pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
 for(unsigned k=0;k<p->threads_started;k++)pthread_join(p->threads[k],NULL);
 pthread_cond_destroy(&p->ready);pthread_cond_destroy(&p->changed);pthread_mutex_destroy(&p->mutex);
}
#endif

