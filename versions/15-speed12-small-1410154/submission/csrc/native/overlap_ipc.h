#ifndef OVERLAP_IPC_H
#define OVERLAP_IPC_H
#include <stdint.h>
typedef struct {uint64_t kind,offset,length;} IpcMessage;
/* Per-call anonymous descriptors; no external service or persistent state. */
#define IPC_MEMORY_FD 200
#define IPC_NOTIFY_FD 201
#endif
