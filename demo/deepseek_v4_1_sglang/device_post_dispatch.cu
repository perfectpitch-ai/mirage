// DSV41_DEVICE_DISPATCHED_POST: device-dispatched post-verify graph.
//
// Builds one CUDA graph containing a tiny dispatch kernel followed by a switch conditional node whose six
// bodies are the pre-captured per-n post-verify graphs (n = 1..6, one per accepted count k = 0..5).  The
// dispatch kernel runs on the device after the verify graph's argmax completes:
//   k = number of leading entries where target argmax ids[id] == draft ids[id]   (the host's while loop)
//   *k_dev   = k
//   cudaGraphSetConditional(handle, k)
// pos_dev is written by the host-queued 4-B pinned H2D copy on the main stream before this graph launches.
// The conditional node then executes exactly body[k] = the existing device-inputs post graph for n = k+1.
// Every post kernel keeps its exact per-n shape/order/arithmetic; only the host k-dependent graph selection
// (and the two 4-byte pinned pos/k H2D copies, replaced by the dispatch kernel's stores) disappears.
//
// The parent graph is built and launched through the CUDA runtime API; the child graphs are the
// torch.cuda.CUDAGraph(keep_graph=True) raw cudaGraph_t handles of device_chain_graph.PostVerify.

#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

__global__ void dpost_dispatch_kernel(int* k_dev, const void* out_ids, const void* draft_ids,
                                      cudaGraphConditionalHandle handle,
                                      int ndraft, int out_i64,
                                      const int32_t* cap_ptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int k = 0;
  for (int j = 0; j < ndraft; ++j) {
    long long o = out_i64 ? (long long)((const int64_t*)out_ids)[j]
                          : (long long)((const int32_t*)out_ids)[j];
    long long d = (long long)((const int64_t*)draft_ids)[j];
    if (o == d) ++k;
    else break;
  }
  // (DSV41_ADAPT_RUNTIME_ROWS) optional live-row cap written by the device scorer or host plan:
  // at most cap_ptr[0] - 1 leading drafts may be accepted; clamp before committing k_dev and
  // selecting the per-n post graph so the post/dispatch and the host cap agree.
  if (cap_ptr) {
    int max_k = (int)cap_ptr[0] - 1;
    if (max_k < 0) max_k = 0;
    if (max_k > ndraft) max_k = ndraft;
    if (k > max_k) k = max_k;
  }
  *k_dev = k;
  cudaGraphSetConditional(handle, (unsigned int)k);
}

typedef struct DPostState {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cudaGraphNode_t knode;
  cudaGraphConditionalHandle handle;
  cudaGraph_t* bodies;          // CUDA-owned array from the conditional node's phGraph_out
  int* k_dev;
  const void* out_ids;
  const void* draft_ids;
  const void* cap_ptr;
  int ndraft;
  int out_i64;
  int device;
  void* args[7];
  cudaKernelNodeParams kp;
} DPostState;

// Returns 0 or a negative custom code / positive cudaError_t.
static int dpost_validate_child(cudaGraph_t cg) {
  size_t n = 0;
  cudaError_t e = cudaGraphGetNodes(cg, NULL, &n);
  if (e != cudaSuccess) return (int)e;
  if (n == 0) return -103;
  if (n > 65536) return -102;
  cudaGraphNode_t* nodes = (cudaGraphNode_t*)malloc(n * sizeof(cudaGraphNode_t));
  if (!nodes) return -100;
  e = cudaGraphGetNodes(cg, nodes, &n);
  int rc = (int)e;
  if (e == cudaSuccess) {
    for (size_t i = 0; i < n; ++i) {
      cudaGraphNodeType t;
      e = cudaGraphNodeGetType(nodes[i], &t);
      if (e != cudaSuccess) { rc = (int)e; break; }
      // Conditional bodies allow kernels, memcpys, memsets, empty and child graphs.  A nested child graph
      // (or a conditional) in a torch post graph is unexpected; refuse it so the caller falls back.
      if (!(t == cudaGraphNodeTypeKernel || t == cudaGraphNodeTypeMemcpy ||
            t == cudaGraphNodeTypeMemset || t == cudaGraphNodeTypeEmpty)) {
        rc = -101;
        break;
      }
    }
  }
  free(nodes);
  return rc;
}

extern "C" const char* dpost_error_string(int code) {
  if (code < 0) {
    switch (code) {
      case -100: return "dpost: invalid argument";
      case -101: return "dpost: child graph contains a node type not allowed in a conditional body";
      case -102: return "dpost: child graph has too many nodes";
      case -103: return "dpost: child graph is empty";
      case -104: return "dpost: conditional node did not populate its body graphs (phGraph_out)";
      case -105: return "dpost: out of memory";
      default: return "dpost: unknown custom error";
    }
  }
  return cudaGetErrorString((cudaError_t)code);
}

extern "C" void* dpost_create(void** child_graphs, int nchild,
                              const void* out_ids, int out_i64,
                              const void* draft_ids, int ndraft,
                              void* k_dev, const void* cap_ptr,
                              int device, int* err_out) {
  if (err_out) *err_out = 0;
  if (!child_graphs || nchild <= 0 || nchild > 32 || !out_ids || !draft_ids ||
      !k_dev || ndraft <= 0 || ndraft + 1 > nchild) {
    if (err_out) *err_out = -100;
    return NULL;
  }
  DPostState* st = (DPostState*)calloc(1, sizeof(DPostState));
  if (!st) {
    if (err_out) *err_out = -105;
    return NULL;
  }
  st->k_dev = (int*)k_dev;
  st->out_ids = out_ids;
  st->draft_ids = draft_ids;
  st->cap_ptr = cap_ptr;
  st->ndraft = ndraft;
  st->out_i64 = out_i64 ? 1 : 0;
  st->device = device;
  int rc = 0;
  cudaError_t e;

  e = cudaSetDevice(device);
  if (e != cudaSuccess) { rc = (int)e; goto fail; }

  for (int i = 0; i < nchild; ++i) {
    rc = dpost_validate_child((cudaGraph_t)child_graphs[i]);
    if (rc != 0) goto fail;
  }

  e = cudaGraphCreate(&st->graph, 0);
  if (e != cudaSuccess) { rc = (int)e; goto fail; }

  // The handle must belong to the graph before the dispatch kernel captures its value.
  e = cudaGraphConditionalHandleCreate(&st->handle, st->graph, 0, 0);
  if (e != cudaSuccess) { rc = (int)e; goto fail; }

  st->args[0] = &st->k_dev;
  st->args[1] = &st->out_ids;
  st->args[2] = &st->draft_ids;
  st->args[3] = &st->handle;
  st->args[4] = &st->ndraft;
  st->args[5] = &st->out_i64;
  st->args[6] = &st->cap_ptr;
  memset(&st->kp, 0, sizeof(st->kp));
  st->kp.func = (void*)dpost_dispatch_kernel;
  st->kp.gridDim = dim3(1, 1, 1);
  st->kp.blockDim = dim3(1, 1, 1);
  st->kp.sharedMemBytes = 0;
  st->kp.kernelParams = st->args;
  st->kp.extra = NULL;

  e = cudaGraphAddKernelNode(&st->knode, st->graph, NULL, 0, &st->kp);
  if (e != cudaSuccess) { rc = (int)e; goto fail; }

  {
    // cudaGraphNodeParams has a deleted default constructor in C++ (union member); zero it in raw storage.
    // phGraph_out is an OUT pointer: CUDA allocates and fills the array of `size` body graphs owned by the
    // conditional node (pass NULL in; read np->conditional.phGraph_out after cudaGraphAddNode returns).
    cudaGraphNodeParams* np = (cudaGraphNodeParams*)calloc(1, sizeof(cudaGraphNodeParams));
    if (!np) { rc = -105; goto fail; }
    np->type = cudaGraphNodeTypeConditional;
    np->conditional.handle = st->handle;
    np->conditional.type = cudaGraphCondTypeSwitch;
    np->conditional.size = (unsigned int)nchild;
    np->conditional.phGraph_out = NULL;
    np->conditional.ctx = NULL;  // current context
    cudaGraphNode_t condnode;
    e = cudaGraphAddNode(&condnode, st->graph, &st->knode, NULL, 1, np);
    if (e == cudaSuccess) st->bodies = np->conditional.phGraph_out;
    free(np);
    if (e != cudaSuccess) { rc = (int)e; goto fail; }
  }
  if (!st->bodies) { rc = -104; goto fail; }
  for (int i = 0; i < nchild; ++i) {
    if (!st->bodies[i]) { rc = -104; goto fail; }
  }

  // Body[i] is the exact per-n post-verify graph for n = i + 1 (k = i selects it).
  for (int i = 0; i < nchild; ++i) {
    cudaGraphNode_t childnode;
    e = cudaGraphAddChildGraphNode(&childnode, st->bodies[i], NULL, 0,
                                   (cudaGraph_t)child_graphs[i]);
    if (e != cudaSuccess) { rc = (int)e; goto fail; }
  }

  e = cudaGraphInstantiate(&st->exec, st->graph, 0);
  if (e != cudaSuccess) { rc = (int)e; goto fail; }

  if (err_out) *err_out = 0;
  return (void*)st;

fail:
  if (err_out) *err_out = rc;
  if (st->exec) cudaGraphExecDestroy(st->exec);
  if (st->graph) cudaGraphDestroy(st->graph);
  free(st);   // st->bodies is CUDA-owned (freed with the conditional node / graph)
  return NULL;
}

extern "C" int dpost_launch(void* hstate, void* stream) {
  if (!hstate) return -100;
  DPostState* st = (DPostState*)hstate;
  cudaError_t e = cudaSetDevice(st->device);
  if (e != cudaSuccess) return (int)e;
  e = cudaGraphLaunch(st->exec, (cudaStream_t)stream);
  return (int)e;
}

extern "C" void dpost_destroy(void* hstate) {
  if (!hstate) return;
  DPostState* st = (DPostState*)hstate;
  cudaSetDevice(st->device);
  if (st->exec) cudaGraphExecDestroy(st->exec);
  if (st->graph) cudaGraphDestroy(st->graph);
  free(st);   // st->bodies is CUDA-owned (freed with the conditional node / graph)
}


// DSV41_POST_FIXED_OPT: tiny side-stream helper that only computes k and n = k + 1 on the device (no
// cudaGraphSetConditional).  On the fixed post graph's side stream it feeds the draft tables and target
// commit (which run concurrently with the projection); the projection itself derives k/n locally.
// Same leading-equality rule and adaptive cap clamp as dpost_dispatch_kernel.
__global__ void dpost_kn_kernel(int* k_dev, int* n_dev, const void* out_ids, int out_i64,
                                const void* draft_ids, int ndraft, const int32_t* cap_ptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int k = 0;
  // Keep this scan text distinct from dpost_dispatch_kernel's _S6_OLD_LOOP anchor.
  for (int j = 0; j < ndraft; ++j) {
    long long o = out_i64 ? (long long)((const int64_t*)out_ids)[j]
                          : (long long)((const int32_t*)out_ids)[j];
    long long d = (long long)((const int64_t*)draft_ids)[j];
    if (o == d) ++k;
    else break;
  }
  if (cap_ptr) {
    int max_k = (int)cap_ptr[0] - 1;
    if (max_k < 0) max_k = 0;
    if (max_k > ndraft) max_k = ndraft;
    if (k > max_k) k = max_k;
  }
  *k_dev = k;
  *n_dev = k + 1;
}

// Graph-capturable launch of dpost_kn_kernel on `stream` (called inside torch.cuda.graph capture).
extern "C" int dpost_kn_launch(void* k_dev, void* n_dev, const void* out_ids, int out_i64,
                               const void* draft_ids, int ndraft, const void* cap_ptr,
                               int device, void* stream) {
  if (!k_dev || !n_dev || !out_ids || !draft_ids || ndraft <= 0) return -100;
  if (device >= 0) {
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return (int)e;
  }
  dpost_kn_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((int*)k_dev, (int*)n_dev, out_ids,
                                                     out_i64 ? 1 : 0, draft_ids, ndraft,
                                                     (const int32_t*)cap_ptr);
  return (int)cudaGetLastError();
}
