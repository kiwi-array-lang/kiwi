#ifndef KIWI_H
#define KIWI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kiwi_session kiwi_t;

typedef enum {
  KIWI_DEVICE_AUTO = 0,
  KIWI_DEVICE_CPU  = 1,
  KIWI_DEVICE_GPU  = 2,
} kiwi_device_t;

typedef enum {
  KIWI_OK     = 0,
  KIWI_PARSE  = 1,
  KIWI_TYPE   = 2,
  KIWI_NAME   = 3,
  KIWI_DOMAIN = 4,
  KIWI_RANK   = 5,
  KIWI_NYI    = 6,
  KIWI_LENGTH = 7,
  KIWI_INDEX  = 8,
  KIWI_DEVICE = 9,
  KIWI_ERROR  = 10,
  KIWI_OOM    = 11,
  KIWI_CANCELLED = 12,
} kiwi_status_t;

typedef enum {
  KIWI_DTYPE_BOOL = 0,
  KIWI_DTYPE_U8   = 1,
  KIWI_DTYPE_I32  = 2,
  KIWI_DTYPE_I64  = 3,
  KIWI_DTYPE_F32  = 4,
  KIWI_DTYPE_F64  = 5,
  KIWI_DTYPE_I8   = 6,
  KIWI_DTYPE_I16  = 7,
  KIWI_DTYPE_F16  = 8,
  KIWI_DTYPE_BF16 = 9,
} kiwi_dtype_t;

/* Borrowed views owned by the session; valid until the next kiwi_eval or kiwi_destroy. */
typedef struct {
  kiwi_status_t status;
  bool          echoed;
  const char*   text; /* Trace lines, then any echoed result. Traces may precede an error. */
  size_t        text_len;
  const char*   display_mime; /* NULL when plain text only */
  size_t        display_mime_len;
  const char*   display_data;
  size_t        display_data_len;
} kiwi_result_t;

/* Zero-copy borrowed view of a dense global array; valid until next eval/mutation. */
typedef struct {
  kiwi_dtype_t dtype;
  const void*  data;
  size_t       len;
  size_t       ndim;
  int64_t      dims[8];
} kiwi_array_view_t;

typedef enum {
  KIWI_TOK_PLAIN        = 0,
  KIWI_TOK_NUMBER       = 1,
  KIWI_TOK_STRING       = 2,
  KIWI_TOK_SYMBOL       = 3,
  KIWI_TOK_IDENTIFIER   = 4,
  KIWI_TOK_BUILTIN      = 5,
  KIWI_TOK_ADVERB       = 6,
  KIWI_TOK_COMMENT      = 7,
  KIWI_TOK_PUNCTUATION  = 8,
  KIWI_TOK_LAMBDA_BRACE = 9,
} kiwi_tok_kind_t;

typedef struct {
  uint32_t kind;  /* kiwi_tok_kind_t */
  uint32_t start; /* UTF-8 byte offset */
  uint32_t end;   /* UTF-8 byte offset */
} kiwi_tok_t;

/* Lifecycle */
kiwi_t*       kiwi_create(kiwi_device_t device);
/* Serial CPU session. Cap live session allocator bytes, including scratch and
 * output buffers. Excludes the handle, external allocations and process overhead.
 * Returns NULL if initialization cannot fit. No buffer pool. */
kiwi_t*       kiwi_create_limited(size_t max_bytes);
/* CPU session with independent memory and worker limits. Zero selects
 * unlimited bytes or automatic workers. Workers include the caller (1..16).
 * Small budgets cap the pool at one worker per 8 MiB, minimum one. */
kiwi_t*       kiwi_create_cpu(size_t max_bytes, size_t workers);
size_t        kiwi_worker_count(kiwi_t* s);
/* Returns 1 for a limited session. All outputs are required. */
int           kiwi_memory_usage(kiwi_t* s, size_t* live, size_t* peak, size_t* rejected);
/* Set true from another thread while the session is alive. Cancellation is
 * cooperative and sticky. Clear only after evaluation has unwound. The owner
 * must synchronize destruction with all calls, including this one. */
void          kiwi_set_cancelled(kiwi_t* s, bool flag);
void          kiwi_destroy(kiwi_t* s);

/* Evaluation (zero FFI alloc/free per call; output pointers are session-owned) */
kiwi_status_t kiwi_eval(kiwi_t* s, const char* src, size_t src_len, kiwi_result_t* out);

/* Apache Arrow C Data Interface & C Stream Interface (standard zero-dep ABI) */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
struct ArrowSchema {
  const char* format;
  const char* name;
  const char* metadata;
  int64_t flags;
  int64_t n_children;
  struct ArrowSchema** children;
  struct ArrowSchema* dictionary;
  void (*release)(struct ArrowSchema*);
  void* private_data;
};

struct ArrowArray {
  int64_t length;
  int64_t null_count;
  int64_t offset;
  int64_t n_buffers;
  int64_t n_children;
  const void** buffers;
  struct ArrowArray** children;
  struct ArrowArray* dictionary;
  void (*release)(struct ArrowArray*);
  void* private_data;
};
#endif

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
  int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
  int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
  const char* (*get_last_error)(struct ArrowArrayStream*);
  void (*release)(struct ArrowArrayStream*);
  void* private_data;
};
#endif

/* Typed N-D numeric tensor interop */
kiwi_status_t kiwi_set_array(kiwi_t* s, const char* name, size_t name_len,
                             kiwi_dtype_t dtype, const void* data,
                             const int64_t* dims, size_t ndim);
kiwi_status_t kiwi_get_array(kiwi_t* s, const char* name, size_t name_len,
                             kiwi_array_view_t* out);

/* Apache Arrow C Data / Stream Interface interop (vectors, strings, symbols, nulls, tables).
 * kiwi_export_arrow is zero-copy for numeric/bool/symbol payloads; exported buffers stay valid
 * even after kiwi_destroy(s) until the consumer invokes out_array->release(out_array). */
kiwi_status_t kiwi_import_arrow(kiwi_t* s, const char* name, size_t name_len,
                                const struct ArrowSchema* schema,
                                const struct ArrowArray* array);
kiwi_status_t kiwi_import_arrow_stream(kiwi_t* s, const char* name, size_t name_len,
                                       struct ArrowArrayStream* stream);
kiwi_status_t kiwi_export_arrow(kiwi_t* s, const char* name, size_t name_len,
                                struct ArrowSchema* out_schema,
                                struct ArrowArray* out_array);

/* Remap symbol indices to per-column dictionaries in first-use order. */
kiwi_status_t kiwi_export_arrow_compact(kiwi_t* s, const char* name, size_t name_len,
                                        struct ArrowSchema* out_schema,
                                        struct ArrowArray* out_array);

/* Streaming flat Parquet. Borrow an empty output fd at offset zero, the fields
 * and their unique UTF-8 names through destroy. A NULL compressor selects
 * uncompressed pages. Otherwise supply ZSTD_compress or an ABI-compatible
 * function. Create returns NULL on failure. Discard partial files on any error.
 * Submit one column per field in order, repeating for each row group.
 * Arrow buffers are trusted and borrowed only for the call (offset zero,
 * 1..1000000 rows). Use b, C/c/s/i/l, e/f/g, u or I with a u dictionary. Timestamps use
 * signed microseconds. An optional packed boolean mask marks missing strings.
 * Finish once, then always destroy. Neither operation closes the descriptor. */
typedef struct kiwi_parquet_writer kiwi_parquet_writer_t;
typedef enum {
    KIWI_PQ_BOOLEAN = 0, KIWI_PQ_BIGINT = 2, KIWI_PQ_DOUBLE = 5,
    KIWI_PQ_VARCHAR = 6, KIWI_PQ_TIMESTAMP = 10
} kiwi_parquet_kind_t;
typedef struct { const char *name; uint32_t kind; } kiwi_parquet_field_t;
typedef size_t (*kiwi_zstd_fn)(void *, size_t, const void *, size_t, int);
kiwi_parquet_writer_t *kiwi_parquet_create(int fd, const kiwi_parquet_field_t *fields,
                                          size_t count, kiwi_zstd_fn compress);
/* Use Parquet codec IDs 0 (uncompressed), 1 (Snappy), 6 (Zstd), 7 (LZ4_RAW).
 * The callback always uses the kiwi_zstd_fn signature. Return bytes written
 * or zero on failure. Use a NULL callback only with codec 0. */
kiwi_parquet_writer_t *kiwi_parquet_create_codec(int fd, const kiwi_parquet_field_t *fields,
                                                size_t count, uint32_t codec, kiwi_zstd_fn compress);
kiwi_status_t kiwi_parquet_column(kiwi_parquet_writer_t *, const struct ArrowSchema *,
                                  const struct ArrowArray *, const struct ArrowArray *mask);
/* Copy one prevalidated, immutable Zstd chunk matching the current field.
 * prefix is the dictionary's byte length including its page header. Use
 * nulls=-1 for unknown, NULL for missing exact bounds, and one bit per
 * Parquet encoding ID. raw includes headers. Offsets are rebuilt. */
typedef struct {
    uint64_t start, length, raw, prefix;
    int64_t nulls;
    const uint8_t *min; size_t min_len;
    const uint8_t *max; size_t max_len;
    uint32_t encodings, codec;
} kiwi_parquet_chunk_t;
kiwi_status_t kiwi_parquet_copy(kiwi_parquet_writer_t *, int fd, size_t rows,
                                const kiwi_parquet_chunk_t *);
kiwi_status_t kiwi_parquet_finish(kiwi_parquet_writer_t *);
void kiwi_parquet_destroy(kiwi_parquet_writer_t *);

/* Diagnostics & stateless syntax highlighting */
/* Returns 1 for a located evaluation failure. Lines and UTF-8 byte columns start at 1. */
int kiwi_error_location(kiwi_t* s, uint32_t* line, uint32_t* column);
/* A caller-chosen source ID follows functions into later evaluations.
 * Zero means untagged or unavailable. No source registry is retained. */
kiwi_status_t kiwi_eval_tagged(kiwi_t* s, const char* src, size_t src_len, kiwi_result_t* out, uint32_t source_id);
uint32_t kiwi_error_source_id(kiwi_t* s);
const char*   kiwi_status_name(kiwi_status_t status);
const char*   kiwi_runtime_info(kiwi_t* s, size_t* out_len);
size_t        kiwi_tokenize(const char* src, size_t src_len,
                            kiwi_tok_t* out, size_t out_cap);

/* DLPack C ABI (standard zero-dep CPU & CUDA/ROCm VRAM N-D tensor exchange) */
#ifndef DLPACK_VERSION
typedef struct {
  int32_t device_type; /* 1=kDLCPU, 2=kDLCUDA, 8=kDLMetal, 10=kDLROCM */
  int32_t device_id;
} DLDevice;

typedef struct {
  uint8_t  code;  /* 0=kDLInt, 1=kDLUInt, 2=kDLFloat, 4=kDLBfloat, 6=kDLBool */
  uint8_t  bits;
  uint16_t lanes;
} DLDataType;

typedef struct {
  void*      data;
  DLDevice   device;
  int32_t    ndim;
  DLDataType dtype;
  int64_t*   shape;
  int64_t*   strides;
  uint64_t   byte_offset;
} DLTensor;

struct DLManagedTensor {
  DLTensor   dl_tensor;
  void*      manager_ctx;
  void     (*deleter)(struct DLManagedTensor* self);
};
#endif

/* Exports a Kiwi dense tensor zero-copy via DLPack (retains buffer + session until deleter runs;
 * when allow_gpu != 0 and the tensor is resident in CUDA/ROCm VRAM, exports the VRAM pointer directly).
 * kiwi_import_dlpack consumes `managed` and invokes `managed->deleter(managed)` on success. */
kiwi_status_t kiwi_export_dlpack(kiwi_t* s, const char* name, size_t name_len,
                                 int allow_gpu, struct DLManagedTensor** out_managed);
kiwi_status_t kiwi_import_dlpack(kiwi_t* s, const char* name, size_t name_len,
                                 struct DLManagedTensor* managed);

#ifdef __cplusplus
}
#endif

#endif /* KIWI_H */
