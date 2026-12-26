#define _POSIX_C_SOURCE 200112L
#include <cupti.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static FILE *trace;

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *max_records)
{
    *size = 1 << 20;
    *max_records = 0;
    void *aligned = NULL;
    if (posix_memalign(&aligned, 16, *size)) abort();
    *buffer = aligned;
}

static void CUPTIAPI complete(CUcontext context, uint32_t stream,
                             uint8_t *buffer, size_t size, size_t valid)
{
    (void)size;
    if (valid) {
        flockfile(trace);
        CUpti_Activity *record = NULL;
        CUptiResult status;
        while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
            if (record->kind == CUPTI_ACTIVITY_KIND_MEMORY_POOL) {
                const CUpti_ActivityMemoryPool3 *pool = (const CUpti_ActivityMemoryPool3 *)record;
                fprintf(trace, "# driver_pool,%" PRIu64 ",%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u\n",
                    pool->timestamp, pool->memoryPoolOperationType, pool->deviceId, pool->address,
                    pool->size, pool->utilizedSize, pool->isManagedPool);
                continue;
            }
            if (record->kind != CUPTI_ACTIVITY_KIND_MEMORY2) continue;
            const CUpti_ActivityMemory4 *m = (const CUpti_ActivityMemory4 *)record;
            fprintf(trace, "%" PRIu64 ",%u,%u,%" PRIu64 ",%" PRIu64 ",%u,%u,%u,%u,%u,%u,%s\n",
                m->timestamp, m->memoryOperationType, m->memoryKind, m->address, m->bytes,
                m->processId, m->deviceId, m->contextId, m->streamId, m->isAsync,
                m->correlationId, m->source ? m->source : "");
        }
        if (status != CUPTI_ERROR_MAX_LIMIT_REACHED)
            fprintf(trace, "# read_status,%u\n", status);
        size_t dropped = 0;
        status = cuptiActivityGetNumDroppedRecords(context, stream, &dropped);
        fprintf(trace, "# dropped,%zu,%u\n", dropped, status);
        funlockfile(trace);
    }
    free(buffer);
}

int capture_begin(const char *path)
{
    trace = fopen(path, "w");
    if (!trace) return -1;
    fputs("ns,operation,kind,address,bytes,pid,device,context,stream,async,correlation,source\n", trace);
    CUptiResult status = cuptiActivityRegisterCallbacks(request, complete);
    if (status != CUPTI_SUCCESS) return (int)status;
    status = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2);
    if (status != CUPTI_SUCCESS) return (int)status;
    return (int)cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY_POOL);
}

int capture_marker(const char *label)
{
    uint64_t at = 0;
    CUptiResult status = cuptiGetTimestamp(&at);
    flockfile(trace);
    fprintf(trace, "# marker,%" PRIu64 ",%s\n", at, label);
    funlockfile(trace);
    return (int)status;
}

int capture_end(void)
{
    CUptiResult status = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY2);
    if (status != CUPTI_SUCCESS) return (int)status;
    status = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY_POOL);
    if (status != CUPTI_SUCCESS) return (int)status;
    status = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    fflush(trace);
    return (int)status;
}
