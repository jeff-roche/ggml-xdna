/* Read-only release instrumentation: NPU context loads and timeline waits,
 * and the interval from the last NPU wait to the next RADV submission. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <drm/amdxdna_accel.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <time.h>

static int (*real_ioctl)(int, unsigned long, ...);
static _Thread_local int accel_fd = -1;
static _Thread_local uint64_t last_wait;

__attribute__((constructor)) static void init(void) {
    real_ioctl = dlsym(RTLD_NEXT, "ioctl");
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
}

int ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *arg = va_arg(args, void *);
    va_end(args);

    const int wait = fd == accel_fd && request == DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT;
    const int submit = last_wait && request == DRM_IOCTL_AMDGPU_CS;
    const uint64_t start = wait || submit ? now_ns() : 0;
    const int result = real_ioctl(fd, request, arg);
    const int saved_errno = errno;

    if (request == DRM_IOCTL_AMDXDNA_CONFIG_HWCTX && result == 0) {
        fputs("xdna-ioctl: config\n", stderr);
    } else if (request == DRM_IOCTL_AMDXDNA_EXEC_CMD && result == 0) {
        accel_fd = fd;
        fputs("xdna-ioctl: exec\n", stderr);
    } else if (wait && result == 0) {
        last_wait = now_ns();
        fprintf(stderr, "xdna-ioctl: wait_ns=%" PRIu64 "\n", last_wait - start);
    } else if (wait) {
        last_wait = 0;
        fprintf(stderr, "xdna-ioctl: wait_error=%d\n", saved_errno);
    } else if (submit && result == 0) {
        fprintf(stderr, "xdna-ioctl: handoff_ns=%" PRIu64 "\n", start - last_wait);
        last_wait = 0;
    }
    errno = saved_errno;
    return result;
}
