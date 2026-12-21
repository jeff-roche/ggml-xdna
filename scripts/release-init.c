#include <stdlib.h>

/* Run before llama.cpp initializes its backends. Preserve explicit user settings. */
__attribute__((constructor)) static void ggml_xdna_release_init(void) {
    if (getenv("GGML_XDNA_DISABLE_SHARED") == NULL) {
        setenv("GGML_XDNA_KERNEL_DIR", "auto", 0);
    }
}
