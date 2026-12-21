function(ggml_xdna_enable_release_defaults)
    foreach(tool IN ITEMS llama-cli llama-server llama-bench)
        target_sources(${tool} PRIVATE "${GGML_XDNA_ROOT}/scripts/release-init.c")
    endforeach()
endfunction()

cmake_language(DEFER CALL ggml_xdna_enable_release_defaults)
