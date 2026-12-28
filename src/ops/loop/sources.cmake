target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../wrapper/loop.cpp")
target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/launcher/loop.cu")
