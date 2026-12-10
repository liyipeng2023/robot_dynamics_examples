set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

# 1. 完善搜索根路径
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu /usr/lib/aarch64-linux-gnu)

# 2. 关键：设置目标机库的架构后缀，让 CMake 知道去 lib/aarch64-linux-gnu 找
set(CMAKE_LIBRARY_ARCHITECTURE aarch64-linux-gnu)

# 3. 针对特定的库直接“指路”
#set(OpenCV_DIR /usr/lib/aarch64-linux-gnu/lib/cmake/opencv4)
#set(ZMQ_DIR /usr/lib/aarch64-linux-gnu)
#set(Protobuf_DIR /usr/aarch64-linux-gnu/lib/cmake/protobuf) # 指向你手动编译的 3.21.3

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)

set(PROTOBUF_PROTOC_EXECUTABLE /usr/bin/protoc)