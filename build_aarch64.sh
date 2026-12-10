# 创建并进入构建目录
mkdir -p build_aarch64 && cd build_aarch64

# 执行配置（替换为你实际的交叉编译器路径）
cmake .. -DCMAKE_TOOLCHAIN_FILE=../arm64_toolchain.cmake -DCMAKE_BUILD_TYPE=Release #-DBUILD_DEB_PACKAGE=ON

# 编译项目
make -j$(nproc)

#scp modular_robot_controller modular_robot@192.168.2.128:/home/modular_robot/project_1