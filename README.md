# robo_data_engine

面向机器人多传感器数据对齐的 C++17 时间同步核心库（`robo_sync`），涵盖无序线性最近邻（B01）、有序二分最近邻（B02）、批量双指针同步（B03）、闭区间时间窗口视图（B05）、全局最优一对一分配（B06）以及多路最小时间跨度同步（B07）。

## 快速构建与测试

### 一键运行全量 CTest 与生成测试报告
```bash
./scripts/run_tests.sh
```

### 手动 CMake 构建与运行
```bash
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --verbose
./build/main
```

## 文档导航
- **API 参考文档**：[docs/api_reference.md](docs/api_reference.md)
- **数据流与业务逻辑图解**：[src/nearest_neighbor.md](src/nearest_neighbor.md)
- **版本更新记录**：[CHANGELOG.md](CHANGELOG.md)
