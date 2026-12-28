// Exercise the resolved file's actual loader, without opening a volume or fetching CT.
#include "src/cpp/zarr/store_metadata.cpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
namespace fs = std::filesystem;
using namespace vcr::catalog;
using vcr::zarr::catalogManifest;
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
    std::cout << "ok " << msg << std::endl;
}
int main() {
    const char* dir = std::getenv("VC_READER_CACHE_DIR");
    if (!dir || !*dir || !fs::is_directory(dir) || !fs::is_empty(dir))
        throw std::runtime_error("run with an empty temporary VC_READER_CACHE_DIR");
    const std::string source(kDefaultManifestUrl);
    const auto path = catalogCacheFile(source);
    check(path.parent_path() == fs::path(dir), "private cache");
    auto manifest = [](const std::string& name) {
        return R"({"samples": {")" + name + R"(": {"sample": {"id": ")" + name + R"(", "properties": {}}}}})";
    };
    std::ofstream(path) << manifest("Before");
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::ofstream(path.string()+".info.json") << vcr::zarr::Json{{"source",source},{"checked_at",now}}.dump();
    const auto first = catalogManifest(false);
    check(first && first->samples.at(0).id == "Before", "initial catalog");
    check(first == cachedManifest(path) && first == catalogManifest(true), "online and offline share one manifest");
    const fs::path next = path.string() + ".new";
    std::ofstream(next) << manifest("After");
    fs::rename(next,path);
    const auto second = catalogManifest(false);
    check(second && second != first && second->samples.at(0).id == "After", "online uses replacement");
    check(second == catalogManifest(true), "offline sees replacement");
    check(first->samples.at(0).id == "Before", "original handle intact");
    fs::rename(path, next);
    check(!catalogManifest(true), "missing file has no stale offline result");
}
