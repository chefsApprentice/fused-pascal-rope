// End-to-end: the shipped entry point must run every variant and exit 0. This
// catches a variant that builds but no longer agrees with the oracle, plus the
// argv selection path. Set FUSEDROPE_DEMO to the built executable's path.

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int run(const std::string& exe, const std::string& args) {
    const std::string cmd = exe + args + " > /dev/null 2>&1";
    const int status = std::system(cmd.c_str());
    std::printf("%s %s -> exit %d\n", exe.c_str(), args.empty() ? "(all)" : args.c_str(), status);
    return status;
}

} // namespace

int main() {
    const char* env = std::getenv("FUSEDROPE_DEMO");
    if (env == nullptr) {
        std::printf("FAIL FUSEDROPE_DEMO is not set\n");
        return 1;
    }
    const std::string exe = env;
    int failures = 0;
    failures += run(exe, "") != 0;
    failures += run(exe, " fused") != 0;
    failures += run(exe, " persistent") != 0;
    failures += run(exe, " naive unfused") != 0;
    // An unknown name selects nothing; main must still exit 0, not crash.
    failures += run(exe, " not_a_variant") != 0;
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all demo checks passed\n");
    return 0;
}
