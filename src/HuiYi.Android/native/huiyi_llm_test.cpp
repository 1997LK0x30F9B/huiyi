// Host smoke test for huiyi_llm.cpp: loads a GGUF (+ mmproj), asks one question, prints the reply and peak RSS.
// usage: huiyi_llm_test <model.gguf> <mmproj.gguf> "<prompt>" [image]
#include <cstdio>
#include <cstring>
#include <string>
#include <cstdlib>
#include <sys/resource.h>

extern "C" {
struct huiyi_llm;
const char * huiyi_llm_backend(void);
huiyi_llm * huiyi_llm_open(const char * model_path, const char * mmproj_path, int n_ctx, int n_threads, int n_gpu_layers, char * err, int err_len);
void huiyi_llm_close(huiyi_llm * h);
int huiyi_llm_chat(huiyi_llm * h, const char * const * roles, const char * const * contents, int n_messages,
                   const char * image_path, int max_tokens, void (*cb)(const char *, void *), void * user,
                   char * err, int err_len);
}

static void on_piece(const char * piece, void * user) {
    auto * out = static_cast<std::string *>(user);
    out->append(piece);
    std::fputs(piece, stdout);
    std::fflush(stdout);
}

static void rss_breakdown() {
    FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0 || std::strncmp(line, "RssAnon:", 8) == 0 || std::strncmp(line, "RssFile:", 8) == 0)
            std::printf("  %s", line);
    }
    std::fclose(f);
}

static long peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.gguf mmproj.gguf \"prompt\" [image]\n", argv[0]);
        return 2;
    }
    char err[512] = {0};
    auto * h = huiyi_llm_open(argv[1], argv[2], argc > 5 ? atoi(argv[5]) : 2048, 4, argc > 6 ? atoi(argv[6]) : 0, err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "open failed: %s\n", err);
        return 1;
    }
    std::printf("loaded on %s, peak RSS %ld MB\n", huiyi_llm_backend(), peak_rss_mb());
    rss_breakdown();
    const char * roles[] = {"system", "user"};
    const char * contents[] = {"你是一个会议助手，用简体中文回答，简洁准确。", argv[3]};
    std::string reply;
    const char * image = argc > 4 ? argv[4] : nullptr;
    int rc = huiyi_llm_chat(h, roles, contents, 2, image, 256, on_piece, &reply, err, sizeof(err));
    std::printf("\n-- rc=%d err=%s\n-- reply (%zu chars)\n-- peak RSS %ld MB\n", rc, err, reply.size(), peak_rss_mb());
    rss_breakdown();
    huiyi_llm_close(h);
    return rc == 0 ? 0 : 1;
}
