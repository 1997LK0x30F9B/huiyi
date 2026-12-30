// HuiYi built-in offline LLM bridge over llama.cpp (libllama + libmtmd).
// One handle keeps one GGUF model (+ its mmproj vision projector) loaded; chats run on one thread.
// API used by src/HuiYi.Android/Platform/AndroidLocalLlm.cs.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#define HUIYI_API __declspec(dllexport)
#else
#define HUIYI_API __attribute__((visibility("default")))
#endif

namespace {

struct huiyi_llm {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    mtmd_context * mctx = nullptr;
    std::string mmproj_path;
    int n_ctx = 4096;
    int n_batch = 128;
    int gpu_layers = 0;
    std::atomic<bool> cancel{false};
    std::mutex gate;
};

void write_error(char * err, int err_len, const char * message) {
    if (!err || err_len <= 0) return;
    if (!message) message = "";
    int n = (int) std::strlen(message);
    if (n > err_len - 1) n = err_len - 1;
    std::memcpy(err, message, (size_t) n);
    err[n] = '\0';
}

// Applies the model's chat template (llama.cpp's built-in ones), falling back to a plain transcript.
std::string build_prompt(const huiyi_llm & h, const char * const * roles, const char * const * contents, int n_messages)
{
    std::vector<llama_chat_message> chat;
    chat.reserve((size_t) n_messages);
    size_t total_chars = 0;
    for (int i = 0; i < n_messages; i++) {
        const char * role = roles[i] ? roles[i] : "user";
        const char * content = contents[i] ? contents[i] : "";
        chat.push_back({role, content});
        total_chars += std::strlen(role) + std::strlen(content);
    }
    const char * tmpl = llama_model_chat_template(h.model, nullptr);
    if (tmpl) {
        std::vector<char> buf(total_chars * 2 + 1024);
        int32_t n = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, buf.data(), (int32_t) buf.size());
        if (n > 0 && (size_t) n <= buf.size()) return std::string(buf.data(), (size_t) n);
        if (n > (int32_t) buf.size()) {
            buf.resize((size_t) n + 1);
            n = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, buf.data(), (int32_t) buf.size());
            if (n > 0) return std::string(buf.data(), (size_t) n);
        }
    }
    std::string prompt;
    for (const auto & m : chat) {
        prompt += m.role;
        prompt += ": ";
        prompt += m.content;
        prompt += "\n";
    }
    prompt += "assistant: ";
    return prompt;
}

void token_callback_bridge(const char * piece, void * user) {
    // user is the C callback + its context, packed by huiyi_llm_chat.
    using cb_t = void (*)(const char *, void *);
    auto * pair = static_cast<std::pair<cb_t, void *> *>(user);
    if (pair && pair->first) pair->first(piece, pair->second);
}

} // namespace

extern "C" {

/// Name of the GPU backend llama.cpp can use here, or "cpu" when none.
HUIYI_API const char * huiyi_llm_backend(void)
{
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) return ggml_backend_dev_name(dev);
    }
    return "cpu";
}

HUIYI_API huiyi_llm * huiyi_llm_open(const char * model_path, const char * mmproj_path, int n_ctx, int n_threads,
                                     int n_gpu_layers, char * err, int err_len)
{
    if (!model_path || !*model_path) {
        write_error(err, err_len, "no model path");
        return nullptr;
    }
    llama_backend_init();

    auto * h = new huiyi_llm();
    h->n_ctx = n_ctx > 0 ? n_ctx : 4096;
    h->n_batch = 128;

    llama_model_params mparams = llama_model_default_params();
    // GPU when the build has a backend and the device offers one; llama.cpp falls back to CPU by itself.
    mparams.n_gpu_layers = n_gpu_layers;
    h->gpu_layers = n_gpu_layers;
    // Weights stay mmapped from the GGUF (clean pages the OS can drop under pressure instead of
    // killing the app) and arch-marked tensors are read on demand, llama.cpp's own version of the
    // disk tier: the model file is the backing store, RAM only holds what is being used.
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    h->model = llama_model_load_from_file(model_path, mparams);
    if (!h->model) {
        write_error(err, err_len, "failed to load model");
        delete h;
        return nullptr;
    }
    h->vocab = llama_model_get_vocab(h->model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) h->n_ctx;
    cparams.n_batch = (uint32_t) h->n_batch;
    cparams.n_threads = n_threads > 0 ? n_threads : 4;
    // Quantised KV cache: halve the context's memory (a phone has little to spare).
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    cparams.n_threads_batch = cparams.n_threads;
    h->ctx = llama_init_from_model(h->model, cparams);
    if (!h->ctx) {
        write_error(err, err_len, "failed to create context");
        llama_model_free(h->model);
        delete h;
        return nullptr;
    }
    llama_set_n_threads(h->ctx, cparams.n_threads, cparams.n_threads_batch);

    // The vision projector (~0.7 GB for the 2B model) is loaded on the first image and released after
    // the answer, so a text-only session never pays for it.
    if (mmproj_path && *mmproj_path) h->mmproj_path = mmproj_path;
    return h;
}

HUIYI_API void huiyi_llm_close(huiyi_llm * h)
{
    if (!h) return;
    if (h->mctx) mtmd_free(h->mctx);
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    delete h;
}

HUIYI_API void huiyi_llm_cancel(huiyi_llm * h)
{
    if (h) h->cancel.store(true);
}

static bool ensure_mmproj(huiyi_llm * h, char * err, int err_len)
{
    if (h->mctx) return true;
    if (h->mmproj_path.empty()) {
        write_error(err, err_len, "no mmproj configured");
        return false;
    }
    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu = h->gpu_layers != 0;
    vparams.n_threads = 4;
    vparams.print_timings = false;
    vparams.warmup = false;
    h->mctx = mtmd_init_from_file(h->mmproj_path.c_str(), h->model, vparams);
    if (!h->mctx) {
        write_error(err, err_len, "failed to load mmproj");
        return false;
    }
    return true;
}

HUIYI_API int huiyi_llm_chat(huiyi_llm * h, const char * const * roles, const char * const * contents, int n_messages,
                             const char * image_path, int max_tokens,
                             void (*cb)(const char * piece, void * user), void * user,
                             char * err, int err_len)
{
    if (!h || !h->ctx) {
        write_error(err, err_len, "model not loaded");
        return 1;
    }
    if (n_messages <= 0) {
        write_error(err, err_len, "empty prompt");
        return 1;
    }
    std::lock_guard<std::mutex> lock(h->gate);
    h->cancel.store(false);

    // A fresh conversation each call: drop whatever the last one left in the KV cache.
    llama_memory_clear(llama_get_memory(h->ctx), true);
    llama_perf_context_reset(h->ctx);

    const bool want_image = image_path && *image_path;
    std::vector<std::string> texts(n_messages);
    std::vector<const char *> msg_contents(n_messages);
    for (int i = 0; i < n_messages; i++) texts[i] = contents[i] ? contents[i] : "";
    if (want_image) {
        const std::string marker = mtmd_default_marker();
        // Attach the screenshot to the last user turn, where the model's template expects media.
        int target = -1;
        for (int i = n_messages - 1; i >= 0; i--) {
            if (roles[i] && std::strcmp(roles[i], "user") == 0) { target = i; break; }
        }
        if (target < 0) target = n_messages - 1;
        texts[target] = marker + texts[target];
    }
    for (int i = 0; i < n_messages; i++) msg_contents[i] = texts[i].c_str();

    std::string prompt = build_prompt(*h, roles, msg_contents.data(), n_messages);

    llama_pos n_past = 0;
    int rc = 0;
    if (want_image) {
        if (!ensure_mmproj(h, err, err_len)) return 2;
        mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        mtmd_helper_bitmap_wrapper bitmap = mtmd_helper_bitmap_init_from_file(h->mctx, image_path, false, opt);
        if (!bitmap.bitmap) {
            write_error(err, err_len, "failed to read image");
            return 2;
        }
        mtmd_input_text input{};
        input.text = prompt.c_str();
        input.text_len = prompt.size();
        input.add_special = true;
        input.parse_special = true;
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bitmaps[1] = { bitmap.bitmap };
        rc = mtmd_tokenize(h->mctx, chunks, &input, bitmaps, 1);
        if (rc == 0) rc = mtmd_helper_eval_chunks(h->mctx, h->ctx, chunks, 0, 0, h->n_batch, true, &n_past);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bitmap.bitmap);
        if (rc != 0) {
            write_error(err, err_len, "failed to evaluate prompt");
            return 4;
        }
    } else {
        // Text only: no vision projector is loaded at all, so a notes request costs just the text model.
        // A negative return is how llama_tokenize reports how many tokens it needs.
        int32_t n = llama_tokenize(h->vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
        if (n < 0) n = -n;
        if (n <= 0) {
            write_error(err, err_len, "failed to tokenize prompt");
            return 3;
        }
        std::vector<llama_token> tokens((size_t) n);
        n = llama_tokenize(h->vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), n, true, true);
        if (n <= 0) {
            write_error(err, err_len, "failed to tokenize prompt");
            return 3;
        }
        tokens.resize((size_t) n);
        if ((int) tokens.size() >= h->n_ctx) {
            write_error(err, err_len, "prompt exceeds context");
            return 4;
        }
        llama_batch_ext * sbatch = llama_batch_ext_init(h->ctx);
        for (size_t i = 0; i < tokens.size(); ) {
            llama_batch_ext_clear(sbatch);
            size_t take = 0;
            for (; i + take < tokens.size() && (int) take < h->n_batch; take++) {
                llama_batch_ext_add_token(sbatch, 0, tokens[i + take]);
                llama_pos pos = n_past + (llama_pos) take;
                llama_batch_ext_set_pos(sbatch, (int32_t) take, &pos);
            }
            bool last = i + take >= tokens.size();
            if (last) llama_batch_ext_set_output_logits(sbatch, (int32_t) take - 1, true);
            rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, sbatch);
            if (rc < 0) break;
            n_past += (llama_pos) take;
            i += take;
        }
        llama_batch_ext_free(sbatch);
        if (rc < 0) {
            write_error(err, err_len, "failed to evaluate prompt");
            return 4;
        }
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.2f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch_ext * batch = llama_batch_ext_init(h->ctx);
    int limit = max_tokens > 0 ? max_tokens : 1024;
    int status = 0;
    for (int i = 0; i < limit; i++) {
        if (h->cancel.load()) break;
        llama_token id = llama_sampler_sample(smpl, h->ctx, -1);
        llama_sampler_accept(smpl, id);
        if (llama_vocab_is_eog(h->vocab, id)) break;
        char piece[512];
        int pn = llama_token_to_piece(h->vocab, id, piece, (int) sizeof(piece), 0, true);
        if (pn > 0 && cb) {
            piece[pn < (int) sizeof(piece) ? pn : (int) sizeof(piece) - 1] = '\0';
            cb(piece, user);
        }
        if (i + 1 >= limit) break;
        llama_batch_ext_clear(batch);
        llama_batch_ext_add_token(batch, 0, id);
        llama_pos pos = n_past;
        llama_batch_ext_set_pos(batch, 0, &pos);
        llama_batch_ext_set_output_logits(batch, 0, true);
        n_past++;
        if (n_past >= (llama_pos) h->n_ctx) break;
        rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc < 0) {
            write_error(err, err_len, "decode failed");
            status = 6;
            break;
        }
    }
    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);

    // Release the vision projector again: the next text request should not pay ~0.7 GB for it.
    if (want_image && h->mctx) {
        mtmd_free(h->mctx);
        h->mctx = nullptr;
    }
    if (status != 0) return status;
    return 0;
}

} // extern "C"
