#include "engine.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gccore.h>
#include <ogc/lwp_watchdog.h>

#include "gx_matmul.h"
#include "llm.h"

// The console app's engines (source/main.c), in its order and with its names.
static const struct {
    const char *name, *short_name;
    int mode, out_mode;
    float headroom;
    int rescore_k;
} ENGINES[ENGINE_COUNT] = {
    {"CPU", "CPU", LLM_MODE_CPU, GXM_CLAMP8, 0.5f, 0},
    {"split (GPU classifier + CPU top-256)", "split", LLM_MODE_SPLIT, GXM_CLAMP8, 0.5f, 256},
    {"GPU, fast (clamp8)", "GPU fast", LLM_MODE_GPU, GXM_CLAMP8, 0.5f, 256},
    {"GPU, exact (exact11)", "GPU exact", LLM_MODE_GPU, GXM_EXACT11, 1.0f, 256},
};
#define GPU_FAST 2

static LlmModel model;
static LlmTokenizer tokenizer;
static const char *root = "sd:";
static int gpu_classifier, gpu_layers; // what got uploaded
static char folder[26];                // "NAME/" when /llama/model.txt picks a second model, else ""
static char model_note[96], gpu_note[160] = "GPU off", gpu_stats[160];

const char *engine_error(void) { return llm_error(); }
const char *engine_root(void) { return root; }
const char *engine_folder(void) { return folder; }
int engine_context(void) { return model.c.seq_len; }
const char *engine_name(int engine) { return ENGINES[engine].name; }
const char *engine_short_name(int engine) { return ENGINES[engine].short_name; }
const char *engine_model_note(void) { return model_note; }
const char *engine_gpu_note(void) { return gpu_note; }
const char *engine_gpu_stats(void) { return gpu_stats; }

int engine_available(int engine) {
    if (ENGINES[engine].mode == LLM_MODE_SPLIT) return gpu_classifier;
    if (ENGINES[engine].mode == LLM_MODE_GPU) return gpu_classifier && gpu_layers;
    return 1;
}

int engine_fastest(void) {
    int engine = GPU_FAST;
    while (!engine_available(engine)) engine--; // the CPU engine is always there
    return engine;
}

static void on_progress(size_t done, size_t total, void *user) {
    ((EngineProgressFn)user)(total ? (int)(done * 100 / total) : 0);
}

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

// The first line of /llama/model.txt, as far as it is a folder's name.
static void read_folder(void) {
    char path[64], line[64] = "";
    int n = 0;
    snprintf(path, sizeof(path), "%s/llama/model.txt", root);
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (!fgets(line, sizeof(line), f)) line[0] = '\0';
    fclose(f);
    for (const char *c = line; n < 24 && (isalnum((unsigned char)*c) || *c == '-' || *c == '_'); c++) folder[n++] = *c;
    if (n) folder[n++] = '/';
    folder[n] = '\0';
}

int engine_find(void) {
    static const char *const ROOTS[] = {"sd:", "usb:"};
    char path[64];
    for (unsigned i = 0; i < sizeof(ROOTS) / sizeof(ROOTS[0]); i++) {
        snprintf(path, sizeof(path), "%s/llama/model.bin", ROOTS[i]);
        if (!file_exists(path)) continue;
        root = ROOTS[i];
        read_folder();
        return 0;
    }
    return llm_set_error("No model found. Put model.bin and tokenizer.bin in /llama/ on the SD card.");
}

int engine_load(EngineProgressFn progress) {
    char path[64];
    gxm_reserve(); // before the model, so that the buffer for the GPU's framebuffer copies lands in MEM1
    snprintf(path, sizeof(path), "%s/llama/%smodel.bin", root, folder);
    if (llm_load_model(&model, path, on_progress, progress)) return -1;
    snprintf(path, sizeof(path), "%s/llama/%stokenizer.bin", root, folder);
    if (llm_load_tokenizer(&tokenizer, path, model.c.vocab_size)) return -1;

    const LlmConfig *c = &model.c;
    long params = (long)c->vocab_size * c->dim +
                  (long)c->n_layers * (2L * c->dim * c->dim + 2L * c->dim * (c->dim * c->n_kv_heads / c->n_heads) +
                                       3L * c->dim * c->hidden_dim);
    snprintf(model_note, sizeof(model_note), "%.1fM params, %s, %d layers, %d tokens of context", params / 1e6,
             model.dtype == LLM_DTYPE_Q8 ? "int8" : "fp32", c->n_layers, c->seq_len);
    return 0;
}

// The classifier first (enough for split), then the layers (for GPU).
void engine_start_gpu(void) {
    size_t bytes = 0;
    gxm_share_gx(); // SDL called GX_Init when raylib opened its window
    if (gxm_init()) {
        snprintf(gpu_note, sizeof(gpu_note), "GPU off: %s", llm_error());
        return;
    }
    if (gxm_upload_model(&model, 0, &bytes) == 0) gpu_classifier = 1;
    if (gpu_classifier && gxm_upload_model(&model, 1, &bytes) == 0) gpu_layers = 1;
    if (gpu_layers) snprintf(gpu_note, sizeof(gpu_note), "GPU textures: %lu KB", (unsigned long)(bytes / 1024));
    else snprintf(gpu_note, sizeof(gpu_note), "GPU %s: %s", gpu_classifier ? "classifier only" : "off", llm_error());
}

void engine_unload(void) {
    gxm_unload_model(&model);
    gxm_shutdown();
    llm_free_tokenizer(&tokenizer);
    llm_free_model(&model);
    gpu_classifier = gpu_layers = 0;
    folder[0] = '\0';
    model_note[0] = gpu_stats[0] = '\0';
    snprintf(gpu_note, sizeof(gpu_note), "GPU off");
}

// The sums the console app's bench prints as its selftest (run_bench in source/main.c), in its words.
const char *engine_selftest(void) {
    static char line[128];
    if (!gpu_classifier || !gpu_layers) return "selftest: no GPU engine";
    // the same input as there, which tools/tev_sim checks against
    int n = model.c.dim > model.c.hidden_dim ? model.c.dim : model.c.hidden_dim;
    float *x = (float *)malloc(n * sizeof(float));
    if (!x) return "selftest: out of memory";
    for (int j = 0; j < n; j++) x[j] = (float)(((j * 37) % 101) - 50) / 16.0f;
    LlmLayer *layer = &model.layers[0];
    void *w1 = layer->gpu_w13 ? layer->gpu_w13 : layer->w1.gpu;
    unsigned long cls = gxm_partials_hash(model.cls.gpu, x, model.c.vocab_size);
    gxm_set_mode(GXM_CLAMP8, 0.5f);
    unsigned long sum1 = gxm_partials_hash(w1, x, model.c.hidden_dim), sum2 = gxm_partials_hash(layer->w2.gpu, x, model.c.dim);
    free(x);
    snprintf(line, sizeof(line), "selftest blend: cls %08lx | clamp8 headroom 0.50: w1 %08lx w2 %08lx%s", cls, sum1, sum2,
             gxm_tokens_failed() ? " | GPU draw-sync tokens timed out" : "");
    return line;
}


static unsigned long clock_ms(void) { return (unsigned long)ticks_to_millisecs(gettime()); }

void engine_tell(int engine, const char *prompt, float temperature, int steps, EnginePieceFn on_piece, void *user,
                 EngineRun *run) {
    memset(run, 0, sizeof(*run));
    run->tokens = -1;
    gpu_stats[0] = '\0';
    model.mode = ENGINES[engine].mode;
    model.rescore_k = ENGINES[engine].rescore_k;
    gxm_set_mode(ENGINES[engine].out_mode, ENGINES[engine].headroom);
    gxm_reset_stats();

    LlmSampler sampler;
    if (llm_init_sampler(&sampler, model.c.vocab_size, temperature, 0.9f, (unsigned long long)gettime())) return;
    // llm_generate takes 0 steps as the whole context
    run->tokens = llm_generate(&model, &tokenizer, &sampler, prompt, steps, on_piece, user, clock_ms, &run->gen_ms);
    llm_free_sampler(&sampler);
    if (run->tokens > 1 && run->gen_ms > 0) run->tok_s = (run->tokens - 1) * 1000.0 / run->gen_ms;

    GxmStats stats;
    gxm_get_stats(&stats);
    if (stats.matmuls)
        snprintf(gpu_stats, sizeof(gpu_stats), "GPU: %lu matmuls, %lu draws | issuing %lu ms, waiting %lu ms, reading back %lu ms",
                 (unsigned long)stats.matmuls, (unsigned long)stats.draws, (unsigned long)ticks_to_millisecs(stats.draw_ticks),
                 (unsigned long)ticks_to_millisecs(stats.wait_ticks), (unsigned long)ticks_to_millisecs(stats.reduce_ticks));
}
