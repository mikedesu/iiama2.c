// gx_matmul.h: weight matmuls on the Wii's GPU (Hollywood's TEV).
#ifndef GX_MATMUL_H
#define GX_MATMUL_H

#include <stdint.h>

#include "llm.h"

// How each pass's 11-bit sum gets out through 8-bit pixels (tools/tev_sim/gxmatmul.py has the details).
#define GXM_CLAMP8 0  // 16 columns per draw; sums outside [-128, 127] saturate. Fast, ~4% error per matmul.
#define GXM_EXACT11 1 // 8 columns, 2 draws; exact 11-bit sums. ~2.4x the GPU work, ~1% error.
#define GXM_SUM 2     // clamp8's draws, added up in the framebuffer as the output layer's are: the CPU reads
                      // a few bytes per row, not one per pass. A try: coarse (see gxm_set_sum).

typedef struct {
    uint64_t draw_ticks;   // CPU time issuing GX commands
    uint64_t wait_ticks;   // CPU blocked in GX_DrawDone (GPU still busy)
    uint64_t reduce_ticks; // CPU reading the framebuffer copy back and summing passes
    uint32_t matmuls, draws;
} GxmStats;

int gxm_reserve(void); // before loading the model: a small framebuffer-copy buffer in MEM1 (optional)
int gxm_init(void);
void gxm_set_mode(int out_mode, float headroom);
// GXM_SUM: how many sums a row gets, each over a run of the matrix's passes with its own activation scale
// (1: every pass into one byte). More sums are finer and cost a byte per row each to read back.
void gxm_set_sum(int groups);

// For an app that draws with GX itself, a UI through SDL and OpenGX say. gxm_share_gx, before gxm_init:
// the app has called GX_Init, so gxm_init leaves that alone and the matmuls go through the app's FIFO.
// gxm_forget_state, whenever the app is about to draw: the next matmul sets all its GPU state again. It
// returns nonzero if gxm_init or a matmul has set the GPU up since the last call. The app then has to put
// back what it needs: its own draw state, and clip mode, alpha update, dither, the copy filter and the
// copy clear color, which nothing here restores. The matmuls draw over the framebuffer, so the app
// redraws the whole screen. ui/handover.c does all of this for raylib.
void gxm_share_gx(void);
int gxm_forget_state(void);

// Uploads one layer matrix on its own (must be int8 with a group size that's a multiple of 16). Returns a
// handle for LlmMatrix.gpu, or NULL if it's unsupported or memory ran out (llm_error() says which).
// gxm_free frees one.
void *gxm_upload(const LlmModel *m, const LlmMatrix *w, int rows, int cols);
void gxm_free(void *gpu);
// Uploads the classifier, then (if `layers`) every layer matrix. Sets m->gpu_matmul.
// Returns 0 if everything asked for was uploaded. The classifier is uploaded blended: one weight scale
// per row and every pass summed in the framebuffer, so its logits are coarse (8 bits per row) and
// meant for LlmModel.rescore_k. gxm_set_mode doesn't apply to it. wq, wk, wv go up stacked into one
// matrix (LlmLayer.gpu_qkv), and so do w1, w3 (gpu_w13), or one by one if a stack doesn't fit.
int gxm_upload_model(LlmModel *m, int layers, size_t *bytes);

// The way back, for an app that does other things too and wants the memory for them. gxm_unload_model frees
// every GPU copy that gxm_upload_model made for the model, whose own weights stay. gxm_shutdown, after it,
// gives back what gxm_reserve and gxm_init took. Both can then be called again, for this model or another.
// An app that does not share GX keeps the FIFO it gave to GX_Init: GX has no call that hands one back.
void gxm_unload_model(LlmModel *m);
void gxm_shutdown(void);

void gxm_matmul(void *gpu, float *xout, const float *x); // an LlmGpuMatmulFn
// An LlmGpuMatmulGroupFn: matrices with the same columns times the same x. In GPU fast their passes go to the
// GPU as one run, so it draws the next matrix while the CPU still adds the last passes of the one before up.
// Every matrix gets the sums it gets alone.
void gxm_matmul_group(int n, void *const *gpu, float *const *xout, const float *x);

// Bit-exactness check against tools/tev_sim: FNV-1a over every pass's integer sum
// (row-major, int16 little-endian) for input x, for the first `rows` rows: all of them, or a stack's
// first matrix. For the blended classifier, each row's whole sum.
uint32_t gxm_partials_hash(void *gpu, const float *x, int rows);

// For gx_probe.c: the latest framebuffer copy (RGBA8 tiles, w x h pixels), a way to say the TEV
// setup was changed behind gx_matmul.c's back, and a switch between writing the per-pass GPU
// registers directly (the default) and going through libogc's setters.
const uint8_t *gxm_last_copy(int *w, int *h);
void gxm_forget_layout(void);
void gxm_set_raw_issue(int on);
int gxm_tokens_failed(void); // draw-sync tokens timed out, so matmuls fell back to GX_DrawDone

// Also for gx_probe.c: a matrix's texture memory, and how long (ms) the GPU takes to draw a blended
// matrix's passes with `stages` TEV stages, sampling its textures (fmt = their own format, or the same
// memory read as another format no bigger), one small texture over and over (tiny), or none (fmt < 0).
const void *gxm_texture_memory(void *gpu, size_t *bytes);
float gxm_time_draws(void *gpu, int stages, int fmt, int tiny);

// For the bench's "gputime": what the GPU's time for a layer matrix's passes is made of. Draws GPU fast's
// passes for the matrix `reps` times over, as GxmTiming says, and returns the microseconds per pass until
// the GPU is done with all of them. *issue_us is the CPU's part of that, writing the commands. Nothing is
// read back, and what lands in the framebuffer means nothing.
typedef struct {
    int blend;     // 0: no blending. 1: every pass added. 2: add and subtract in turn, as GXM_SUM. 3: every pass subtracted
    int tex;       // 0: the matrix's textures. 1: one small texture over and over. 2: none
    int stages;    // TEV stages, 16 for the real thing
    int per_pass;  // what is sent again for every pass: 1 the konst colors and the stages' ops, 2 the texture
                   // addresses, 3 both (the real thing), 0 neither
    int spread;    // 0: every pass over the same pixels. 1: every pass next to the one before
    int copy;      // a framebuffer copy after every `copy` passes (0: none)
    int matmul;    // what a real matmul does around its passes, for every one of the `reps`: 1 its first pass
                   // loads the textures whole (GX_LoadTexObj), 2 a copy of its pixels at the end, 4 a draw-sync
                   // token at the end that the CPU waits for, 8 the activations quantized before the first pass
} GxmTiming;
float gxm_time_passes(void *gpu, int reps, const GxmTiming *t, float *issue_us);
// Probe: one matrix (or n stacked, like the engines' wq|wk|wv) uploaded with pass regions pw pixels wide
// (blend: as the output layer, else as GPU fast's per-row textures), timed drawing every pass alone and as a
// whole matmul in the current mode, with the GPU's clock count for the draws. Freed afterwards.
typedef struct {
    int pw, ph;
    float draw_ms, matmul_ms;
    uint32_t hash, clocks;
} GxmShape;
int gxm_probe_shape(const LlmModel *m, const LlmMatrix *const *w, const int *rows, int n, int cols, int pw, int blend,
                    const float *x, GxmShape *out);

// The activations' quantization in paired singles against the plain C it replaces, on made-up vectors:
// how many of *total came out different in any bit (0 is right).
int gxm_check_quantize(int *total);

void gxm_get_stats(GxmStats *out);
void gxm_reset_stats(void);

#endif
