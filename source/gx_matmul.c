// gx_matmul.c: weight matmuls on the Wii's GPU, for LLM_MODE_SPLIT and LLM_MODE_GPU.
//
// This is tools/tev_sim/gxmatmul.py written in GX calls. The simulator
// explains the math and measures what each output mode costs in accuracy.
// In short:
//   * one draw = one pass over 16 input columns (8 in exact11 mode)
//   * each framebuffer pixel holds 3 output rows, one per RGB channel
//   * weights: RGBA8 textures of q + 128, the same int8 values the CPU uses
//   * activations: the 4 konst colors, one byte per TEV stage
//   * stage k: PREV += +/- round(q * x_k / 256), computed as
//     lerp(HALF, TEXC, KONST) with the stage bias cancelling the HALF
//   * the CPU copies the framebuffer back and sums the passes in float
// clamp8 runs on a twin of each layer matrix with one weight scale per row, which
// saturates less and lets the readback skip the scales (run_rows, sum_pixel).
// GXM_SUM draws that twin the classifier's way: a run of passes into the same pixels (run_sum).
// The classifier is different: its passes all blend into the same pixels, so the
// framebuffer does the summing and the CPU reads one byte per row (run_blend).
// Layer matrices that multiply the same x (wq, wk, wv and w1, w3) go up stacked, as
// one matrix, so each group is one draw per pass instead of two or three (Stack).

#include "gx_matmul.h"

#include <malloc.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gccore.h>
#include <ogc/cast.h>
#include <ogc/lwp_watchdog.h>

#define FIFO_SIZE (256 * 1024)
#define EFB_W 640
#define EFB_H 480
#define PLANES 8        // input columns per texture, side by side
#define PLANE_W_MAX 128 // so a texture is at most 8 * 128 = 1024 texels wide
#define MAX_PASSES 128  // up to 1024 input columns
#define LAYOUT_BLEND 3  // load_layout()'s third setup, next to GXM_CLAMP8 and GXM_EXACT11

// The blended classifier: x's headroom, the framebuffer's starting value, and the TEV's offset per pass.
// Must match BLEND in tools/tev_sim/gxmatmul.py.
#define BLEND_HEADROOM 0.25f
#define BLEND_A0 32
#define BLEND_C0 32

// How a matrix's texture bytes are scaled
enum {
    SCALES_GROUP, // the CPU's int8 as is, one scale per row and group of gs columns (st)
    SCALES_ROW,   // requantized with one scale per row (srow)
    SCALES_BLEND, // SCALES_ROW, with all passes summed in the framebuffer
};

typedef struct GxMat {
    int rows, cols, gs;
    int npx;            // output pixels per pass: ceil(rows / 3)
    int pw, ph;         // one pass's framebuffer region, both multiples of 4
    int ntex;           // one texture per 8 input columns
    uint32_t tex_bytes; // per texture
    uint8_t *tex;
    GXTexObj *obj;
    float *st;          // SCALES_GROUP: weight scales transposed to (cols / gs, 3 * npx) so the readback streams them
    int kind;           // SCALES_*
    int fmt;            // texel format: GX_TF_RGBA8, or GX_TF_RGB565 for the blended output layer
    float *srow;        // SCALES_ROW and SCALES_BLEND: per-row scales (3 * npx, zero past the last row)
    struct GxMat *per_row; // a layer matrix's SCALES_ROW twin, which clamp8 runs on
    size_t bytes;       // textures and scales, as counted in g_bytes
} GxMat;

// The model's matrices that make up one GPU matrix: one, or several with the same columns whose rows are
// stacked in order. Every output row depends only on its own weights and x (each pass quantizes x the same
// way for all of them), so a stack gives each row exactly the result it gets on its own.
typedef struct {
    int n, rows[3];
    const LlmMatrix *w[3];
} Stack;

// Row `row` of a stack: its int8 weights, and its group scales in *s.
static const int8_t *stack_row(const Stack *w, int row, int cols, int gs, const float **s) {
    int i = 0;
    while (row >= w->rows[i]) row -= w->rows[i++];
    *s = w->w[i]->s + (size_t)row * (cols / gs);
    return w->w[i]->q + (size_t)row * cols;
}

static int g_ready;
static int g_shared;           // the app called GX_Init and draws with GX too (gxm_share_gx)
static int g_state_set;        // set_state()'s GPU state is still loaded (gxm_forget_state)
static int g_mode = GXM_CLAMP8;
static float g_headroom = 0.5f;
static int g_sum_groups = 1;   // GXM_SUM: sums per row (gxm_set_sum)
// Framebuffer copies land in g_hot when they fit. It's allocated before the model (gxm_reserve), so it's
// in MEM1, which the CPU streams ~2.8x faster than MEM2 (408 vs 147 MB/s on a Wii); g_readbuf is MEM2.
#define HOT_BYTES (128 * 1024)
static uint8_t *g_hot, *g_readbuf;
static uint8_t *g_copy;        // the buffer the latest copy went to
static float g_xscale[MAX_PASSES]; // per-pass activation scale
static float *g_acc;           // run_rows' per-row sums
static int g_acc_n;
static int16_t *g_partials;    // only while hashing
static const uint8_t *g_last_copy; // the latest framebuffer copy (gx_probe.c reads it)
static int g_last_cw, g_last_ch;
static size_t g_bytes;
// framebuffer byte -> pass sum, without PowerPC's slow int-to-float conversion
static float g_lut_c8[256], g_lut_hi[256], g_lut_lo[256], g_lut_bl[2][256];
static GxmStats g_stats;

int gxm_reserve(void) {
    if (!g_hot) g_hot = (uint8_t *)memalign(32, HOT_BYTES);
    return g_hot ? 0 : -1;
}

static uint8_t *copy_buf(size_t bytes) { return g_hot && bytes <= HOT_BYTES ? g_hot : g_readbuf; }

static uint16_t g_token;       // the latest draw-sync token (put_token)
static int g_layout = -1;      // which static TEV setup is loaded

// All the GPU state the matmuls draw with, apart from what load_layout() and each pass set. Once is enough
// while nothing else draws. An app that draws too says so with gxm_forget_state(), and the next matmul
// comes back here.
static void set_state(void) {
    // Whatever was drawn before has to be through the GPU first. wait_token() compares against the token
    // register, and a token of somebody else's that only arrives there later would look like one of ours.
    GX_DrawDone();
    g_token = GX_GetDrawSync();

    GXColor black = {0, 0, 0, 0};
    GX_SetCopyClear(black, GX_MAX_Z24);
    GX_SetPixelFmt(GX_PF_RGB8_Z24, GX_ZC_LINEAR);
    GX_SetViewport(0, 0, EFB_W, EFB_H, 0, 1);
    GX_SetScissor(0, 0, EFB_W, EFB_H);
    Mtx44 proj;
    guOrtho(proj, 0, EFB_H, 0, EFB_W, 0, 1); // 1 unit = 1 pixel, y down
    GX_LoadProjectionMtx(proj, GX_ORTHOGRAPHIC);
    Mtx id;
    guMtxIdentity(id);
    GX_LoadPosMtxImm(id, GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);

    // plain integer pixels out: no culling, depth, blending, dither, fog, or copy filtering
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetClipMode(GX_CLIP_DISABLE);
    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_FALSE);
    GX_SetDither(GX_FALSE);
    GX_SetFog(GX_FOG_NONE, 0, 1, 0, 1, black);
    GX_SetCopyFilter(GX_FALSE, NULL, GX_FALSE, NULL);
    GX_SetNumChans(1);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_REG, GX_SRC_REG, 0, GX_DF_NONE, GX_AF_NONE);
    GX_SetNumIndStages(0);
    for (int k = 0; k < 16; k++) GX_SetTevDirect(GX_TEVSTAGE0 + k);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_TEX0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XY, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_TEX0, GX_TEX_ST, GX_F32, 0);

    // texcoord j samples plane j: the quad's s runs over [0, 1/8], shifted by j/8
    GX_SetNumTexGens(PLANES);
    for (int j = 0; j < PLANES; j++) {
        Mtx t;
        guMtxTrans(t, j / (float)PLANES, 0, 0);
        GX_LoadTexMtxImm(t, GX_TEXMTX0 + 3 * j, GX_MTX2x4);
        GX_SetTexCoordGen(GX_TEXCOORD0 + j, GX_TG_MTX2x4, GX_TG_TEX0, GX_TEXMTX0 + 3 * j);
    }
    g_layout = -1;
    g_state_set = 1;
}

void gxm_share_gx(void) { g_shared = 1; }

int gxm_forget_state(void) {
    int was_set = g_state_set;
    g_state_set = 0;
    return was_set;
}

int gxm_init(void) {
    if (g_ready) return 0;
    void *fifo = g_shared ? NULL : memalign(32, FIFO_SIZE);
    g_readbuf = (uint8_t *)memalign(32, EFB_W * EFB_H * 4);
    if ((!g_shared && !fifo) || !g_readbuf) return llm_set_error("out of memory setting up the GPU");
    if (!g_shared) {
        memset(fifo, 0, FIFO_SIZE);
        GX_Init(fifo, FIFO_SIZE);
    }
    for (int b = 0; b < 256; b++) {
        g_lut_c8[b] = (float)(b - 128);
        g_lut_hi[b] = (float)(8 * (b - 128));
        g_lut_lo[b] = (float)(b & 7);
        g_lut_bl[0][b] = (float)(b - BLEND_A0); // even pass count
        g_lut_bl[1][b] = (float)(b - BLEND_A0 - BLEND_C0);
    }
    set_state();
    g_ready = 1;
    return 0;
}

void gxm_set_mode(int out_mode, float headroom) {
    g_mode = out_mode;
    g_headroom = headroom;
}

void gxm_set_sum(int groups) { g_sum_groups = groups < 1 ? 1 : groups; }

// The parts of the TEV setup that don't change from pass to pass.
static void load_layout(int mode) {
    if (g_layout == mode) return;
    int product = mode == GXM_EXACT11 ? 8 : 16;
    for (int k = 0; k < product; k++) {
        u8 st = GX_TEVSTAGE0 + k;
        GX_SetTevOrder(st, GX_TEXCOORD0 + (k & 7), GX_TEXMAP0 + (k >> 3), GX_COLORNULL);
        // Stage 0 starts the sum from a constant: real hardware doesn't reset PREV for each pixel
        // (it holds whatever an earlier pixel left there), so no stage may read PREV before writing it.
        // The blended classifier's start changes between passes, so it comes from C0.
        u8 d = k > 0 ? GX_CC_CPREV : mode == GXM_CLAMP8 ? GX_CC_HALF : mode == LAYOUT_BLEND ? GX_CC_C0 : GX_CC_ZERO;
        GX_SetTevColorIn(st, GX_CC_HALF, GX_CC_TEXC, GX_CC_KONST, d);
        GX_SetTevKColorSel(st, GX_TEV_KCSEL_K0_R + 4 * (k & 3) + (k >> 2)); // x_k = kcolor[k/4].rgba[k%4]
        GX_SetTevAlphaIn(st, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO);
        GX_SetTevAlphaOp(st, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
        GX_SetTevSwapMode(st, GX_TEV_SWAP0, GX_TEV_SWAP0);
    }
    if (mode == GXM_EXACT11) {
        // draw 2's extra stages: PREV -> floor(PREV / 8) + 128, via three halvings
        // (+128, +128, then +128 + 32 from the 1/8 konst)
        for (int k = 8; k < 11; k++) {
            u8 st = GX_TEVSTAGE0 + k;
            GX_SetTevOrder(st, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLORNULL);
            GX_SetTevColorIn(st, k == 10 ? GX_CC_KONST : GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_CPREV);
            GX_SetTevKColorSel(st, GX_TEV_KCSEL_1_8);
            GX_SetTevColorOp(st, GX_TEV_ADD, GX_TB_ADDHALF, GX_CS_DIVIDE_2, k == 10, GX_TEVPREV);
            GX_SetTevAlphaIn(st, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO);
            GX_SetTevAlphaOp(st, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
            GX_SetTevSwapMode(st, GX_TEV_SWAP0, GX_TEV_SWAP0);
        }
    }
    g_layout = mode;
}

// RGB565 for the blended output layer: half the bytes of RGBA8, and fetching textures is what limits the
// GPU there. A texture byte b becomes the 5- or 6-bit code whose expansion ((c << 3) | (c >> 2), or
// (c << 2) | (c >> 4)) is nearest, the lower one on a tie. Must match snap() in gxmatmul.py.
static uint8_t rgb565_code(int b, int bits) {
    int best = 0, best_d = 256;
    for (int c = 0; c < 1 << bits; c++) {
        int e = bits == 5 ? (c << 3) | (c >> 2) : (c << 2) | (c >> 4);
        int d = e > b ? e - b : b - e;
        if (d < best_d) best = c, best_d = d;
    }
    return (uint8_t)best;
}

// Texture byte for (row, col): the CPU's int8 weight + 128, or the weight requantized with one scale
// per row. Must match requantize_rows in tools/tev_sim/gxmatmul.py exactly.
static uint8_t wu(const GxMat *g, const Stack *w, int row, int col) {
    if (row >= g->rows) return 128;
    const float *ws;
    const int8_t *wq = stack_row(w, row, g->cols, g->gs, &ws);
    if (g->kind == SCALES_GROUP) return (uint8_t)(wq[col] + 128);
    float v = (float)wq[col] * ws[col / g->gs];
    float s = g->srow[row] == 0.0f ? 1.0f : g->srow[row];
    int q = (int)rintf(v / s);
    q = q > 127 ? 127 : q < -127 ? -127 : q;
    return (uint8_t)(q + 128);
}

static int g_force_pw; // probe only (gxm_probe_shape): pass regions this wide, a multiple of 4 up to PLANE_W_MAX

static GxMat *upload(const LlmModel *m, const Stack *w, int cols, int kind) {
    int rows = 0;
    for (int i = 0; i < w->n; i++) rows += w->rows[i];
    if (m->dtype != LLM_DTYPE_Q8 || m->gs % 16 || cols % 16 || cols / 8 > MAX_PASSES) {
        llm_set_error("the GPU path needs int8 weights with a group size that's a multiple of 16");
        return NULL;
    }
    GxMat *g = (GxMat *)calloc(1, sizeof(GxMat));
    if (!g) { llm_set_error("out of memory for GPU matrix"); return NULL; }
    g->rows = rows;
    g->cols = cols;
    g->gs = m->gs;
    g->kind = kind;
    g->npx = (rows + 2) / 3;
    // smallest region (both sides multiples of 4, the RGBA8 tile size) that holds npx pixels
    g->pw = g->ph = 0;
    for (int ph = 4; ph <= EFB_H; ph += 4) {
        int pw = ((g->npx + ph - 1) / ph + 3) & ~3;
        if (pw <= PLANE_W_MAX && (g->pw == 0 || pw * ph < g->pw * g->ph)) { g->pw = pw; g->ph = ph; }
    }
    // GPU fast's per-row textures get 4-pixel-wide regions instead: each texture is then 32 texels wide, so
    // a block of pixels finds its 8 input columns in neighbouring tiles. On a Wii, w1 drew 37% faster at 4x64
    // than at 64x4, and w2 23% faster at 4x24 than at 24x4 (gx_probe.c's region shapes). The output layer is
    // different: its 116x92 beat every other width tried.
    if (kind == SCALES_ROW && (((g->npx + 3) / 4 + 3) & ~3) <= EFB_H) {
        g->pw = 4;
        g->ph = ((g->npx + 3) / 4 + 3) & ~3;
    }
    if (g_force_pw) { // probe: a given width instead
        g->pw = g_force_pw;
        g->ph = ((g->npx + g->pw - 1) / g->pw + 3) & ~3;
        if (g->ph > EFB_H) g->pw = 0;
    }
    g->ntex = cols / PLANES;
    int tw = PLANES * g->pw;
    g->fmt = kind == SCALES_BLEND ? GX_TF_RGB565 : GX_TF_RGBA8;
    g->tex_bytes = (uint32_t)tw * g->ph * (g->fmt == GX_TF_RGB565 ? 2 : 4);
    if (g->pw == 0) {
        free(g);
        llm_set_error("matrix too tall for the framebuffer (%d rows)", rows);
        return NULL;
    }
    int groups = cols / g->gs, padded_rows = 3 * g->npx, per_row = kind != SCALES_GROUP;
    if (kind == SCALES_ROW && padded_rows > g_acc_n) {
        free(g_acc);
        g_acc = (float *)memalign(32, padded_rows * sizeof(float));
        g_acc_n = g_acc ? padded_rows : 0;
    }
    g->tex = (uint8_t *)memalign(32, (size_t)g->tex_bytes * g->ntex);
    g->obj = (GXTexObj *)malloc(sizeof(GXTexObj) * g->ntex);
    size_t nscales = per_row ? (size_t)padded_rows : (size_t)groups * padded_rows;
    float *scales = (float *)calloc(nscales, sizeof(float));
    if (per_row) g->srow = scales;
    else g->st = scales;
    if (!g->tex || !g->obj || !scales || (kind == SCALES_ROW && !g_acc)) {
        llm_set_error("out of memory for GPU textures (%lu KB, %lu KB already uploaded)",
                      (unsigned long)((size_t)g->tex_bytes * g->ntex / 1024), (unsigned long)(g_bytes / 1024));
        free(g->tex);
        free(g->obj);
        free(scales);
        free(g);
        return NULL;
    }
    for (int r = 0; r < rows; r++) {
        const float *ws;
        const int8_t *wq = stack_row(w, r, cols, g->gs, &ws);
        if (!per_row) {
            for (int k = 0; k < groups; k++) g->st[(size_t)k * padded_rows + r] = ws[k];
            continue;
        }
        float amax = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = fabsf((float)wq[c] * ws[c / g->gs]);
            if (v > amax) amax = v;
        }
        g->srow[r] = amax / 127.0f;
    }

    uint8_t c5[256], c6[256];
    for (int b = 0; b < 256; b++) {
        c5[b] = rgb565_code(b, 5);
        c6[b] = rgb565_code(b, 6);
    }
    // RGBA8 textures are 4x4 tiles of 64 bytes: 16 AR pairs, then 16 GB pairs.
    // RGB565 textures are 4x4 tiles of 32 bytes: 16 big-endian RRRRRGGG GGGBBBBB texels.
    for (int t = 0; t < g->ntex; t++) {
        uint8_t *base = g->tex + (size_t)t * g->tex_bytes;
        for (int j = 0; j < PLANES; j++) {
            int col = t * PLANES + j;
            for (int py = 0; py < g->ph; py++) {
                for (int px = 0; px < g->pw; px++) {
                    int tx = j * g->pw + px, row = 3 * (py * g->pw + px);
                    int i = ((py & 3) << 2) | (tx & 3), tile_n = ((py >> 2) * (tw >> 2)) + (tx >> 2);
                    uint8_t r = wu(g, w, row, col), gg = wu(g, w, row + 1, col), b = wu(g, w, row + 2, col);
                    if (g->fmt == GX_TF_RGB565) {
                        uint16_t *tile = (uint16_t *)(base + (tile_n << 5));
                        tile[i] = (uint16_t)(c5[r] << 11 | c6[gg] << 5 | c5[b]);
                        continue;
                    }
                    uint8_t *tile = base + (tile_n << 6);
                    tile[2 * i] = 0;
                    tile[2 * i + 1] = r;
                    tile[32 + 2 * i] = gg;
                    tile[32 + 2 * i + 1] = b;
                }
            }
        }
        DCFlushRange(base, g->tex_bytes);
        GX_InitTexObj(&g->obj[t], base, tw, g->ph, g->fmt, GX_CLAMP, GX_CLAMP, GX_FALSE);
        GX_InitTexObjFilterMode(&g->obj[t], GX_NEAR, GX_NEAR);
    }
    GX_InvalidateTexAll();
    g->bytes = (size_t)g->tex_bytes * g->ntex + nscales * sizeof(float);
    g_bytes += g->bytes;
    return g;
}

// A layer matrix: per-group textures for exact11, and a per-row twin for clamp8. Without memory for
// the twin, clamp8 runs on the per-group textures instead.
static GxMat *upload_layer(const LlmModel *m, const Stack *w, int cols) {
    GxMat *g = upload(m, w, cols, SCALES_GROUP);
    if (g) g->per_row = upload(m, w, cols, SCALES_ROW);
    return g;
}

void *gxm_upload(const LlmModel *m, const LlmMatrix *w, int rows, int cols) {
    Stack one = {1, {rows}, {w}};
    return upload_layer(m, &one, cols);
}

void gxm_free(void *gpu) {
    GxMat *g = (GxMat *)gpu;
    if (!g) return;
    gxm_free(g->per_row);
    g_bytes -= g->bytes;
    free(g->tex);
    free(g->obj);
    free(g->st);
    free(g->srow);
    free(g);
}

static int g_stack = 0; // stack wq|wk|wv and w1|w3 (see below)

int gxm_upload_model(LlmModel *m, int layers, size_t *bytes) {
    LlmConfig *c = &m->c;
    int dim = c->dim, hid = c->hidden_dim, kv = c->dim * c->n_kv_heads / c->n_heads;
    m->gpu_matmul = gxm_matmul;
    m->gpu_matmul_group = gxm_matmul_group;
    int rc = 0;
    Stack cls = {1, {c->vocab_size}, {&m->cls}};
    if (!m->cls.gpu && !(m->cls.gpu = upload(m, &cls, dim, SCALES_BLEND))) rc = -1;
    for (int l = 0; rc == 0 && layers && l < c->n_layers; l++) {
        LlmLayer *L = &m->layers[l];
        // wq, wk, wv multiply the same x, and so do w1, w3: each group can go up stacked, or if that doesn't
        // fit, one matrix at a time. Off for now: on a Wii, stacked w1|w3 (128x4-pixel regions) drew 3-4x
        // slower per pixel than w2 (24x4), which cost more than the draws it saved (gxm_probe_shape measures).
        Stack qkv = {3, {dim, kv, kv}, {&L->wq, &L->wk, &L->wv}}, w13 = {2, {hid, hid}, {&L->w1, &L->w3}};
        if (g_stack && !L->gpu_qkv && !L->wq.gpu) L->gpu_qkv = upload_layer(m, &qkv, dim);
        if (g_stack && !L->gpu_w13 && !L->w1.gpu) L->gpu_w13 = upload_layer(m, &w13, dim);
        struct { LlmMatrix *w; int rows, cols; void *stack; } mats[7] = {
            {&L->wq, dim, dim, L->gpu_qkv}, {&L->wk, kv, dim, L->gpu_qkv}, {&L->wv, kv, dim, L->gpu_qkv},
            {&L->wo, dim, dim, NULL},       {&L->w1, hid, dim, L->gpu_w13}, {&L->w2, dim, hid, NULL},
            {&L->w3, hid, dim, L->gpu_w13}};
        for (int i = 0; i < 7 && rc == 0; i++) {
            Stack one = {1, {mats[i].rows}, {mats[i].w}};
            if (!mats[i].stack && !mats[i].w->gpu && !(mats[i].w->gpu = upload_layer(m, &one, mats[i].cols))) rc = -1;
        }
    }
    if (bytes) *bytes = g_bytes;
    return rc;
}

void gxm_unload_model(LlmModel *m) {
    gxm_free(m->cls.gpu);
    m->cls.gpu = NULL;
    for (int l = 0; m->layers && l < m->c.n_layers; l++) {
        LlmLayer *L = &m->layers[l];
        LlmMatrix *w[7] = {&L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w2, &L->w3};
        for (int i = 0; i < 7; i++) {
            gxm_free(w[i]->gpu);
            w[i]->gpu = NULL;
        }
        gxm_free(L->gpu_qkv);
        gxm_free(L->gpu_w13);
        L->gpu_qkv = L->gpu_w13 = NULL;
    }
    m->gpu_matmul = NULL;
    m->gpu_matmul_group = NULL;
}

void gxm_shutdown(void) {
    // Whatever was drawn with the textures has to be through the GPU before their memory is anybody else's.
    if (g_ready) GX_DrawDone();
    free(g_hot);
    free(g_readbuf);
    free(g_acc);
    free(g_partials);
    g_hot = g_readbuf = g_copy = NULL;
    g_acc = NULL;
    g_acc_n = 0;
    g_partials = NULL;
    g_last_copy = NULL;
    g_layout = -1;
    g_ready = 0; // gxm_init sets everything up again. g_state_set stays: gxm_forget_state still has to tell
                 // an app that shares GX whether the GPU's state is the matmuls'
}

// Activation quantization for n columns with one scale. Must match quantize_x in gxmatmul.py exactly:
// one division per call, and rounding to nearest-even by adding and subtracting 1.5 * 2^23 (exact for
// 0 <= t < 2^22) instead of calling rintf, all in separately rounded float operations.
// This is the plain C of it, which quantize() below has to give bit for bit (gxm_check_quantize).
__attribute__((optimize("fp-contract=off")))
static void quantize_ref(const float *x, int n, float headroom, uint8_t *kb, uint8_t *neg, float *xscale) {
    float xmax = 0.0f;
    for (int k = 0; k < n; k++)
        if (fabsf(x[k]) > xmax) xmax = fabsf(x[k]);
    if (xmax == 0.0f) xmax = 1.0f;
    float inv = 256.0f * headroom / xmax;
    for (int k = 0; k < n; k++) {
        float v = x[k];
        float t = fabsf(v) * inv;
        int cp = (int)((t + 12582912.0f) - 12582912.0f);
        if (cp > 256) cp = 256;
        if (cp == 128) cp = t >= 128.0f ? 129 : 127; // c' = c + (c >> 7) never equals 128
        kb[k] = (uint8_t)(cp - (cp >= 129));
        neg[k] = v < 0.0f;
    }
    *xscale = xmax / headroom;
}

// The largest |x| of 2 * pairs floats, two at a time. max(a, m) is ps_sel on a - m. The byte offsets that
// addi counts up are "b" operands: in r0 an addi would read the number 0 instead of the register.
static inline float max_abs_pairs(const float *x, int pairs) {
    float out[2];
    double v, d, m;
    int off = 0;
    __asm__ volatile("ps_sub %[m], %[m], %[m]\n\t"
                     "mtctr %[pairs]\n"
                     "1:\n\t"
                     "psq_lx %[v], %[x], %[off], 0, 0\n\t"
                     "addi %[off], %[off], 8\n\t"
                     "ps_abs %[v], %[v]\n\t"
                     "ps_sub %[d], %[v], %[m]\n\t"
                     "ps_sel %[m], %[d], %[v], %[m]\n\t"
                     "bdnz 1b\n\t"
                     "stfs %[m], 0(%[out])\n\t"
                     "ps_merge11 %[m], %[m], %[m]\n\t"
                     "stfs %[m], 4(%[out])\n\t"
                     : [v] "=&f"(v), [d] "=&f"(d), [m] "=&f"(m), [off] "+b"(off)
                     : [x] "b"(x), [pairs] "r"(pairs), [out] "b"(out)
                     : "ctr", "memory");
    return out[0] > out[1] ? out[0] : out[1];
}

// quantize_ref's second loop for 2 * pairs floats, two at a time, with every float operation the same one:
// t = |x| * inv and r = (t + 1.5 * 2^23) - 1.5 * 2^23, each rounded to a float. Then with r at most 256, the
// byte is min(r, 127) below t = 128 and max(r - 1, 128) from there on, which is what the C's three ifs come
// to. ps_sel(a, c, b) is a >= 0 ? c : b. psq_stx writes the two results as bytes: GQR6 says u8, and they are
// whole numbers within 0..255 by then.
static inline void quantize_pairs(const float *x, int pairs, float inv, uint8_t *kb) {
    static const float K[5] = {12582912.0f, 256.0f, 127.0f, 128.0f, 1.0f};
    double v, t, r, d, lo, hi, vinv, magic, k256, k127, k128, k1;
    int off = 0, koff = 0;
    __asm__ volatile("lfs %[magic], 0(%[K])\n\t"
                     "lfs %[k256], 4(%[K])\n\t"
                     "lfs %[k127], 8(%[K])\n\t"
                     "lfs %[k128], 12(%[K])\n\t"
                     "lfs %[k1], 16(%[K])\n\t"
                     "ps_merge00 %[magic], %[magic], %[magic]\n\t"
                     "ps_merge00 %[k256], %[k256], %[k256]\n\t"
                     "ps_merge00 %[k127], %[k127], %[k127]\n\t"
                     "ps_merge00 %[k128], %[k128], %[k128]\n\t"
                     "ps_merge00 %[k1], %[k1], %[k1]\n\t"
                     "ps_merge00 %[vinv], %[inv], %[inv]\n\t"
                     "mtctr %[pairs]\n"
                     "1:\n\t"
                     "psq_lx %[v], %[x], %[off], 0, 0\n\t"
                     "addi %[off], %[off], 8\n\t"
                     "ps_abs %[v], %[v]\n\t"
                     "ps_mul %[t], %[v], %[vinv]\n\t"
                     "ps_add %[r], %[t], %[magic]\n\t"
                     "ps_sub %[r], %[r], %[magic]\n\t"
                     "ps_sub %[d], %[r], %[k256]\n\t"
                     "ps_sel %[r], %[d], %[k256], %[r]\n\t" // r = min(r, 256)
                     "ps_sub %[d], %[r], %[k127]\n\t"
                     "ps_sel %[lo], %[d], %[k127], %[r]\n\t" // lo = min(r, 127)
                     "ps_sub %[hi], %[r], %[k1]\n\t"
                     "ps_sub %[d], %[hi], %[k128]\n\t"
                     "ps_sel %[hi], %[d], %[hi], %[k128]\n\t" // hi = max(r - 1, 128)
                     "ps_sub %[d], %[t], %[k128]\n\t"
                     "ps_sel %[r], %[d], %[hi], %[lo]\n\t" // t >= 128 ? hi : lo
                     "psq_stx %[r], %[kb], %[koff], 0, 6\n\t"
                     "addi %[koff], %[koff], 2\n\t"
                     "bdnz 1b\n\t"
                     : [v] "=&f"(v), [t] "=&f"(t), [r] "=&f"(r), [d] "=&f"(d), [lo] "=&f"(lo), [hi] "=&f"(hi),
                       [vinv] "=&f"(vinv), [magic] "=&f"(magic), [k256] "=&f"(k256), [k127] "=&f"(k127),
                       [k128] "=&f"(k128), [k1] "=&f"(k1), [off] "+b"(off), [koff] "+b"(koff)
                     : [x] "b"(x), [kb] "b"(kb), [pairs] "r"(pairs), [inv] "f"(inv), [K] "b"(K)
                     : "ctr", "memory");
}

// quantize_ref in paired singles: 0.9 ms of a GPU-fast token went into the C (45 cycles a value on a Wii).
// n is even: the passes are 16 columns. GQR6 is set here, right before the loop that needs it (see the
// README on libogc 3.2.1 and the paired-single registers).
__attribute__((optimize("fp-contract=off")))
static void quantize(const float *x, int n, float headroom, uint8_t *kb, uint8_t *neg, float *xscale) {
    float xmax = max_abs_pairs(x, n / 2);
    if (xmax == 0.0f) xmax = 1.0f;
    float inv = 256.0f * headroom / xmax;
    CAST_SetGQR6(GQR_TYPE_U8, 0);
    quantize_pairs(x, n / 2, inv, kb);
    for (int k = 0; k < n; k++) { // v < 0.0f, from the float's bits: the sign is set and it is not -0
        uint32_t bits;
        memcpy(&bits, x + k, sizeof(bits));
        neg[k] = bits > 0x80000000u;
    }
    *xscale = xmax / headroom;
}

int gxm_check_quantize(int *total) {
    static float x[64];
    static uint8_t kb[2][64], neg[2][64];
    static const float headrooms[] = {0.25f, 0.5f, 1.0f};
    uint32_t seed = 12345;
    int bad = 0;
    *total = 0;
    for (int round = 0; round < 3000; round++) {
        int n = 16 << (round % 3);
        float size = (float)(1 + round % 7) * 0.37f, scale[2];
        for (int k = 0; k < n; k++) {
            seed = seed * 1664525u + 1013904223u;
            x[k] = ((float)(int)(seed >> 8 & 0xffff) - 32768.0f) / 32768.0f * size;
            if (round % 5 == 1) x[k] = (float)((int)(seed >> 12 & 0x3ff) - 512) / 512.0f; // halves of a step, zeros
            if (seed >> 28 == 0) x[k] = 0.0f;
            if (seed >> 28 == 1) x[k] = -0.0f;
        }
        if (round % 11 == 3) memset(x, 0, sizeof(x));
        float headroom = headrooms[round % 3];
        quantize_ref(x, n, headroom, kb[0], neg[0], &scale[0]);
        quantize(x, n, headroom, kb[1], neg[1], &scale[1]);
        bad += memcmp(kb[0], kb[1], n) != 0 || memcmp(neg[0], neg[1], n) != 0 || memcmp(&scale[0], &scale[1], sizeof(float)) != 0;
        (*total)++;
    }
    return bad;
}

static void draw_quad(int x0, int y0, int w, int h) {
    GX_Begin(GX_QUADS, GX_VTXFMT0, 4);
    GX_Position2f32(x0, y0);
    GX_TexCoord2f32(0.0f, 0.0f);
    GX_Position2f32(x0 + w, y0);
    GX_TexCoord2f32(1.0f / PLANES, 0.0f);
    GX_Position2f32(x0 + w, y0 + h);
    GX_TexCoord2f32(1.0f / PLANES, 1.0f);
    GX_Position2f32(x0, y0 + h);
    GX_TexCoord2f32(0.0f, 1.0f);
    GX_End();
}

// One write to a GPU (BP) register through the write-gather pipe, as libogc's GX_LOAD_BP_REG does.
static inline void bp(uint32_t v) {
    wgPipe->U8 = 0x61;
    __asm__ volatile("" ::: "memory");
    wgPipe->U32 = v;
    __asm__ volatile("" ::: "memory");
}

// Per-pass state, written straight to the GPU's registers (g_raw) or through libogc. libogc's setters
// update shadow copies first, and GX_LoadTexObj makes the next draw redo the texture-size setup, which
// added up to ~3,600 instructions a pass. Only the konst colors, the product stages' ops, and the
// texture addresses change from pass to pass.
static int g_raw = 1;

// x's bytes into the konst colors, and each product stage's op: subtract when x_k < 0 (flipped by
// `flip`). d0 is stage 0's starting value and must be what load_layout() set.
static void set_pass(const uint8_t *kb, const uint8_t *neg, int n, int flip, int d0, int clamp_last) {
    for (int kc = 0; kc < n / 4; kc++) {
        const uint8_t *c = kb + 4 * kc; // r, g, b, a
        if (!g_raw) {
            GXColor col = {c[0], c[1], c[2], c[3]};
            GX_SetTevKColor(GX_KCOLOR0 + kc, col);
            continue;
        }
        bp((uint32_t)(0xe0 + 2 * kc) << 24 | 1u << 23 | (uint32_t)c[3] << 12 | c[0]);
        uint32_t bg = (uint32_t)(0xe1 + 2 * kc) << 24 | 1u << 23 | (uint32_t)c[1] << 12 | c[2];
        bp(bg); // three times, like GX_SetTevKColor
        bp(bg);
        bp(bg);
    }
    for (int k = 0; k < n; k++) {
        int sub = neg[k] ^ flip, clamp = clamp_last && k == n - 1;
        int op = sub ? GX_TEV_SUB : GX_TEV_ADD, bias = sub ? GX_TB_ADDHALF : GX_TB_SUBHALF;
        if (!g_raw) {
            GX_SetTevColorOp(GX_TEVSTAGE0 + k, op, bias, GX_CS_SCALE_1, clamp, GX_TEVPREV);
            continue;
        }
        bp((uint32_t)(0xc0 + 2 * k) << 24 | GX_TEVPREV << 22 | GX_CS_SCALE_1 << 20 | (uint32_t)clamp << 19 |
           (uint32_t)op << 18 | (uint32_t)bias << 16 | GX_CC_HALF << 12 | GX_CC_TEXC << 8 | GX_CC_KONST << 4 |
           (k > 0 ? GX_CC_CPREV : d0));
    }
}

// Textures t0 .. t0 + n - 1 of g into texmaps 0 .. n - 1. The first pass of a matmul loads them fully;
// later passes have the same size and format, so only the address registers change.
static void set_textures(const GxMat *g, int t0, int n, int first) {
    for (int t = 0; t < n; t++) {
        if (first || !g_raw) {
            GX_LoadTexObj(&g->obj[t0 + t], GX_TEXMAP0 + t);
            continue;
        }
        uint32_t addr = MEM_VIRTUAL_TO_PHYSICAL(g->tex + (size_t)(t0 + t) * g->tex_bytes) >> 5;
        bp((uint32_t)(t < 4 ? 0x94 + t : 0xb4 + t - 4) << 24 | (addr & 0xffffff));
    }
}

// Draw-sync tokens: the GPU sets its token register when it reaches one in the command stream, after
// everything before it, framebuffer copies included, is done.
static uint16_t put_token(void) {
    GX_SetDrawSync(++g_token); // also flushes the write-gather pipe
    return g_token;
}

// If a token never shows up (100 ms), fall back to GX_DrawDone for good: correct, just without overlap.
static int g_tokens_failed;

static void wait_token(uint16_t t) {
    if (!g_tokens_failed) {
        uint64_t t0 = gettime();
        while ((int16_t)(GX_GetDrawSync() - t) < 0)
            if (ticks_to_millisecs(gettime() - t0) > 100) {
                g_tokens_failed = 1;
                break;
            }
        if (!g_tokens_failed) return;
    }
    GX_DrawDone();
}

// pixel i (0..15) of a 4x4 RGBA8 tile: R at 2i+1, G at 32+2i, B at 33+2i
static inline void read_rgb(const uint8_t *buf, int width, int x, int y, int *rgb) {
    const uint8_t *tile = buf + ((((y >> 2) * (width >> 2)) + (x >> 2)) << 6);
    int i = ((y & 3) << 2) | (x & 3);
    rgb[0] = tile[2 * i + 1];
    rgb[1] = tile[32 + 2 * i];
    rgb[2] = tile[32 + 2 * i + 1];
}

// framebuffer slot -> its first tile in the copy
static const uint8_t *slot_base(const GxMat *g, int slot, int slots_x, int cw) {
    return g_copy + ((size_t)((slot / slots_x) * g->ph / 4) * (cw / 4) + (slot % slots_x) * g->pw / 4) * 64;
}

// Adds one batch of passes into xout, tile by tile, so the framebuffer copy,
// the scales and xout are all read in order. Per row, the float operations are
// the same as gxmatmul.py's: y += (s * xscale) * partial, pass by pass.
static void reduce_batch(const GxMat *g, float *xout, int p0, int np, int pc, int draws, int slots_x, int cw) {
    const uint8_t *lo[MAX_PASSES], *hi[MAX_PASSES];
    const float *sp[MAX_PASSES];
    int padded = 3 * g->npx, clamp8 = draws == 1;
    for (int q = 0; q < np; q++) {
        lo[q] = slot_base(g, q * draws, slots_x, cw);
        hi[q] = slot_base(g, q * draws + 1, slots_x, cw);
        sp[q] = g->st + (size_t)(((p0 + q) * pc) / g->gs) * padded;
    }
    const float *xs = g_xscale + p0;
    for (int ty = 0; ty < g->ph / 4; ty++) {
        for (int tx = 0; tx < g->pw / 4; tx++) {
            size_t off = ((size_t)ty * (cw / 4) + tx) * 64;
            for (int i = 0; i < 16; i++) {
                int pix = (ty * 4 + (i >> 2)) * g->pw + tx * 4 + (i & 3);
                if (pix >= g->npx) continue;
                int row = 3 * pix, n = g->rows - row < 3 ? g->rows - row : 3;
                float a0 = xout[row], a1 = n > 1 ? xout[row + 1] : 0.0f, a2 = n > 2 ? xout[row + 2] : 0.0f;
                for (int q = 0; q < np; q++) {
                    const uint8_t *t = lo[q] + off;
                    float v0, v1, v2;
                    if (clamp8) {
                        v0 = g_lut_c8[t[2 * i + 1]];
                        v1 = g_lut_c8[t[32 + 2 * i]];
                        v2 = g_lut_c8[t[33 + 2 * i]];
                    } else {
                        const uint8_t *h = hi[q] + off;
                        v0 = g_lut_hi[h[2 * i + 1]] + g_lut_lo[t[2 * i + 1]];
                        v1 = g_lut_hi[h[32 + 2 * i]] + g_lut_lo[t[32 + 2 * i]];
                        v2 = g_lut_hi[h[33 + 2 * i]] + g_lut_lo[t[33 + 2 * i]];
                    }
                    const float *s = sp[q] + row; // padded, so s[1] and s[2] exist
                    a0 += (s[0] * xs[q]) * v0;
                    a1 += (s[1] * xs[q]) * v1;
                    a2 += (s[2] * xs[q]) * v2;
                }
                xout[row] = a0;
                if (n > 1) xout[row + 1] = a1;
                if (n > 2) xout[row + 2] = a2;
            }
        }
    }
}

// Integer pass sums for the selftest hash.
static void collect_partials(const GxMat *g, int p0, int np, int passes, int draws, int slots_x, int cw) {
    for (int q = 0; q < np; q++) {
        int ls = q * draws, hs = ls + 1;
        for (int pix = 0; pix < g->npx; pix++) {
            int px = pix % g->pw, py = pix / g->pw, lo[3], hi[3];
            read_rgb(g_copy, cw, (ls % slots_x) * g->pw + px, (ls / slots_x) * g->ph + py, lo);
            read_rgb(g_copy, cw, (hs % slots_x) * g->pw + px, (hs / slots_x) * g->ph + py, hi);
            for (int c = 0; c < 3 && 3 * pix + c < g->rows; c++)
                g_partials[(size_t)(3 * pix + c) * passes + p0 + q] =
                    (int16_t)(draws == 1 ? lo[c] - 128 : 8 * (hi[c] - 128) + (lo[c] & 7));
        }
    }
}

// The blended classifier (BlendMatrix in tools/tev_sim/gxmatmul.py has the details). Every pass draws
// over the same pixels: pass 0 replaces them with A0 + C0 + sum, odd passes flip every stage's sign and
// subtract (C0 - sum), even passes add (C0 + sum). The C0s cancel in pairs, so the framebuffer ends
// with A0 + the whole row's sum, and the CPU reads one byte per row.
static void run_blend(GxMat *g, float *xout, const float *x) {
    static uint8_t kb[MAX_PASSES * PLANES], neg[MAX_PASSES * PLANES];
    int passes = g->cols / 16, base = BLEND_A0 + (passes & 1 ? BLEND_C0 : 0);
    const float *lut = g_lut_bl[passes & 1];
    float xscale;
    uint64_t ta = gettime();
    load_layout(LAYOUT_BLEND);
    quantize(x, g->cols, BLEND_HEADROOM, kb, neg, &xscale);
    GX_SetNumTevStages(16);
    for (int p = 0; p < passes; p++) {
        int odd = p & 1;
        set_pass(kb + 16 * p, neg + 16 * p, 16, odd, GX_CC_C0, 1);
        if (p < 2) {
            s16 c = p == 0 ? BLEND_A0 + BLEND_C0 : BLEND_C0;
            GXColorS10 c0 = {c, c, c, c};
            GX_SetTevColorS10(GX_TEVREG0, c0);
        }
        GX_SetBlendMode(p == 0 ? GX_BM_NONE : odd ? GX_BM_SUBTRACT : GX_BM_BLEND, GX_BL_ONE, GX_BL_ONE, GX_LO_CLEAR);
        set_textures(g, 2 * p, 2, p == 0);
        draw_quad(0, 0, g->pw, g->ph);
    }
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    GX_SetTexCopySrc(0, 0, g->pw, g->ph);
    GX_SetTexCopyDst(g->pw, g->ph, GX_TF_RGBA8, GX_FALSE);
    g_copy = copy_buf(g->pw * g->ph * 4);
    GX_CopyTex(g_copy, GX_FALSE);
    uint64_t tb = gettime();
    GX_DrawDone();
    uint64_t tc = gettime();
    DCInvalidateRange(g_copy, g->pw * g->ph * 4);
    g_last_copy = g_copy;
    g_last_cw = g->pw;
    g_last_ch = g->ph;

    for (int ty = 0; ty < g->ph / 4; ty++) {
        for (int tx = 0; tx < g->pw / 4; tx++) {
            const uint8_t *t = g_copy + ((size_t)ty * (g->pw / 4) + tx) * 64;
            for (int i = 0; i < 16; i++) {
                int pix = (ty * 4 + (i >> 2)) * g->pw + tx * 4 + (i & 3);
                if (pix >= g->npx) continue;
                int row = 3 * pix, n = g->rows - row < 3 ? g->rows - row : 3;
                uint8_t b[3] = {t[2 * i + 1], t[32 + 2 * i], t[33 + 2 * i]};
                for (int c = 0; c < n; c++) {
                    if (xout) xout[row + c] = (g->srow[row + c] * xscale) * lut[b[c]];
                    if (g_partials) g_partials[row + c] = (int16_t)(b[c] - base);
                }
            }
        }
    }
    uint64_t td = gettime();
    g_stats.draw_ticks += tb - ta;
    g_stats.wait_ticks += tc - tb;
    g_stats.reduce_ticks += td - tc;
    g_stats.draws += passes;
    g_stats.matmuls++;
}

// acc[0..2] += xs[q] * (byte - 128) for q < n (n >= 1), where pass q's bytes are R at r + q * stride and
// G, B at gb + q * stride. psq_l turns bytes into floats (GQR6 is set to u8), and ps_madds0 updates two rows
// with one rounding, like fmadds. TevMatrix.__call__ in tools/tev_sim/gxmatmul.py replays these operations.
// The float accumulators load and store with lfs/stfs and merges: acc + 1 is only 4-byte aligned.
static inline void sum_pixel(const uint8_t *r, const uint8_t *gb, int stride, const float *xs, int n, float *acc) {
    static const float k128 = 128.0f;
    double a0, a12, a2, vr, vgb, xq, k;
    int off = 0;
    __asm__ volatile("lfs %[a0], 0(%[acc])\n\t"
                     "lfs %[a12], 4(%[acc])\n\t"
                     "lfs %[a2], 8(%[acc])\n\t"
                     "ps_merge00 %[a12], %[a12], %[a2]\n\t"
                     "lfs %[k], 0(%[k128])\n\t"
                     "ps_merge00 %[k], %[k], %[k]\n\t"
                     "mtctr %[n]\n"
                     "1:\n\t"
                     "psq_lx %[vr], %[r], %[off], 1, 6\n\t" // R (the other half is 1.0, unused)
                     "psq_lx %[vgb], %[gb], %[off], 0, 6\n\t"
                     "lfs %[xq], 0(%[xs])\n\t"
                     "ps_sub %[vr], %[vr], %[k]\n\t"
                     "ps_sub %[vgb], %[vgb], %[k]\n\t"
                     "addi %[xs], %[xs], 4\n\t"
                     "add %[off], %[off], %[stride]\n\t"
                     "ps_madds0 %[a0], %[vr], %[xq], %[a0]\n\t"
                     "ps_madds0 %[a12], %[vgb], %[xq], %[a12]\n\t"
                     "bdnz 1b\n\t"
                     "stfs %[a0], 0(%[acc])\n\t"
                     "stfs %[a12], 4(%[acc])\n\t"
                     "ps_merge11 %[a2], %[a12], %[a12]\n\t"
                     "stfs %[a2], 8(%[acc])\n\t"
                     : [a0] "=&f"(a0), [a12] "=&f"(a12), [a2] "=&f"(a2), [vr] "=&f"(vr), [vgb] "=&f"(vgb),
                       [xq] "=&f"(xq), [k] "=&f"(k), [xs] "+b"(xs), [off] "+r"(off)
                     : [r] "b"(r), [gb] "b"(gb), [stride] "r"(stride), [n] "r"(n), [acc] "b"(acc), [k128] "b"(&k128)
                     : "ctr", "memory");
}

// clamp8 with one weight scale per row, in chunks of CHUNK passes so the CPU sums one chunk while the
// GPU draws the next. Chunks alternate between two framebuffer columns and two halves of a copy buffer.
// Pass q of a chunk draws at (column, q * ph), so its part of the chunk's copy is one block, stride
// bytes after the previous pass's, and sum_pixel walks the passes for one pixel at a time. The sums
// stay unscaled in g_acc until the end applies the row scales.
#define CHUNK 6 // must match CHUNK in tools/tev_sim/check_probe.py

static void issue_chunk(GxMat *g, const float *x, int p0, int np, int col, uint8_t *dst) {
    uint8_t kb[16], neg[16];
    for (int i = 0; i < np; i++) {
        int p = p0 + i;
        quantize(x + 16 * p, 16, g_headroom, kb, neg, &g_xscale[p]);
        set_pass(kb, neg, 16, 0, GX_CC_HALF, 1);
        set_textures(g, 2 * p, 2, p == 0);
        draw_quad(col * g->pw, i * g->ph, g->pw, g->ph);
    }
    GX_SetTexCopySrc(col * g->pw, 0, g->pw, np * g->ph);
    GX_SetTexCopyDst(g->pw, np * g->ph, GX_TF_RGBA8, GX_FALSE);
    GX_CopyTex(dst, GX_FALSE);
}

static void sum_chunk(const GxMat *g, const uint8_t *buf, int p0, int np, int passes, int stride) {
    if (!g_partials) {
        CAST_SetGQR6(GQR_TYPE_U8, 0);
        for (int ty = 0; ty < g->ph / 4; ty++) {
            for (int tx = 0; tx < g->pw / 4; tx++) {
                const uint8_t *t = buf + ((size_t)ty * (g->pw / 4) + tx) * 64;
                for (int i = 0; i < 16; i++) {
                    int pix = (ty * 4 + (i >> 2)) * g->pw + tx * 4 + (i & 3);
                    if (pix < g->npx) sum_pixel(t + 2 * i + 1, t + 32 + 2 * i, stride, g_xscale + p0, np, g_acc + 3 * pix);
                }
            }
        }
        return;
    }
    for (int q = 0; q < np; q++) {
        for (int pix = 0; pix < g->npx; pix++) {
            int rgb[3];
            read_rgb(buf, g->pw, pix % g->pw, q * g->ph + pix / g->pw, rgb);
            for (int c = 0; c < 3 && 3 * pix + c < g->rows; c++)
                g_partials[(size_t)(3 * pix + c) * passes + p0 + q] = (int16_t)(rgb[c] - 128);
        }
    }
}

static void run_rows(GxMat *g, float *xout, const float *x) {
    int passes = g->cols / 16, stride = g->pw * g->ph * 4;
    int chunk = CHUNK < EFB_H / g->ph ? CHUNK : EFB_H / g->ph, nchunks = (passes + chunk - 1) / chunk;
    uint8_t *base = copy_buf((size_t)2 * chunk * stride), *buf[2] = {base, base + (size_t)chunk * stride};
    uint16_t tok[2] = {0, 0};
    load_layout(GXM_CLAMP8);
    GX_SetNumTevStages(16);
    memset(g_acc, 0, 3 * g->npx * sizeof(float));

    for (int c = 0; c <= nchunks; c++) {
        uint64_t ta = gettime();
        if (c < nchunks) {
            int p0 = c * chunk, np = passes - p0 < chunk ? passes - p0 : chunk;
            issue_chunk(g, x, p0, np, c & 1, buf[c & 1]);
            tok[c & 1] = put_token();
            g_stats.draws += np;
        }
        uint64_t tb = gettime(), tc = tb;
        if (c > 0) { // the previous chunk, while the GPU works on this one
            int p0 = (c - 1) * chunk, np = passes - p0 < chunk ? passes - p0 : chunk;
            uint8_t *b = buf[(c - 1) & 1];
            wait_token(tok[(c - 1) & 1]);
            tc = gettime();
            DCInvalidateRange(b, stride * np);
            sum_chunk(g, b, p0, np, passes, stride);
            g_last_copy = b;
            g_last_cw = g->pw;
            g_last_ch = np * g->ph;
        }
        uint64_t td = gettime();
        g_stats.draw_ticks += tb - ta;
        g_stats.wait_ticks += tc - tb;
        g_stats.reduce_ticks += td - tc;
    }
    if (xout)
        for (int r = 0; r < g->rows; r++) xout[r] = g->srow[r] * g_acc[r];
    g_stats.matmuls++;
}

// run_rows for several matrices that multiply the same x and have the same columns (wq, wk, wv, or w1, w3):
// their chunks go out as one run. After a matrix's last chunk is issued, the next matrix's first one follows
// at once, so the GPU draws it while the CPU adds that last chunk up. One matrix at a time, the GPU had
// nothing to do then, and the CPU nothing while the next matrix's first chunk was drawn: on a Wii the CPU
// waited 0.9 ms of a token that way. Each matrix gets its passes and sums exactly as from run_rows.
#define GROUP_MAX 3

static void run_rows_group(GxMat *const *gs, float *const *xouts, int n, const float *x) {
    int first[GROUP_MAX + 1], chunk[GROUP_MAX], stride[GROUP_MAX], passes = gs[0]->cols / 16, total = 0;
    size_t most = 0;
    for (int i = 0; i < n; i++) {
        stride[i] = gs[i]->pw * gs[i]->ph * 4;
        chunk[i] = CHUNK < EFB_H / gs[i]->ph ? CHUNK : EFB_H / gs[i]->ph;
        first[i] = total;
        total += (passes + chunk[i] - 1) / chunk[i];
        if ((size_t)chunk[i] * stride[i] > most) most = (size_t)chunk[i] * stride[i];
    }
    first[n] = total;
    uint8_t *base = copy_buf(2 * most), *buf[2] = {base, base + most};
    uint16_t tok[2] = {0, 0};
    load_layout(GXM_CLAMP8);
    GX_SetNumTevStages(16);

    for (int c = 0, mi = 0, mj = 0; c <= total; c++) { // chunk c is matrix mi's, chunk c - 1 matrix mj's
        uint64_t ta = gettime();
        if (c < total) {
            while (c >= first[mi + 1]) mi++;
            int p0 = (c - first[mi]) * chunk[mi], np = passes - p0 < chunk[mi] ? passes - p0 : chunk[mi];
            issue_chunk(gs[mi], x, p0, np, c & 1, buf[c & 1]);
            tok[c & 1] = put_token();
            g_stats.draws += np;
        }
        uint64_t tb = gettime(), tc = tb;
        if (c > 0) { // the chunk before, while the GPU works on this one
            while (c - 1 >= first[mj + 1]) mj++;
            GxMat *g = gs[mj];
            int p0 = (c - 1 - first[mj]) * chunk[mj], np = passes - p0 < chunk[mj] ? passes - p0 : chunk[mj];
            uint8_t *b = buf[(c - 1) & 1];
            wait_token(tok[(c - 1) & 1]);
            tc = gettime();
            if (p0 == 0) memset(g_acc, 0, 3 * g->npx * sizeof(float)); // this matrix's first chunk
            DCInvalidateRange(b, stride[mj] * np);
            sum_chunk(g, b, p0, np, passes, stride[mj]);
            g_last_copy = b;
            g_last_cw = g->pw;
            g_last_ch = np * g->ph;
            if (p0 + np == passes && xouts[mj]) // and its last
                for (int r = 0; r < g->rows; r++) xouts[mj][r] = g->srow[r] * g_acc[r];
        }
        uint64_t td = gettime();
        g_stats.draw_ticks += tb - ta;
        g_stats.wait_ticks += tc - tb;
        g_stats.reduce_ticks += td - tc;
    }
    g_stats.matmuls += n;
}

// GXM_SUM: a layer matrix's passes added up in the framebuffer, the way run_blend does it for the output
// layer, on clamp8's per-row textures in their 4-pixel-wide regions. The passes go in `groups` runs, each
// into its own pixels and with its own activation scale: group i draws at x = i * pw, pass after pass over
// the same pixels. The first pass of a run replaces them with A0 + C0 + sum, odd passes flip every stage's
// sign and subtract (C0 - sum), even passes add (C0 + sum). The C0s cancel in pairs, so a run ends at
// A0 + its sum (+ C0 after an odd number of passes), as long as nothing left 0..255 on the way. One copy
// brings all groups back, side by side: a pixel's bytes are one 64-byte tile apart from group to group,
// which is the stride sum_pixel walks. It takes 128 off every byte, and `corr` puts the difference right.
// A0 sits in the middle of what the sum may be on the way: -A0 .. 255 - A0 - C0.
#define SUM_C0 32
#define SUM_A0 111
#define SUM_MAX_GROUPS 48

static int sum_groups(const GxMat *g) {
    int passes = g->cols / 16, n = g_sum_groups < passes ? g_sum_groups : passes;
    if (n > SUM_MAX_GROUPS) n = SUM_MAX_GROUPS;
    if (n * g->pw > EFB_W) n = EFB_W / g->pw;
    return n;
}

static void run_sum(GxMat *g, float *xout, const float *x) {
    static uint8_t kb[MAX_PASSES * PLANES], neg[MAX_PASSES * PLANES];
    int passes = g->cols / 16, groups = sum_groups(g);
    int base[SUM_MAX_GROUPS];
    float corr = 0.0f;
    uint64_t ta = gettime();
    load_layout(LAYOUT_BLEND);
    GX_SetNumTevStages(16);
    for (int gi = 0, p = 0; gi < groups; gi++) {
        int np = passes / groups + (gi < passes % groups); // as numpy's array_split shares them out
        quantize(x + 16 * p, 16 * np, g_headroom, kb, neg, &g_xscale[gi]);
        for (int i = 0; i < np; i++, p++) {
            int odd = i & 1;
            set_pass(kb + 16 * i, neg + 16 * i, 16, odd, GX_CC_C0, 1);
            if (i < 2) {
                s16 c = i == 0 ? SUM_A0 + SUM_C0 : SUM_C0;
                GXColorS10 c0 = {c, c, c, c};
                GX_SetTevColorS10(GX_TEVREG0, c0);
            }
            GX_SetBlendMode(i == 0 ? GX_BM_NONE : odd ? GX_BM_SUBTRACT : GX_BM_BLEND, GX_BL_ONE, GX_BL_ONE, GX_LO_CLEAR);
            set_textures(g, 2 * p, 2, p == 0);
            draw_quad(gi * g->pw, 0, g->pw, g->ph);
        }
        base[gi] = SUM_A0 + (np & 1 ? SUM_C0 : 0);
        corr += g_xscale[gi] * (float)(base[gi] - 128);
    }
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    int cw = groups * g->pw;
    uint8_t *buf = copy_buf((size_t)cw * g->ph * 4);
    GX_SetTexCopySrc(0, 0, cw, g->ph);
    GX_SetTexCopyDst(cw, g->ph, GX_TF_RGBA8, GX_FALSE);
    GX_CopyTex(buf, GX_FALSE);
    uint16_t tok = put_token();
    uint64_t tb = gettime();
    wait_token(tok);
    uint64_t tc = gettime();
    DCInvalidateRange(buf, cw * g->ph * 4);
    g_last_copy = buf;
    g_last_cw = cw;
    g_last_ch = g->ph;

    if (g_partials) { // the selftest hash: every row's sums as integers
        for (int pix = 0; pix < g->npx; pix++)
            for (int gi = 0; gi < groups; gi++) {
                int rgb[3];
                read_rgb(buf, cw, gi * g->pw + pix % g->pw, pix / g->pw, rgb);
                for (int c = 0; c < 3 && 3 * pix + c < g->rows; c++)
                    g_partials[(size_t)(3 * pix + c) * groups + gi] = (int16_t)(rgb[c] - base[gi]);
            }
    } else {
        memset(g_acc, 0, 3 * g->npx * sizeof(float));
        CAST_SetGQR6(GQR_TYPE_U8, 0);
        for (int ty = 0; ty < g->ph / 4; ty++) {
            for (int tx = 0; tx < g->pw / 4; tx++) {
                const uint8_t *t = buf + ((size_t)ty * (cw / 4) + tx) * 64;
                for (int i = 0; i < 16; i++) {
                    int pix = (ty * 4 + (i >> 2)) * g->pw + tx * 4 + (i & 3);
                    if (pix < g->npx) sum_pixel(t + 2 * i + 1, t + 32 + 2 * i, (g->pw / 4) * 64, g_xscale, groups, g_acc + 3 * pix);
                }
            }
        }
        if (xout)
            for (int r = 0; r < g->rows; r++) xout[r] = g->srow[r] * (g_acc[r] - corr);
    }
    uint64_t td = gettime();
    g_stats.draw_ticks += tb - ta;
    g_stats.wait_ticks += tc - tb;
    g_stats.reduce_ticks += td - tc;
    g_stats.draws += passes;
    g_stats.matmuls++;
}

static void run(GxMat *g, float *xout, const float *x) {
    if (!g_state_set) set_state();
    if (g->kind == SCALES_BLEND) {
        run_blend(g, xout, x);
        return;
    }
    if (g_mode == GXM_SUM && g->per_row) {
        run_sum(g->per_row, xout, x);
        return;
    }
    if (g_mode == GXM_CLAMP8 && g->per_row) {
        run_rows(g->per_row, xout, x);
        return;
    }
    int clamp8 = g_mode != GXM_EXACT11; // GXM_SUM without a per-row twin: plain clamp8
    int pc = clamp8 ? 16 : 8, draws = clamp8 ? 1 : 2;
    int passes = g->cols / pc, tex_per_pass = pc / PLANES;
    int slots_x = EFB_W / g->pw, slots = slots_x * (EFB_H / g->ph);
    int per_batch = slots / draws;
    // Batches small enough for their copy to fit in g_hot, if a row of slots does: reading a copy from MEM2
    // costs more than another sync. (A stacked w1, w3 takes two batches in exact11.)
    int hot = g_hot ? HOT_BYTES / (slots_x * g->pw * g->ph * 4) * slots_x / draws : 0;
    if (hot > 0 && hot < per_batch) per_batch = hot;

    load_layout(clamp8 ? GXM_CLAMP8 : GXM_EXACT11);
    if (xout) memset(xout, 0, g->rows * sizeof(float));

    uint8_t kb[16], neg[16];
    for (int p0 = 0; p0 < passes; p0 += per_batch) {
        int np = passes - p0 < per_batch ? passes - p0 : per_batch;
        uint64_t ta = gettime();
        for (int i = 0; i < np; i++) {
            int p = p0 + i;
            quantize(x + p * pc, pc, g_headroom, kb, neg, &g_xscale[p]);
            set_pass(kb, neg, pc, 0, clamp8 ? GX_CC_HALF : GX_CC_ZERO, clamp8);
            set_textures(g, p * tex_per_pass, tex_per_pass, p == 0);
            int slot = i * draws;
            if (clamp8) {
                GX_SetNumTevStages(16);
                draw_quad((slot % slots_x) * g->pw, (slot / slots_x) * g->ph, g->pw, g->ph);
            } else {
                GX_SetNumTevStages(8); // low byte of the exact sum
                draw_quad((slot % slots_x) * g->pw, (slot / slots_x) * g->ph, g->pw, g->ph);
                GX_SetNumTevStages(11); // floor(sum / 8) + 128
                draw_quad(((slot + 1) % slots_x) * g->pw, ((slot + 1) / slots_x) * g->ph, g->pw, g->ph);
            }
        }
        int used = np * draws;
        int cw = (used < slots_x ? used : slots_x) * g->pw;
        int ch = ((used + slots_x - 1) / slots_x) * g->ph;
        GX_SetTexCopySrc(0, 0, cw, ch);
        GX_SetTexCopyDst(cw, ch, GX_TF_RGBA8, GX_FALSE);
        g_copy = copy_buf((size_t)cw * ch * 4);
        GX_CopyTex(g_copy, GX_FALSE);
        uint64_t tb = gettime();
        GX_DrawDone();
        uint64_t tc = gettime();
        DCInvalidateRange(g_copy, cw * ch * 4);
        g_last_copy = g_copy;
        g_last_cw = cw;
        g_last_ch = ch;
        if (xout) reduce_batch(g, xout, p0, np, pc, draws, slots_x, cw);
        if (g_partials) collect_partials(g, p0, np, passes, draws, slots_x, cw);
        uint64_t td = gettime();
        g_stats.draw_ticks += tb - ta;
        g_stats.wait_ticks += tc - tb;
        g_stats.reduce_ticks += td - tc;
        g_stats.draws += used;
    }
    g_stats.matmuls++;
}

void gxm_matmul(void *gpu, float *xout, const float *x) { run((GxMat *)gpu, xout, x); }

void gxm_matmul_group(int n, void *const *gpu, float *const *xout, const float *x) {
    GxMat *rows[GROUP_MAX];
    int together = g_mode == GXM_CLAMP8 && n >= 2 && n <= GROUP_MAX && !g_partials;
    for (int i = 0; i < n && together; i++) {
        GxMat *g = (GxMat *)gpu[i];
        rows[i] = g->per_row;
        if (g->kind != SCALES_GROUP || !g->per_row || g->cols != ((GxMat *)gpu[0])->cols) together = 0;
    }
    if (together) {
        if (!g_state_set) set_state();
        run_rows_group(rows, xout, n, x);
        return;
    }
    for (int i = 0; i < n; i++) run((GxMat *)gpu[i], xout[i], x);
}

uint32_t gxm_partials_hash(void *gpu, const float *x, int rows) {
    GxMat *g = (GxMat *)gpu;
    int passes = g->kind == SCALES_BLEND ? 1 : g->cols / (g_mode == GXM_EXACT11 ? 8 : 16); // blended: one sum per row
    if (g->kind != SCALES_BLEND && g_mode == GXM_SUM && g->per_row) passes = sum_groups(g->per_row); // a sum per group
    g_partials = (int16_t *)calloc((size_t)g->rows * passes, sizeof(int16_t));
    if (!g_partials) return 0;
    run(g, NULL, x);
    uint32_t h = 2166136261u;
    size_t n = (size_t)(rows < g->rows ? rows : g->rows) * passes; // row-major, so a stack's first part comes first
    for (size_t i = 0; i < n; i++) {
        uint16_t v = (uint16_t)g_partials[i];
        h = (h ^ (v & 0xff)) * 16777619u;
        h = (h ^ (v >> 8)) * 16777619u;
    }
    free(g_partials);
    g_partials = NULL;
    return h;
}

const uint8_t *gxm_last_copy(int *w, int *h) {
    *w = g_last_cw;
    *h = g_last_ch;
    return g_last_copy;
}

void gxm_set_raw_issue(int on) { g_raw = on; }

int gxm_tokens_failed(void) { return g_tokens_failed; }

const void *gxm_texture_memory(void *gpu, size_t *bytes) {
    GxMat *g = (GxMat *)gpu;
    *bytes = (size_t)g->tex_bytes * g->ntex;
    return g->tex;
}

float gxm_time_draws(void *gpu, int stages, int fmt, int tiny) {
    static uint8_t small[32 * 4 * 4] __attribute__((aligned(32))); // 32 x 4 RGBA8, sampled over and over
    GxMat *g = (GxMat *)gpu;
    int passes = g->cols / 16, tw = PLANES * g->pw;
    uint8_t kb[16], neg[16];
    memset(kb, 100, sizeof(kb));
    memset(neg, 0, sizeof(neg));
    if (!g_state_set) set_state();
    g_layout = -1;
    load_layout(LAYOUT_BLEND);
    if (fmt < 0)
        for (int k = 0; k < 16; k++) GX_SetTevOrder(GX_TEVSTAGE0 + k, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLORNULL);
    GXColorS10 c0 = {64, 64, 64, 64};
    GX_SetTevColorS10(GX_TEVREG0, c0);
    GX_SetNumTevStages(stages);
    GXTexObj obj[2];
    if (tiny) {
        memset(small, 77, sizeof(small));
        DCFlushRange(small, sizeof(small));
        GX_InitTexObj(&obj[0], small, 32, 4, GX_TF_RGBA8, GX_REPEAT, GX_REPEAT, GX_FALSE);
        GX_InitTexObjFilterMode(&obj[0], GX_NEAR, GX_NEAR);
        GX_LoadTexObj(&obj[0], GX_TEXMAP0);
        GX_LoadTexObj(&obj[0], GX_TEXMAP1);
    }
    GX_DrawDone();
    uint64_t t0 = gettime();
    for (int p = 0; p < passes; p++) {
        int odd = p & 1;
        set_pass(kb, neg, 16, odd, GX_CC_C0, 1);
        GX_SetBlendMode(p == 0 ? GX_BM_NONE : odd ? GX_BM_SUBTRACT : GX_BM_BLEND, GX_BL_ONE, GX_BL_ONE, GX_LO_CLEAR);
        if (!tiny && fmt == g->fmt) {
            set_textures(g, 2 * p, 2, p == 0);
        } else if (!tiny && fmt >= 0) { // the same memory read as another texel format no bigger than it
            for (int t = 0; t < 2; t++) {
                GX_InitTexObj(&obj[t], g->tex + (size_t)(2 * p + t) * g->tex_bytes, tw, g->ph, fmt, GX_CLAMP, GX_CLAMP,
                              GX_FALSE);
                GX_InitTexObjFilterMode(&obj[t], GX_NEAR, GX_NEAR);
                GX_LoadTexObj(&obj[t], GX_TEXMAP0 + t);
            }
        }
        draw_quad(0, 0, g->pw, g->ph);
    }
    GX_DrawDone();
    uint64_t t1 = gettime();
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    g_layout = -1;
    return ticks_to_microsecs(t1 - t0) / 1000.0f;
}

float gxm_time_passes(void *gpu, int reps, const GxmTiming *t, float *issue_us) {
    static uint8_t small[32 * 4 * 4] __attribute__((aligned(32))); // 32 x 4 RGBA8, sampled over and over
    GxMat *g = (GxMat *)gpu;
    if (g->per_row) g = g->per_row; // what GPU fast draws
    int passes = g->cols / 16, slots = EFB_W / g->pw, n = 0, mode = -1;
    uint8_t kb[16], neg[16];
    memset(kb, 100, sizeof(kb));
    memset(neg, 0, sizeof(neg));
    if (!g_state_set) set_state();
    g_layout = -1;
    load_layout(LAYOUT_BLEND);
    if (t->tex == 2)
        for (int k = 0; k < 16; k++) GX_SetTevOrder(GX_TEVSTAGE0 + k, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLORNULL);
    GXColorS10 c0 = {64, 64, 64, 64};
    GX_SetTevColorS10(GX_TEVREG0, c0);
    GX_SetNumTevStages(t->stages);
    GXTexObj obj;
    if (t->tex == 1) {
        memset(small, 77, sizeof(small));
        DCFlushRange(small, sizeof(small));
        GX_InitTexObj(&obj, small, 32, 4, GX_TF_RGBA8, GX_REPEAT, GX_REPEAT, GX_FALSE);
        GX_InitTexObjFilterMode(&obj, GX_NEAR, GX_NEAR);
        GX_LoadTexObj(&obj, GX_TEXMAP0);
        GX_LoadTexObj(&obj, GX_TEXMAP1);
    }
    int copy_h = t->copy * g->ph > EFB_H ? EFB_H / g->ph * g->ph : t->copy * g->ph; // as tall as run_rows' chunks
    uint8_t *buf = copy_buf((size_t)g->pw * (copy_h ? copy_h : g->ph) * 4);
    static float xs[MAX_PASSES * PLANES];
    static uint8_t qb[MAX_PASSES * PLANES], qn[MAX_PASSES * PLANES];
    for (int k = 0; k < g->cols; k++) xs[k] = (float)(((k * 37) % 101) - 50) / 16.0f;
    GX_DrawDone();
    uint64_t t0 = gettime();
    for (int r = 0; r < reps; r++) {
        if (t->matmul & 8) {
            float scale;
            quantize(xs, g->cols, 0.25f, qb, qn, &scale);
        }
        for (int p = 0; p < passes; p++, n++) {
            int odd = p & 1, first = n == 0;
            if (first || (t->per_pass & 1)) set_pass(kb, neg, 16, t->blend == 2 ? odd : 0, GX_CC_C0, 1);
            if (t->tex == 0 && (first || (t->per_pass & 2))) set_textures(g, 2 * p, 2, first || (p == 0 && (t->matmul & 1)));
            int want = t->blend == 0 ? GX_BM_NONE : t->blend == 1 ? GX_BM_BLEND : t->blend == 3 ? GX_BM_SUBTRACT
                                                                 : odd ? GX_BM_SUBTRACT : GX_BM_BLEND;
            if (want != mode) GX_SetBlendMode(mode = want, GX_BL_ONE, want == GX_BM_NONE ? GX_BL_ZERO : GX_BL_ONE, GX_LO_CLEAR);
            draw_quad(t->spread ? (n % slots) * g->pw : 0, 0, g->pw, g->ph);
            if (t->copy && (p + 1) % t->copy == 0) {
                GX_SetTexCopySrc(0, 0, g->pw, copy_h);
                GX_SetTexCopyDst(g->pw, copy_h, GX_TF_RGBA8, GX_FALSE);
                GX_CopyTex(buf, GX_FALSE);
            }
        }
        if (t->matmul & 2) {
            GX_SetTexCopySrc(0, 0, g->pw, g->ph);
            GX_SetTexCopyDst(g->pw, g->ph, GX_TF_RGBA8, GX_FALSE);
            GX_CopyTex(buf, GX_FALSE);
        }
        if (t->matmul & 4) wait_token(put_token());
    }
    GX_Flush();
    uint64_t t1 = gettime();
    GX_DrawDone();
    uint64_t t2 = gettime();
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    g_layout = -1;
    if (issue_us) *issue_us = (float)ticks_to_nanosecs(t1 - t0) / 1000.0f / n;
    return (float)ticks_to_nanosecs(t2 - t0) / 1000.0f / n;
}

int gxm_probe_shape(const LlmModel *m, const LlmMatrix *const *w, const int *rows, int n, int cols, int pw, int blend,
                    const float *x, GxmShape *out) {
    Stack st = {n, {0}, {NULL}};
    int total = 0;
    for (int i = 0; i < n; i++) {
        st.rows[i] = rows[i];
        st.w[i] = w[i];
        total += rows[i];
    }
    g_force_pw = pw;
    GxMat *g = blend ? upload(m, &st, cols, SCALES_BLEND) : upload_layer(m, &st, cols);
    g_force_pw = 0;
    GxMat *d = g && !blend ? g->per_row : g; // what GPU fast draws
    float *y = (float *)malloc(total * sizeof(float));
    if (!d || !y) {
        gxm_free(g);
        free(y);
        return -1;
    }
    out->pw = d->pw;
    out->ph = d->ph;
    // GPU clocks for the draws (on a Wii the texture counters next to it read 0 through libogc)
    u32 unused;
    GX_SetGPMetric(GX_PERF0_CLOCKS, GX_PERF1_NONE);
    GX_ClearGPMetric();
    out->draw_ms = gxm_time_draws(d, 16, d->fmt, 0);
    GX_ReadGPMetric(&out->clocks, &unused);
    GX_SetGPMetric(GX_PERF0_NONE, GX_PERF1_NONE);
    gxm_forget_layout();
    run(g, y, x); // once to warm up, then timed
    uint64_t t0 = gettime();
    for (int r = 0; r < 5; r++) run(g, y, x);
    out->matmul_ms = ticks_to_microsecs(gettime() - t0) / 5000.0f;
    out->hash = gxm_partials_hash(g, x, total);
    gxm_free(g);
    free(y);
    return 0;
}

void gxm_forget_layout(void) { g_layout = -1; }

void gxm_get_stats(GxmStats *out) { *out = g_stats; }
void gxm_reset_stats(void) { memset(&g_stats, 0, sizeof(g_stats)); }
