// engine.h: the model and its engines, as the UI sees them. engine.c is the one file that talks to
// source/llm.c and source/gx_matmul.c.
#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>

// Where the matmuls run: the console app's four engines, with its numbers, so "engine N" in autoplay.txt
// means the same in both apps.
#define ENGINE_COUNT 4

typedef void (*EngineProgressFn)(int percent);
typedef int (*EnginePieceFn)(const char *piece, void *user); // return nonzero to stop the story

typedef struct {
    int tokens;           // positions generated, the prompt's included. -1: engine_error() says why
    unsigned long gen_ms; // spent after the first token
    double tok_s;         // after the first token, as the console app counts it
} EngineRun;

// Looks for /llama/model.bin on the SD card, then on a USB drive. Nonzero: there is none, and
// engine_error() says so. engine_root() is that device from then on.
//
// A file /llama/model.txt there picks a second model: its first line names a folder under /llama/ (up to
// 24 letters, digits, '-' and '_'), and engine_load() takes model.bin and tokenizer.bin from that folder.
int engine_find(void);
// Loads the model and its tokenizer from there. Returns nonzero on failure, and engine_error() says why.
int engine_load(EngineProgressFn progress);
// Uploads the weights to the GPU as textures, as far as they fit. Engines that need more stay unavailable.
void engine_start_gpu(void);
// Gives everything back: the GPU's copies, the engine's buffers, the model and its tokenizer. For an app
// that does other things too. After it engine_find() and the two calls above start over.
void engine_unload(void);

const char *engine_error(void);
const char *engine_root(void);     // "sd:" or "usb:"
const char *engine_folder(void);   // "" for the card's own model, "NAME/" for the one model.txt picked
int engine_context(void);          // the longest story the model can tell, in tokens
const char *engine_name(int engine);
const char *engine_short_name(int engine); // for a table: "GPU fast"
int engine_available(int engine);
int engine_fastest(void);          // of those available: GPU fast, else split, else the CPU
const char *engine_model_note(void); // one line about the model, for the menu
const char *engine_gpu_note(void);   // one line about the GPU setup
const char *engine_gpu_stats(void);  // one line about the latest story's GPU work, "" if it had none

// One line with the sums of three GPU matmuls for a fixed input: the console app's bench selftest.
// tools/tev_sim/check_dolphin.py knows what they have to be.
const char *engine_selftest(void);

// Tells a story until it has `steps` tokens (0: until the model's context is full), the model ends it, or
// on_piece returns nonzero.
void engine_tell(int engine, const char *prompt, float temperature, int steps, EnginePieceFn on_piece, void *user,
                 EngineRun *run);

#endif
