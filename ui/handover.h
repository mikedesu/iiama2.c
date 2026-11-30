// handover.h: raylib and the GPU engine take turns on the Wii's graphics chip.
//
// Both were written to own it. raylib draws through SDL and OpenGX, the engine (source/gx_matmul.c) draws
// its matmuls, and each leaves the chip in a state the other cannot draw with. The engine looks after its
// own side: once it is told that somebody else drew, its next matmul sets everything up again. That
// leaves the app one rule:
//
//     call gpu_ui_turn() before every BeginDrawing(), and ClearBackground() right after it
//
// A frame drawn without gpu_ui_turn() after a matmul is not just a wrong picture. In the Dolphin emulator
// it hung the GPU and wrote garbage over the app's memory, an open file's buffer among it.
#ifndef HANDOVER_H
#define HANDOVER_H

// raylib is about to draw. If the engine used the chip since the last call, this puts raylib's GPU state
// back and returns 1. Otherwise it does nothing and returns 0, so calling it before every frame is cheap.
// The engine drew over the framebuffer, so the frame that follows has to redraw the whole screen. It was
// only ever tested with frames that begin with ClearBackground().
int gpu_ui_turn(void);

#endif
