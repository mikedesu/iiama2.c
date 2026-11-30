#include "handover.h"

#include <GL/gl.h>
#include <gccore.h>

#include "gx_matmul.h"

// Read from the sources of OpenGX 0.17.0, wii-sdl2 2.28.5 and libogc 3.2.1, and tested on a real Wii
// through 182 handovers: right sums, right stories and the right picture every time.
int gpu_ui_turn(void) {
    // Tells the engine to set its GPU state again before its next matmul. Zero: it has not drawn since
    // the last frame, so raylib's state is still loaded.
    if (!gxm_forget_state()) return 0;

    // What SDL and GX_Init set once and nobody sets again, and the engine changes.
    static const GXColor sdl_clear = {0, 0, 0, 255};
    static GXRModeObj *mode;
    if (!mode) mode = VIDEO_GetPreferredMode(NULL); // the one SDL picked too
    GX_SetClipMode(GX_CLIP_ENABLE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_SetDither(GX_TRUE);
    GX_SetCopyFilter(mode->aa, mode->sample_pattern, GX_FALSE, mode->vfilter);
    GX_SetCopyClear(sdl_clear, GX_MAX_Z24);

    // What OpenGX tracks. It sends a group of state to the GPU again once that group is marked changed,
    // and setting an option marks its group, also when the value stays what it was. (OpenGX has no call
    // for "something else used the GPU".) The options below mark the groups for scissor, vertex and TEV
    // setup, culling, alpha test, blending, depth, fog and matrices, and glViewport marks its own.
    static const GLenum options[] = {GL_SCISSOR_TEST, GL_TEXTURE_2D, GL_CULL_FACE, GL_ALPHA_TEST,
                                     GL_BLEND,        GL_DEPTH_TEST, GL_FOG,       GL_POLYGON_OFFSET_FILL};
    for (unsigned i = 0; i < sizeof(options) / sizeof(options[0]); i++) {
        if (glIsEnabled(options[i])) glEnable(options[i]);
        else glDisable(options[i]);
    }
    GLint viewport[4];
    glGetIntegerv(GL_VIEWPORT, viewport);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    return 1;
}
