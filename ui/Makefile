# iiama2-ui: iiama2.c with a raylib screen (see main.c).
#
# raylib's SDL platform and its OpenGL 1.1 renderer sit on devkitPro's wii-sdl2 and wii-opengx (OpenGL
# 1.x implemented over the Wii's GX). The recipe follows the wii-jolt project,
# https://github.com/b12n-oss/wii-jolt. The engine's files come from ../source.
#
# Once: ./fetch-raylib.sh puts raylib's sources in vendor/. Then build inside the devkitPPC image, from
# the top folder of the repo:
#   docker run --rm -v "$PWD":/src -w /src/ui devkitpro/devkitppc make

ifeq ($(strip $(DEVKITPPC)),)
$(error "Please set DEVKITPPC in your environment. export DEVKITPPC=<path to>devkitPPC")
endif

include $(DEVKITPPC)/wii_rules

TARGET := iiama2-ui
BUILD  := build
RAYLIB := vendor/raylib/src
ENGINE := ../source

ifeq ($(wildcard $(RAYLIB)/raylib.h),)
$(error "No raylib sources in $(RAYLIB): run ./fetch-raylib.sh first")
endif

PKG_CONFIG := $(DEVKITPRO)/portlibs/wii/bin/powerpc-eabi-pkg-config

CFLAGS := -O2 -Wall $(MACHDEP) $(shell $(PKG_CONFIG) --cflags sdl2) -I$(LIBOGC_INC) -I$(RAYLIB) -I$(ENGINE)

# For raylib's own files: pick its platform and renderer, and skip its warnings.
RAYLIB_CFLAGS := $(CFLAGS) -DPLATFORM_DESKTOP_SDL -DGRAPHICS_API_OPENGL_11 -w

# For the engine's files: the flags the console app's Makefile gives them, so that speeds compare.
ENGINE_CFLAGS := -g -O3 -Wall $(MACHDEP) -I$(LIBOGC_INC)

# The --wrap options send SDL's libwiikeyboard calls through the guards in wii.c.
LDFLAGS := $(MACHDEP) -Wl,-Map,$(BUILD)/$(TARGET).map \
           -Wl,--wrap=KEYBOARD_Init -Wl,--wrap=KEYBOARD_GetEvent
LIBS    := $(shell $(PKG_CONFIG) --libs sdl2)

APP_OBJS    := $(BUILD)/main.o $(BUILD)/engine.o $(BUILD)/handover.o $(BUILD)/portrait.o $(BUILD)/story.o \
               $(BUILD)/text.o $(BUILD)/wii.o
ENGINE_OBJS := $(BUILD)/llm.o $(BUILD)/gx_matmul.o
RAYLIB_OBJS := $(BUILD)/rcore.o $(BUILD)/rshapes.o $(BUILD)/rtextures.o $(BUILD)/rtext.o

.DEFAULT_GOAL := $(TARGET).dol

$(TARGET).dol: $(TARGET).elf
	elf2dol $< $@
	python3 ../tools/pad_dol.py $@  # newer Dolphin won't boot unpadded sections

# OpenGX is C++, so the C++ driver does the link.
$(TARGET).elf: $(APP_OBJS) $(ENGINE_OBJS) $(RAYLIB_OBJS)
	$(CXX) $^ $(LDFLAGS) $(LIBS) -o $@

$(APP_OBJS): $(BUILD)/%.o: %.c | $(BUILD)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

$(ENGINE_OBJS): $(BUILD)/%.o: $(ENGINE)/%.c | $(BUILD)
	$(CC) $(ENGINE_CFLAGS) -MMD -MP -c $< -o $@

$(RAYLIB_OBJS): $(BUILD)/%.o: $(RAYLIB)/%.c | $(BUILD)
	$(CC) $(RAYLIB_CFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD) $(TARGET).elf $(TARGET).dol

.PHONY: clean

-include $(APP_OBJS:.o=.d) $(ENGINE_OBJS:.o=.d)
