// Pictures for a panel on the right of the screen: a face for the app, from the card.
//
// The files are portrait-0.png, portrait-1.png and so on in /llama/ui/, up to PORTRAIT_MAX of them. Each is
// a picture whose sides are powers of two (256x256 fits), and its top left PORTRAIT_W x PORTRAIT_H pixels are
// what gets drawn. The app shows number 0 in the menu, 1 while a story is told and 2 once it is done.
#ifndef UI_PORTRAIT_H
#define UI_PORTRAIT_H

#define PORTRAIT_W 200
#define PORTRAIT_H 250
#define PORTRAIT_MAX 8

// Loads portrait-0.png, portrait-1.png and so on from the folder, until one is missing or is no such
// picture. Returns how many came out, and portrait_note() has a line about it.
//
// Like the font: call it between two frames, and only once the model is loaded and its weights are uploaded.
// A picture takes 260 KB, and asked for that late, the memory comes from MEM2.
int portrait_load(const char *folder);
const char *portrait_note(void);

// The picture of that number, with its top left corner at x, y. A number past the last draws the last.
void portrait_draw(int number, int x, int y);

// Gives the pictures back. portrait_load() can be called anew afterwards.
void portrait_unload(void);

#endif
