#include <deadbeef.h>
#include <gtk/gtk.h>
#include <stdlib.h>
#include <string.h>

#include <gtkui_api.h>

static DB_functions_t *api;
extern int np_start(const char *, int);
extern void np_stop(void);
extern void np_event(int);
extern int np_status(char *, int);

static const char *meta(DB_playItem_t *it, const char *key) {
  const char *s = api->pl_find_meta(it, key);
  return s ? s : "";
}
int host_count(void) {
  ddb_playlist_t *p = api->plt_get_curr();
  if (!p)
    return 0;
  int n = api->plt_get_item_count(p, PL_MAIN);
  api->plt_unref(p);
  return n;
}
DB_playItem_t *host_item(int idx, char *path, char *artist, char *title) {
  ddb_playlist_t *p = api->plt_get_curr();
  if (!p)
    return NULL;
  DB_playItem_t *it = api->plt_get_item_for_idx(p, idx, PL_MAIN);
  api->plt_unref(p);
  if (!it)
    return NULL;
  api->pl_lock();
  g_strlcpy(path, meta(it, ":URI"), 4096);
  g_strlcpy(artist, meta(it, "artist"), 4096);
  g_strlcpy(title, meta(it, "title"), 4096);
  api->pl_unlock();
  return it;
}
void host_unref(DB_playItem_t *it) { api->pl_item_unref(it); }
DB_fileinfo_t *host_open(DB_playItem_t *it, int *fmt) {
  char id[256];
  api->pl_lock();
  g_strlcpy(id, meta(it, ":DECODER"), sizeof(id));
  api->pl_unlock();
  DB_decoder_t *d = (DB_decoder_t *)api->plug_get_for_id(id);
  if (!d || d->plugin.type != DB_PLUGIN_DECODER || !d->open || !d->init ||
      !d->read || !d->free)
    return NULL;
  DB_fileinfo_t *f = d->open(0);
  if (!f)
    return NULL;
  if (d->init(f, it) < 0 || f->plugin != d || f->fmt.channels < 1 ||
      f->fmt.channels > 8 || f->fmt.samplerate < 8000 ||
      f->fmt.samplerate > 192000 || f->fmt.bps < 8 || f->fmt.bps > 32 ||
      f->fmt.bps % 8 || f->fmt.flags || (f->fmt.is_float && f->fmt.bps != 32)) {
    d->free(f);
    return NULL;
  }
  fmt[0] = f->fmt.samplerate;
  fmt[1] = f->fmt.channels;
  fmt[2] = f->fmt.channelmask;
  return f;
}
int host_read(DB_fileinfo_t *f, float *data) {
  int32_t buf[4096 * 8];
  ddb_waveformat_t input = f->fmt, out = input;
  int size = input.channels * input.bps / 8;
  int n = f->plugin->read(f, (char *)buf, 4096 * size);
  if (n <= 0)
    return n;
  if (n > 4096 * size || n % size || memcmp(&input, &f->fmt, sizeof(input)))
    return -1;
  out.bps = 32;
  out.is_float = 1;
  return api->pcm_convert(&input, (char *)buf, &out, (char *)data, n) / 4;
}
void host_close(DB_fileinfo_t *f) { f->plugin->free(f); }
int host_current(char *path) {
  DB_playItem_t *it = api->streamer_get_playing_track_safe();
  if (!it)
    return 0;
  api->pl_lock();
  g_strlcpy(path, meta(it, ":URI"), 4096);
  api->pl_unlock();
  api->pl_item_unref(it);
  return 1;
}
static DB_playItem_t *find(const char *path, int *idx) {
  ddb_playlist_t *p = api->plt_get_curr();
  if (!p)
    return NULL;
  DB_playItem_t *it = api->plt_get_first(p, PL_MAIN);
  while (it) {
    api->pl_lock();
    int match = !strcmp(path, meta(it, ":URI"));
    api->pl_unlock();
    if (match)
      break;
    DB_playItem_t *next = api->pl_get_next(it, PL_MAIN);
    api->pl_item_unref(it);
    it = next;
  }
  if (idx && it)
    *idx = api->plt_get_item_idx(p, it, PL_MAIN);
  api->plt_unref(p);
  return it;
}
// Only the Rust worker touches the pending queue and preview references.
static DB_playItem_t *pending;
void host_cancel(void) {
  if (!pending)
    return;
  if (api->playqueue_get_count() == 1 && api->playqueue_test(pending) >= 0)
    api->playqueue_remove(pending);
  api->pl_item_unref(pending);
  pending = NULL;
}
int host_enqueue(const char *current, const char *path) {
  char playing[4096];
  if (api->playqueue_get_count() || !host_current(playing) ||
      strcmp(current, playing))
    return 0;
  DB_playItem_t *it = find(path, NULL);
  if (!it)
    return 0;
  if (api->playqueue_get_count() || api->playqueue_push(it) < 0) {
    api->pl_item_unref(it);
    return 0;
  }
  if (pending)
    api->pl_item_unref(pending);
  pending = it;
  return 1;
}
static char preview[4096];
static int seek_ms, wait_ticks;
int host_preview(const char *path, int start) {
  int idx = -1;
  DB_playItem_t *it = find(path, &idx);
  if (!it)
    return 0;
  api->pl_item_unref(it);
  if (idx < 0)
    return 0;
  g_strlcpy(preview, path, sizeof(preview));
  seek_ms = start;
  wait_ticks = 40;
  api->sendmessage(DB_EV_PLAY_NUM, 0, idx, 0);
  return 1;
}
void host_preview_tick(void) {
  char playing[4096];
  if (!preview[0])
    return;
  if (!host_current(playing) || strcmp(playing, preview)) {
    if (--wait_ticks <= 0)
      preview[0] = 0;
    return;
  }
  wait_ticks = 0;
  if (seek_ms >= 0) {
    api->sendmessage(DB_EV_SEEK, 0, seek_ms, 0);
    seek_ms = -seek_ms - 1;
  } else if (api->streamer_get_playpos() >= (-seek_ms - 1) * 0.001 + 10) {
    api->sendmessage(DB_EV_STOP, 0, 0, 0);
    preview[0] = 0;
  }
}
static ddb_gtkui_t *gtkui;
static gboolean sync_order(gpointer data);
static void set_radio(int on) {
  if (on)
    api->streamer_set_shuffle(DDB_SHUFFLE_OFF);
  api->conf_set_int("nextplay.radio", on);
  np_event(on ? 6 : 7);
  if (gtkui)
    g_idle_add(sync_order, NULL);
}

static void order_selected(GtkCheckMenuItem *item, gpointer data) {
  if (!gtk_check_menu_item_get_active(item))
    return;
  int on = GPOINTER_TO_INT(data);
  // GTKUI also activates Off when refreshing unrelated preferences. Only
  // explicit menu selections should override Radio in that case.
  if (!on && !gtk_get_current_event_device())
    return;
  if (on != api->conf_get_int("nextplay.radio", 0))
    set_radio(on);
}

static gboolean sync_order(gpointer data) {
  (void)data;
  GtkWidget *win = gtkui ? gtkui->get_mainwin() : NULL;
  if (!win)
    return G_SOURCE_REMOVE;
  // GTKUI 1.10 stores the Glade widget IDs on the main window.
  GtkWidget *off = g_object_get_data(G_OBJECT(win), "order_linear");
  if (!GTK_IS_RADIO_MENU_ITEM(off))
    return G_SOURCE_REMOVE;
  GtkWidget *radio = g_object_get_data(G_OBJECT(win), "nextplay_order");
  if (!radio) {
    GtkWidget *menu = gtk_widget_get_parent(off);
    if (!GTK_IS_MENU_SHELL(menu))
      return G_SOURCE_REMOVE;
    radio = gtk_radio_menu_item_new_with_label_from_widget(
        GTK_RADIO_MENU_ITEM(off), "NextPlay Radio");
    gtk_menu_shell_append(GTK_MENU_SHELL(menu), radio);
    g_object_set_data(G_OBJECT(win), "nextplay_order", radio);
    gtk_widget_show(radio);
    for (GSList *it = gtk_radio_menu_item_get_group(GTK_RADIO_MENU_ITEM(off));
         it; it = it->next)
      g_signal_connect_after(it->data, "activate", G_CALLBACK(order_selected),
                             GINT_TO_POINTER(it->data == radio));
  }
  if (api->conf_get_int("nextplay.radio", 0)) {
    if (api->streamer_get_shuffle() != DDB_SHUFFLE_OFF)
      set_radio(0);
    else
      gtk_check_menu_item_set_active(GTK_CHECK_MENU_ITEM(radio), TRUE);
  } else if (gtk_check_menu_item_get_active(GTK_CHECK_MENU_ITEM(radio))) {
    gtk_check_menu_item_set_active(GTK_CHECK_MENU_ITEM(off), TRUE);
  }
  return G_SOURCE_REMOVE;
}
static ddb_gtkui_widget_t *create_widget(void);
static int connect_plugin(void) {
  gtkui = (ddb_gtkui_t *)api->plug_get_for_id(DDB_GTKUI_PLUGIN_ID);
  if (gtkui && gtkui->gui.plugin.version_major == DDB_GTKUI_API_VERSION_MAJOR)
    gtkui->w_reg_widget("NextPlay", DDB_WF_SINGLE_INSTANCE, create_widget,
                        "nextplay", NULL);
  else
    gtkui = NULL;
  return np_start(api->get_system_dir(DDB_SYS_DIR_CONFIG),
                  api->conf_get_int("nextplay.radio", 0));
}
static int disconnect_plugin(void) {
  np_stop();
  return 0;
}
static int message(uint32_t id, uintptr_t ctx, uint32_t p1, uint32_t p2) {
  (void)ctx;
  (void)p2;
  if (gtkui && (id == DB_EV_PLUGINSLOADED || id == DB_EV_CONFIGCHANGED))
    g_idle_add_full(G_PRIORITY_LOW, sync_order, NULL, NULL);
  if (id == DB_EV_PLUGINSLOADED || id == DB_EV_PLAYLISTSWITCHED ||
      (id == DB_EV_PLAYLISTCHANGED && p1 == DDB_PLAYLIST_CHANGE_CONTENT))
    np_event(10);
  if (id == DB_EV_SONGCHANGED || id == DB_EV_SONGSTARTED)
    np_event(11);
  return 0;
}
static DB_plugin_action_t actions[7];
typedef struct {
  double fraction;
  int on;
  char prompt[512];
  int can_rate, enabled;
  char scan[128], next[1024], reason[512], transition[1024];
} View;
extern void np_view(View *);
static struct {
  GtkWidget *window, *source, *bar, *status, *next, *reason, *transition, *fit,
      *broke, *calibrate, *book, *prompt, *choices;
  gboolean active;
  guint timer;
} panel;

static GtkWidget *pack(GtkWidget *box, GtkWidget *child, gboolean expand) {
  gtk_box_pack_start(GTK_BOX(box), child, expand, TRUE, 0);
  return child;
}
static GtkWidget *line(GtkWidget *box, const char *title) {
  GtkWidget *w = pack(box, gtk_label_new(NULL), FALSE);
  gtk_label_set_xalign(GTK_LABEL(w), 0);
  if (title)
    gtk_label_set_markup(GTK_LABEL(w), title);
  else {
    gtk_label_set_ellipsize(GTK_LABEL(w), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(w), 52);
  }
  return w;
}
static void set_line(GtkWidget *w, const char *s) {
  if (strcmp(gtk_label_get_text(GTK_LABEL(w)), s)) {
    gtk_label_set_text(GTK_LABEL(w), s);
    gtk_widget_set_tooltip_text(w, s);
  }
}
static gboolean update_panel(gpointer unused) {
  (void)unused;
  View v = {0};
  np_view(&v);
  char name[1024] = {0};
  ddb_playlist_t *p = api->plt_get_curr();
  if (p) {
    api->plt_get_title(p, name, sizeof(name));
    api->plt_unref(p);
  }
  if (!g_utf8_validate(name, -1, NULL))
    name[0] = 0;
  set_line(panel.source, *name ? name : "Current playlist");
  int on = api->conf_get_int("nextplay.radio", 0);
  gboolean changing = on != v.on && v.enabled;
  set_line(panel.status, !v.enabled ? "Radio unavailable"
                         : changing ? "Updating…"
                         : on       ? "Radio on"
                                    : "Radio off");
  gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(panel.bar), v.fraction);
  gtk_progress_bar_set_text(GTK_PROGRESS_BAR(panel.bar), v.scan);
  set_line(panel.next, changing ? "Updating radio…" : v.next);
  set_line(panel.reason, v.reason);
  gtk_widget_set_visible(panel.reason, *v.reason != 0 && !changing);
  set_line(panel.transition, v.transition);
  gtk_widget_set_sensitive(panel.fit, v.can_rate);
  gtk_widget_set_sensitive(panel.broke, v.can_rate);
  gtk_widget_set_sensitive(panel.calibrate, panel.active || v.enabled);
  const gboolean ready =
      panel.active && g_str_has_prefix(v.prompt, "Question ");
  set_line(panel.prompt, panel.active || !v.enabled
                             ? v.prompt
                             : "5 questions · Answers are saved as you go.");
  gtk_widget_set_sensitive(panel.choices, ready);
  gtk_button_set_label(GTK_BUTTON(panel.calibrate),
                       !panel.active ? "Start calibration"
                       : ready       ? "End calibration"
                                     : "Return to radio");
  return G_SOURCE_CONTINUE;
}
static void end_calibration(void) {
  if (panel.active) {
    panel.active = FALSE;
    np_event(28);
  }
}
static void panel_closed(GtkWidget *w, gpointer unused) {
  (void)w;
  (void)unused;
  if (panel.book == w) {
    end_calibration();
    g_source_remove(panel.timer);
    memset(&panel, 0, sizeof(panel));
  }
}
static void page_changed(GtkNotebook *book, GtkWidget *page, guint index,
                         gpointer data) {
  (void)book;
  (void)page;
  (void)data;
  if (index == 0)
    end_calibration();
}
static gboolean show_action(gpointer data);
static void clicked(GtkButton *button, gpointer data) {
  (void)button;
  int op = GPOINTER_TO_INT(data);
  if (op == 3) {
    if (panel.active)
      gtk_notebook_set_current_page(GTK_NOTEBOOK(panel.book), 0);
    else {
      panel.active = TRUE;
      np_event(3);
    }
    update_panel(NULL);
  } else {
    if (op >= 23)
      gtk_widget_set_sensitive(panel.choices, FALSE);
    np_event(op);
  }
}
static GtkWidget *control(GtkWidget *box, const char *text, int op) {
  GtkWidget *button = pack(box, gtk_button_new_with_label(text), TRUE);
  g_signal_connect(button, "clicked", G_CALLBACK(clicked), GINT_TO_POINTER(op));
  return button;
}
static GtkWidget *page(const char *title) {
  GtkWidget *scroll = gtk_scrolled_window_new(NULL, NULL);
  GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 9);
  gtk_container_set_border_width(GTK_CONTAINER(box), 12);
  gtk_container_add(GTK_CONTAINER(scroll), box);
  gtk_notebook_append_page(GTK_NOTEBOOK(panel.book), scroll,
                           gtk_label_new(title));
  return box;
}
static GtkWidget *build_panel(void) {
  panel.book = gtk_notebook_new();
  GtkWidget *box = page("Radio");
  GtkWidget *top =
      pack(box, gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12), FALSE);
  panel.source = pack(top, gtk_label_new(NULL), TRUE);
  gtk_label_set_ellipsize(GTK_LABEL(panel.source), PANGO_ELLIPSIZE_END);
  gtk_label_set_xalign(GTK_LABEL(panel.source), 0);
  panel.status = pack(top, gtk_label_new(NULL), FALSE);
  panel.bar = pack(box, gtk_progress_bar_new(), FALSE);
  gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(panel.bar), TRUE);
  line(box, "<b>Up next</b>");
  panel.next = line(box, NULL);
  panel.reason = line(box, NULL);
  pack(box, gtk_separator_new(GTK_ORIENTATION_HORIZONTAL), FALSE);
  line(box, "<b>How was the last transition?</b>");
  panel.transition = line(box, NULL);
  GtkWidget *row = pack(box, gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8), FALSE);
  gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
  panel.fit = control(row, "Fit the mood", 1);
  panel.broke = control(row, "Broke the mood", 2);
  box = page("Calibration");
  line(box, "<b>Which song fits best after X?</b>");
  panel.prompt = line(box, NULL);
  line(box, "Play X, then compare A and B.\nEach preview takes over playback "
            "for 10 seconds.");
  panel.choices = pack(box, gtk_box_new(GTK_ORIENTATION_VERTICAL, 6), FALSE);
  const char *labels[] = {"Play X",   "Play A",   "Play B",       "Choose A",
                          "Choose B", "Both fit", "Neither fits", "Skip"};
  for (int i = 0; i < 8; i++) {
    if (i == 0 || i == 3 || i == 5 || i == 7) {
      row = pack(panel.choices, gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6),
                 FALSE);
      gtk_box_set_homogeneous(GTK_BOX(row), TRUE);
    }
    control(row, labels[i], 20 + i);
  }
  panel.calibrate = gtk_button_new();
  pack(box, panel.calibrate, FALSE);
  g_signal_connect(panel.calibrate, "clicked", G_CALLBACK(clicked),
                   GINT_TO_POINTER(3));
  gtk_widget_show_all(panel.book);
  update_panel(NULL);
  panel.timer = g_timeout_add(300, update_panel, NULL);
  g_signal_connect(panel.book, "destroy", G_CALLBACK(panel_closed), NULL);
  g_signal_connect(panel.book, "switch-page", G_CALLBACK(page_changed), NULL);
  return panel.book;
}
static ddb_gtkui_widget_t *create_widget(void) {
  if (panel.window)
    gtk_widget_destroy(panel.window);
  ddb_gtkui_widget_t *w = calloc(1, sizeof(*w));
  w->widget = gtk_event_box_new();
  gtk_container_add(GTK_CONTAINER(w->widget), build_panel());
  gtkui->w_override_signals(w->widget, w);
  gtk_widget_show_all(w->widget);
  return w;
}
static int action(DB_plugin_action_t *a, ddb_action_context_t ctx) {
  (void)ctx;
  int op = a - actions;
  if (op == 0) {
    set_radio(!api->conf_get_int("nextplay.radio", 0));
  } else if (op == 1 || op == 2)
    np_event(op);
  else if (api->plug_get_for_id(DDB_GTKUI_PLUGIN_ID))
    g_idle_add(show_action, GINT_TO_POINTER(op));
  return 0;
}
static gboolean show_action(gpointer data) {
  int op = GPOINTER_TO_INT(data);
  ddb_gtkui_t *gui = (ddb_gtkui_t *)api->plug_get_for_id(DDB_GTKUI_PLUGIN_ID);
  if (!gui || !gui->get_mainwin())
    return G_SOURCE_REMOVE;
  GtkWindow *parent = GTK_WINDOW(gui->get_mainwin());
  if (op == 5) {
    GtkWidget *d = gtk_message_dialog_new(
        parent, GTK_DIALOG_MODAL, GTK_MESSAGE_QUESTION, GTK_BUTTONS_OK_CANCEL,
        "Reset NextPlay preferences? Your index will be kept.");
    if (gtk_dialog_run(GTK_DIALOG(d)) == GTK_RESPONSE_OK)
      np_event(5);
    gtk_widget_destroy(d);
  } else {
    if (!panel.book) {
      panel.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
      GtkWindow *win = GTK_WINDOW(panel.window);
      gtk_window_set_title(win, "NextPlay Mood Radio");
      gtk_window_set_transient_for(win, parent);
      gtk_window_set_destroy_with_parent(win, TRUE);
      gtk_window_set_default_size(win, 440, 420);
      gtk_container_add(GTK_CONTAINER(win), build_panel());
    }
    gtk_notebook_set_current_page(GTK_NOTEBOOK(panel.book), op == 3);
    gtk_window_present(panel.window ? GTK_WINDOW(panel.window) : parent);
  }
  return G_SOURCE_REMOVE;
}
static DB_plugin_action_t *get_actions(DB_playItem_t *it) {
  (void)it;
  return &actions[6];
}
static int command(const char *bytes, int n, ddb_response_t *response) {
  char text[4096];
  char s[32] = {0};
  if (n <= 0 || n >= 32)
    return -1;
  memcpy(s, bytes, n);
  if (!strcmp(s, "on") || !strcmp(s, "off")) {
    set_radio(!strcmp(s, "on"));
  } else if (!strcmp(s, "fit"))
    np_event(1);
  else if (!strcmp(s, "broke"))
    np_event(2);
  else if (!strcmp(s, "status"))
    np_status(text, sizeof(text));
  else {
    g_strlcpy(text, "NextPlay: on | off | fit | broke | status", sizeof(text));
    return response->append(response, text, strlen(text));
  }
  if (!strcmp(s, "status"))
    return response->append(response, text, strlen(text));
  return 0;
}
static DB_misc_t plugin = {DDB_PLUGIN_SET_API_VERSION.plugin.type =
                               DB_PLUGIN_MISC,
                           .plugin.id = "ddb_nextplay",
                           .plugin.name = "NextPlay Mood Radio",
                           .plugin.version_minor = 1,
                           .plugin.connect = connect_plugin,
                           .plugin.disconnect = disconnect_plugin,
                           .plugin.message = message,
                           .plugin.get_actions = get_actions,
                           .plugin.exec_cmdline = command};
DB_plugin_t *host_load(DB_functions_t *host) {
  api = host;
  const char *names[] = {"nextplay_toggle",    "nextplay_fit", "nextplay_broke",
                         "nextplay_calibrate", "nextplay_why", "nextplay_reset",
                         "nextplay_panel"};
  const char *titles[] = {"Playback/NextPlay/Toggle Mood Radio",
                          "Playback/NextPlay/Last Transition Fit Mood",
                          "Playback/NextPlay/Last Transition Broke Mood",
                          "Playback/NextPlay/Quick 5-Question Calibration",
                          "Playback/NextPlay/Why This Track?",
                          "Playback/NextPlay/Reset Personal Profile",
                          "Playback/NextPlay/Show Radio Panel"};
  for (int i = 0; i < 7; i++)
    actions[i] =
        (DB_plugin_action_t){.name = names[i],
                             .title = titles[i],
                             .flags = DB_ACTION_COMMON | DB_ACTION_ADD_MENU,
                             .callback2 = action,
                             .next = i < 5 ? &actions[i + 1] : NULL};
  actions[0].flags = DB_ACTION_COMMON; // Keep existing hotkey bindings.
  actions[6].next = actions;
  return &plugin.plugin;
}
