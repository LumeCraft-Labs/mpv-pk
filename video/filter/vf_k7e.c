/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>

#include <windows.h>

#include "common/common.h"
#include "filters/f_autoconvert.h"
#include "filters/filter.h"
#include "filters/filter_internal.h"
#include "filters/user_filters.h"
#include "misc/thread_pool.h"
#include "options/m_option.h"
#include "options/path.h"
#include "osdep/io.h"
#include "osdep/threads.h"
#include "video/fmt-conversion.h"
#include "video/img_format.h"
#include "video/mp_image.h"

#define K7SENGINE_ABI_VERSION 1

enum {
    K7SENGINE_OK = 0,
    K7SENGINE_BACKEND_DML = 1,
    K7SENGINE_BACKEND_CUDA = 2,
    K7SENGINE_BACKEND_TENSORRT = 3,
    K7SENGINE_PIXEL_FORMAT_RGB24 = 1,
    K7SENGINE_PIXEL_FORMAT_RGB48 = 2,
    K7SENGINE_PIXEL_FORMAT_RGBA32 = 3,
    K7SENGINE_PIXEL_FORMAT_RGBA64 = 4,
    K7SENGINE_PIXEL_FORMAT_YUVA32 = 5,
    K7SENGINE_PIXEL_FORMAT_YUV420P8 = 6,
    K7SENGINE_PIXEL_FORMAT_YUV420P10 = 7,
    K7SENGINE_PIXEL_FORMAT_YUV420P16 = 8,
    K7SENGINE_PIXEL_FORMAT_YUV422P8 = 9,
    K7SENGINE_PIXEL_FORMAT_YUV422P10 = 10,
    K7SENGINE_PIXEL_FORMAT_YUV422P16 = 11,
    K7SENGINE_PIXEL_FORMAT_YUV444P8 = 12,
    K7SENGINE_PIXEL_FORMAT_YUV444P10 = 13,
    K7SENGINE_PIXEL_FORMAT_YUV444P16 = 14,
    K7SENGINE_PIXEL_FORMAT_YUVA444P8 = 15,
    K7SENGINE_PIXEL_FORMAT_YUVA444P16 = 16,
    K7SENGINE_PIXEL_FORMAT_GBRP8 = 17,
    K7SENGINE_PIXEL_FORMAT_GBRP10 = 18,
    K7SENGINE_PIXEL_FORMAT_GBRP16 = 19,
    K7SENGINE_QUALITY_AUTO = 0,
    K7SENGINE_QUALITY_STANDARD = 1,
    K7SENGINE_QUALITY_HIGH = 2,
    K7SENGINE_QUALITY_EFFICIENT = 3,
    K7SENGINE_COLOR_RANGE_UNKNOWN = 0,
    K7SENGINE_COLOR_RANGE_FULL = 1,
    K7SENGINE_COLOR_RANGE_LIMITED = 2,
    K7SENGINE_CHROMA_UNKNOWN = 0,
    K7SENGINE_CHROMA_LEFT = 1,
    K7SENGINE_CHROMA_CENTER = 2,
    K7SENGINE_CHROMA_TOP_LEFT = 3,
    K7SENGINE_CHROMA_TOP_CENTER = 4,
    K7SENGINE_CHROMA_BOTTOM_LEFT = 5,
    K7SENGINE_CHROMA_BOTTOM_CENTER = 6,
};

typedef struct K7sEngine_Session K7sEngine_Session;
typedef void (*K7sEngine_ProgressCallback)(
    void *user_data, const char *message);

typedef struct K7sEngine_CreateOptions {
    uint32_t struct_size;
    const char *model_path;
    const char *runtime_path;
    int32_t backend;
    int32_t device_id;
    int32_t thread_count;
    uint32_t input_width;
    uint32_t input_height;
} K7sEngine_CreateOptions;

typedef struct K7sEngine_ModelInfo {
    uint32_t struct_size;
    int32_t input_channels;
    int32_t output_channels;
    int32_t temporal_frames;
    int32_t input_tensor_type;
    int32_t output_tensor_type;
    int64_t static_input_width;
    int64_t static_input_height;
    int64_t static_output_width;
    int64_t static_output_height;
} K7sEngine_ModelInfo;

typedef struct K7sEngine_Frame {
    uint32_t struct_size;
    int32_t pixel_format;
    uint32_t width;
    uint32_t height;
    const uint8_t *planes[4];
    int32_t strides[4];
    int32_t color_range;
    int32_t chroma_location;
    uint64_t frame_id;
} K7sEngine_Frame;

typedef struct K7sEngine_OutputOptions {
    uint32_t struct_size;
    int32_t pixel_format;
    int32_t quality_mode;
    int32_t color_range;
} K7sEngine_OutputOptions;

typedef struct K7sEngine_ProcessedImage {
    uint32_t struct_size;
    int32_t pixel_format;
    uint32_t width;
    uint32_t height;
    uint8_t *allocation;
    uint8_t *planes[4];
    int32_t strides[4];
} K7sEngine_ProcessedImage;

struct k7e_api {
    uint32_t (*get_abi_version)(void);
    const char *(*get_last_error)(void);
    int (*create)(const K7sEngine_CreateOptions *, K7sEngine_Session **);
    int (*create_with_progress)(
        const K7sEngine_CreateOptions *, K7sEngine_Session **,
        K7sEngine_ProgressCallback, void *);
    void (*destroy)(K7sEngine_Session *);
    int (*get_model_info)(const K7sEngine_Session *, K7sEngine_ModelInfo *);
    int (*process)(K7sEngine_Session *, const K7sEngine_Frame *,
                   uint32_t, const K7sEngine_OutputOptions *,
                   K7sEngine_ProcessedImage *);
    void (*free_image)(K7sEngine_ProcessedImage *);
};

struct vf_k7e_opts {
    char *model;
    char *library;
    char *runtime;
    int backend;
    int device;
    int threads;
    int streams;
    int output_format;
    int quality;
    char *skip_res;
};

struct k7e_job {
    struct priv *owner;
    struct mp_filter *filter;
    K7sEngine_Session *session;
    int stream_index;
    struct mp_image **frames;
    K7sEngine_Frame *inputs;
    int frame_count;
    K7sEngine_OutputOptions options;
    K7sEngine_ProcessedImage image;
    void (*free_image)(K7sEngine_ProcessedImage *);
    void *library_ref;
    char *error;
    int result;
    bool completed;
};

struct priv {
    struct vf_k7e_opts *opts;
    struct mp_autoconvert *convert;
    struct mp_autoconvert *convert_alpha;
    struct mp_autoconvert *convert_opaque;
    void *library_handle;
    struct k7e_api api;
    K7sEngine_Session **sessions;
    bool *stream_busy;
    int num_sessions;
    K7sEngine_ModelInfo model;
    int radius;
    int input_imgfmt;
    int engine_input_format;
    int input_component_bits;
    int output_engine_format;
    int quality;
    uint64_t skip_res_pixels;
    bool resolution_decided;
    bool passthrough;
    bool engine_initialized;
    bool dovi_warning_logged;

    struct mp_thread_pool *thread_pool;
    mp_mutex job_lock;
    mp_cond job_done;
    struct k7e_job **pending;
    int num_pending;
    int active_jobs;

    struct mp_image **frames;
    int num_frames;
    int64_t base_index;
    int64_t next_output;
    uint64_t input_generation;
    bool eof;
};

#define K7E_PROGRESS_UPDATE (WM_APP + 1)
#define K7E_PROGRESS_STOP (WM_APP + 2)

static const wchar_t k7e_progress_class[] = L"K7sEngineTensorRTProgress";

struct k7e_progress_window {
    mp_thread thread;
    mp_thread_id thread_id;
    HANDLE ready;
    mp_mutex lock;
    HWND hwnd;
    ULONGLONG start_tick;
    char status[256];
    char log[16384];
    size_t log_length;
    int scale_percent;
    bool created;
    bool visible;
};

static int k7e_progress_scale(
    const struct k7e_progress_window *p, int value)
{
    return MPMAX(1, value * p->scale_percent / 100);
}

static void k7e_progress_get_snapshot(
    struct k7e_progress_window *p,
    wchar_t *status, size_t status_size,
    wchar_t *log, size_t log_size)
{
    char message[sizeof(p->status)];
    char tail[sizeof(p->log)];
    mp_mutex_lock(&p->lock);
    snprintf(message, sizeof(message), "%s", p->status);
    size_t tail_length =
        MPMIN(p->log_length, sizeof(tail) - 1);
    memcpy(
        tail, p->log + p->log_length - tail_length,
        tail_length);
    mp_mutex_unlock(&p->lock);
    while (tail_length && tail[tail_length - 1] == '\n')
        tail_length -= 1;
    tail[tail_length] = '\0';
    if (MultiByteToWideChar(
            CP_UTF8, 0, message, -1,
            status, (int)status_size) <= 0)
    {
        swprintf(
            status, status_size,
            L"Preparing TensorRT engine; the first build may take several minutes.");
    }
    if (MultiByteToWideChar(
            CP_UTF8, 0, tail, -1,
            log, (int)log_size) <= 0) {
        log[0] = L'\0';
    }
}

static void k7e_progress_callback(
    void *user_data, const char *message)
{
    struct k7e_progress_window *p = user_data;
    if (!p || !message || !message[0]) {
        return;
    }
    size_t message_length = 0;
    while (message_length < sizeof(p->log) - 1 &&
           message[message_length]) {
        message_length += 1;
    }
    const size_t capacity = sizeof(p->log);
    size_t append_length = message_length + 1;
    if (append_length >= capacity) {
        append_length = capacity - 1;
    }
    mp_mutex_lock(&p->lock);
    if (p->log_length + append_length >= capacity) {
        size_t keep =
            capacity - 1 - append_length;
        if (keep < p->log_length) {
            const char *start =
                p->log + p->log_length - keep;
            const char *newline =
                memchr(start, '\n', keep);
            if (newline) {
                const size_t skipped =
                    (size_t)(newline + 1 - start);
                start += skipped;
                keep -= skipped;
            } else {
                keep = 0;
            }
            memmove(
                p->log, start, keep);
            p->log_length = keep;
        }
    }
    memcpy(
        p->log + p->log_length,
        message, append_length - 1);
    p->log_length += append_length - 1;
    p->log[p->log_length++] = '\n';
    p->log[p->log_length] = '\0';
    mp_mutex_unlock(&p->lock);
}

static LRESULT CALLBACK k7e_progress_wndproc(
    HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    struct k7e_progress_window *p =
        (struct k7e_progress_window *)GetWindowLongPtrW(
            hwnd, GWLP_USERDATA);
    switch (message) {
    case WM_NCCREATE: {
        const CREATESTRUCTW *create = (const CREATESTRUCTW *)lparam;
        SetWindowLongPtrW(
            hwnd, GWLP_USERDATA, (LONG_PTR)create->lpCreateParams);
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }
    case WM_TIMER: {
        if (!p)
            return 0;
        const ULONGLONG elapsed = GetTickCount64() - p->start_tick;
        if (!p->visible && elapsed >= 500) {
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            p->visible = true;
        }
        if (p->visible)
            InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    case K7E_PROGRESS_UPDATE:
        if (p && p->visible)
            InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    case K7E_PROGRESS_STOP:
        DestroyWindow(hwnd);
        return 0;
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        if (!p)
            return 0;
        PAINTSTRUCT paint;
        HDC window_dc = BeginPaint(hwnd, &paint);
        RECT client;
        GetClientRect(hwnd, &client);
        HDC dc = CreateCompatibleDC(window_dc);
        HBITMAP buffer = CreateCompatibleBitmap(
            window_dc, client.right, client.bottom);
        if (!dc || !buffer) {
            if (buffer)
                DeleteObject(buffer);
            if (dc)
                DeleteDC(dc);
            EndPaint(hwnd, &paint);
            return 0;
        }
        HGDIOBJ previous_buffer =
            SelectObject(dc, buffer);
        HBRUSH background = CreateSolidBrush(RGB(248, 248, 248));
        FillRect(dc, &client, background);
        DeleteObject(background);

        const HFONT heading = CreateFontW(
            -k7e_progress_scale(p, 24), 0, 0, 0,
            FW_SEMIBOLD, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        const HFONT body = CreateFontW(
            -k7e_progress_scale(p, 16), 0, 0, 0,
            FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        const HFONT log_font = CreateFontW(
            -k7e_progress_scale(p, 15), 0, 0, 0,
            FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
        const HFONT previous_font = (HFONT)SelectObject(dc, heading);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(32, 32, 32));
        const int margin = k7e_progress_scale(p, 24);
        RECT title = {
            margin, k7e_progress_scale(p, 16),
            client.right - margin, k7e_progress_scale(p, 50),
        };
        DrawTextW(
            dc, L"K7sEngine TensorRT preparation", -1, &title,
            DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

        wchar_t status[256];
        wchar_t log[16384];
        k7e_progress_get_snapshot(
            p, status, MP_ARRAY_SIZE(status),
            log, MP_ARRAY_SIZE(log));
        SelectObject(dc, body);
        RECT status_rect = {
            margin, k7e_progress_scale(p, 54),
            client.right - margin, k7e_progress_scale(p, 88),
        };
        DrawTextW(
            dc, status, -1, &status_rect,
            DT_LEFT | DT_TOP | DT_WORDBREAK | DT_NOPREFIX);

        const ULONGLONG elapsed_ms =
            GetTickCount64() - p->start_tick;
        const ULONGLONG elapsed_seconds = elapsed_ms / 1000;
        wchar_t elapsed[96];
        swprintf(
            elapsed, MP_ARRAY_SIZE(elapsed),
            L"Elapsed %llu:%02llu",
            elapsed_seconds / 60, elapsed_seconds % 60);
        RECT elapsed_rect = {
            margin, k7e_progress_scale(p, 90),
            client.right - margin, k7e_progress_scale(p, 116),
        };
        SetTextColor(dc, RGB(96, 96, 96));
        DrawTextW(
            dc, elapsed, -1, &elapsed_rect,
            DT_LEFT | DT_SINGLELINE);

        RECT track = {
            margin, k7e_progress_scale(p, 120),
            client.right - margin, k7e_progress_scale(p, 136),
        };
        HBRUSH track_brush = CreateSolidBrush(RGB(222, 222, 222));
        FillRect(dc, &track, track_brush);
        DeleteObject(track_brush);
        const int track_width = track.right - track.left;
        const int segment_width =
            MPMAX(k7e_progress_scale(p, 72), track_width / 4);
        const int travel = MPMAX(1, track_width - segment_width);
        const int offset = (int)((elapsed_ms / 12) % (ULONGLONG)travel);
        RECT segment = {
            track.left + offset,
            track.top,
            track.left + offset + segment_width,
            track.bottom,
        };
        HBRUSH segment_brush = CreateSolidBrush(RGB(0, 120, 212));
        FillRect(dc, &segment, segment_brush);
        DeleteObject(segment_brush);

        RECT log_panel = {
            margin, k7e_progress_scale(p, 148),
            client.right - margin,
            client.bottom - k7e_progress_scale(p, 20),
        };
        HBRUSH log_background = CreateSolidBrush(RGB(31, 31, 31));
        FillRect(dc, &log_panel, log_background);
        DeleteObject(log_background);
        RECT log_text = {
            log_panel.left + k7e_progress_scale(p, 12),
            log_panel.top + k7e_progress_scale(p, 10),
            log_panel.right - k7e_progress_scale(p, 12),
            log_panel.bottom - k7e_progress_scale(p, 10),
        };
        SelectObject(dc, log_font);
        SetTextColor(dc, RGB(225, 225, 225));
        const UINT log_flags =
            DT_LEFT | DT_TOP | DT_EXPANDTABS |
            DT_WORDBREAK | DT_NOPREFIX;
        RECT measured_log = log_text;
        const int measured_height = DrawTextW(
            dc, log, -1, &measured_log,
            log_flags | DT_CALCRECT);
        if (measured_height > 0) {
            RECT drawn_log = log_text;
            drawn_log.top =
                log_text.bottom - measured_height;
            drawn_log.bottom =
                drawn_log.top + measured_height;
            const int saved_dc = SaveDC(dc);
            IntersectClipRect(
                dc,
                log_text.left, log_text.top,
                log_text.right, log_text.bottom);
            DrawTextW(
                dc, log, -1, &drawn_log, log_flags);
            RestoreDC(dc, saved_dc);
        }

        SelectObject(dc, previous_font);
        DeleteObject(heading);
        DeleteObject(body);
        DeleteObject(log_font);
        BitBlt(
            window_dc,
            0, 0, client.right, client.bottom,
            dc, 0, 0, SRCCOPY);
        SelectObject(dc, previous_buffer);
        DeleteObject(buffer);
        DeleteDC(dc);
        EndPaint(hwnd, &paint);
        return 0;
    }
    case WM_DESTROY:
        KillTimer(hwnd, 1);
        PostQuitMessage(0);
        return 0;
    default:
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }
}

static unsigned __stdcall k7e_progress_thread(void *arg)
{
    struct k7e_progress_window *p = arg;
    p->thread_id = mp_thread_current_id();
    mp_thread_set_name("k7e-trt-progress");

    WNDCLASSEXW window_class = {
        .cbSize = sizeof(window_class),
        .lpfnWndProc = k7e_progress_wndproc,
        .hInstance = GetModuleHandleW(NULL),
        .hCursor = LoadCursorW(NULL, IDC_ARROW),
        .hbrBackground = (HBRUSH)(COLOR_WINDOW + 1),
        .lpszClassName = k7e_progress_class,
    };
    const ATOM atom = RegisterClassExW(&window_class);
    if (!atom && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        SetEvent(p->ready);
        MP_THREAD_RETURN();
    }

    RECT work_area = {0};
    SystemParametersInfoW(
        SPI_GETWORKAREA, 0, &work_area, 0);
    const int available_width = MPMAX(
        320,
        work_area.right - work_area.left -
            k7e_progress_scale(p, 48));
    const int available_height = MPMAX(
        240,
        work_area.bottom - work_area.top -
            k7e_progress_scale(p, 48));
    const int width =
        MPMIN(k7e_progress_scale(p, 760), available_width);
    const int height =
        MPMIN(k7e_progress_scale(p, 440), available_height);
    const int x = work_area.left +
                  (work_area.right - work_area.left - width) / 2;
    const int y = work_area.top +
                  (work_area.bottom - work_area.top - height) / 2;
    p->hwnd = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        k7e_progress_class,
        L"K7sEngine TensorRT",
        WS_POPUP | WS_CAPTION,
        x, y, width, height,
        NULL, NULL, window_class.hInstance, p);
    p->created = p->hwnd != NULL;
    if (p->created)
        SetTimer(p->hwnd, 1, 500, NULL);
    SetEvent(p->ready);
    if (!p->created)
        MP_THREAD_RETURN();

    MSG message;
    while (GetMessageW(&message, NULL, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    MP_THREAD_RETURN();
}

static struct k7e_progress_window *k7e_progress_start(
    struct mp_filter *f)
{
    struct k7e_progress_window *p =
        calloc(1, sizeof(*p));
    if (!p) {
        MP_WARN(f, "Could not allocate TensorRT progress window state.\n");
        return NULL;
    }
    p->ready = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!p->ready) {
        MP_WARN(f, "Could not create TensorRT progress window event.\n");
        free(p);
        return NULL;
    }
    mp_mutex_init(&p->lock);
    p->start_tick = GetTickCount64();
    const UINT dpi = GetDpiForSystem();
    p->scale_percent =
        (int)MPCLAMP(dpi * 100 / 96, 100, 300);
    snprintf(
        p->status, sizeof(p->status),
        "TensorRT: loading or building engine");
    if (mp_thread_create(&p->thread, k7e_progress_thread, p)) {
        MP_WARN(f, "Could not start TensorRT progress window thread.\n");
        CloseHandle(p->ready);
        mp_mutex_destroy(&p->lock);
        free(p);
        return NULL;
    }
    WaitForSingleObject(p->ready, INFINITE);
    if (!p->created) {
        MP_WARN(f, "Could not create TensorRT progress window.\n");
        mp_thread_join(p->thread);
        CloseHandle(p->ready);
        mp_mutex_destroy(&p->lock);
        free(p);
        return NULL;
    }
    return p;
}

static void k7e_progress_set(
    struct k7e_progress_window *p, int current, int total)
{
    if (!p)
        return;
    mp_mutex_lock(&p->lock);
    snprintf(
        p->status, sizeof(p->status),
        "TensorRT session %d/%d: preparing engine",
        current, total);
    mp_mutex_unlock(&p->lock);
    PostMessageW(p->hwnd, K7E_PROGRESS_UPDATE, 0, 0);
}

static void k7e_progress_stop(struct k7e_progress_window *p)
{
    if (!p)
        return;
    if (!PostMessageW(p->hwnd, K7E_PROGRESS_STOP, 0, 0))
        PostThreadMessageW(
            (DWORD)p->thread_id, WM_QUIT, 0, 0);
    mp_thread_join(p->thread);
    CloseHandle(p->ready);
    mp_mutex_destroy(&p->lock);
    free(p);
}

static void close_library(void *handle)
{
    if (handle)
        FreeLibrary((HMODULE)handle);
}

static const char *engine_error(struct priv *p)
{
    const char *error = p->api.get_last_error ? p->api.get_last_error() : NULL;
    return error && error[0] ? error : "unknown K7sEngine error";
}

static bool load_api_symbol(void *library, const char *name, void **symbol)
{
    *symbol = dlsym(library, name);
    return *symbol != NULL;
}

static bool load_engine(struct mp_filter *f)
{
    struct priv *p = f->priv;
    const char *library =
        p->opts->library && p->opts->library[0]
            ? p->opts->library
            : "K7sEngine.dll";
    char *resolved_library = NULL;
    if (strchr(library, '/') || strchr(library, '\\') ||
        (library[0] == '~'))
    {
        resolved_library =
            mp_get_user_path(f, f->global, library);
        library = resolved_library;
    }

    p->library_handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!p->library_handle) {
        MP_FATAL(f, "Could not load K7sEngine library '%s': %s\n",
                 library, dlerror());
        return false;
    }

#define LOAD_SYMBOL(field, name) \
    if (!load_api_symbol(p->library_handle, (name), \
                         (void **)&p->api.field)) \
    { \
        MP_FATAL(f, "K7sEngine is missing symbol '%s'.\n", (name)); \
        return false; \
    }

    LOAD_SYMBOL(get_abi_version, "K7sEngine_GetAbiVersion");
    LOAD_SYMBOL(get_last_error, "K7sEngine_GetLastError");
    LOAD_SYMBOL(create, "K7sEngine_Create");
    LOAD_SYMBOL(create_with_progress, "K7sEngine_CreateWithProgress");
    LOAD_SYMBOL(destroy, "K7sEngine_Destroy");
    LOAD_SYMBOL(get_model_info, "K7sEngine_GetModelInfo");
    LOAD_SYMBOL(process, "K7sEngine_Process");
    LOAD_SYMBOL(free_image, "K7sEngine_FreeProcessedImage");

#undef LOAD_SYMBOL

    if (p->api.get_abi_version() != K7SENGINE_ABI_VERSION) {
        MP_FATAL(f, "K7sEngine ABI mismatch; expected version %d.\n",
                 K7SENGINE_ABI_VERSION);
        return false;
    }
    return true;
}

static bool create_session_impl(
    struct mp_filter *f, uint32_t input_width, uint32_t input_height,
    struct k7e_progress_window *progress)
{
    struct priv *p = f->priv;
    char *model_path = mp_get_user_path(f, f->global, p->opts->model);
    char *runtime_path = NULL;
    if (p->opts->runtime && p->opts->runtime[0])
        runtime_path = mp_get_user_path(f, f->global, p->opts->runtime);

    K7sEngine_CreateOptions options = {
        .struct_size = sizeof(K7sEngine_CreateOptions),
        .model_path = model_path,
        .runtime_path = runtime_path,
        .backend = p->opts->backend,
        .device_id = p->opts->device,
        .thread_count = p->opts->threads,
        .input_width = input_width,
        .input_height = input_height,
    };
    p->sessions = talloc_zero_array(
        p, K7sEngine_Session *, p->opts->streams);
    p->stream_busy =
        talloc_zero_array(p, bool, p->opts->streams);
    if (!p->sessions || !p->stream_busy) {
        MP_FATAL(f, "Could not allocate K7sEngine sessions.\n");
        return false;
    }
    for (int n = 0; n < p->opts->streams; n++) {
        k7e_progress_set(progress, n + 1, p->opts->streams);
        const int status =
            p->opts->backend == K7SENGINE_BACKEND_TENSORRT
                ? p->api.create_with_progress(
                      &options, &p->sessions[n],
                      k7e_progress_callback, progress)
                : p->api.create(&options, &p->sessions[n]);
        if (status != K7SENGINE_OK) {
            MP_FATAL(f, "Could not create K7sEngine session %d: %s\n",
                     n, engine_error(p));
            return false;
        }
        p->num_sessions += 1;
    }

    p->model.struct_size = sizeof(p->model);
    if (p->api.get_model_info(
            p->sessions[0], &p->model) != K7SENGINE_OK) {
        MP_FATAL(f, "Could not read K7sEngine model metadata: %s\n",
                 engine_error(p));
        return false;
    }
    if (p->model.temporal_frames < 1 || p->model.temporal_frames > 1024 ||
        (p->model.temporal_frames & 1) == 0)
    {
        MP_FATAL(f, "K7sEngine model has an invalid temporal window: %d.\n",
                 p->model.temporal_frames);
        return false;
    }
    p->radius = (p->model.temporal_frames - 1) / 2;
    MP_INFO(f, "K7sEngine model: %d -> %d channels, %d-frame window.\n",
            p->model.input_channels, p->model.output_channels,
            p->model.temporal_frames);
    return true;
}

static bool create_session(
    struct mp_filter *f, uint32_t input_width, uint32_t input_height)
{
    struct priv *p = f->priv;
    struct k7e_progress_window *progress = NULL;
    if (p->opts->backend == K7SENGINE_BACKEND_TENSORRT)
        progress = k7e_progress_start(f);
    const bool result =
        create_session_impl(f, input_width, input_height, progress);
    k7e_progress_stop(progress);
    return result;
}

static void clear_frames(struct priv *p)
{
    for (int n = 0; n < p->num_frames; n++)
        mp_image_unrefp(&p->frames[n]);
    p->num_frames = 0;
    p->base_index = 0;
    p->next_output = 0;
}

static bool can_output(struct priv *p)
{
    if (!p->num_frames)
        return false;
    const int64_t last_index =
        p->base_index + p->num_frames - 1;
    return p->next_output <= last_index &&
           (p->eof || last_index >= p->next_output + p->radius);
}

static int64_t clamp_index(struct priv *p, int64_t index)
{
    const int64_t last_index =
        p->base_index + p->num_frames - 1;
    return MPMAX(p->base_index, MPMIN(last_index, index));
}

static void resolve_quality(
    struct priv *p, struct mp_image *source)
{
    if (p->quality != K7SENGINE_QUALITY_AUTO)
        return;
    const int source_bits =
        source->params.repr.bits.color_depth
            ? source->params.repr.bits.color_depth
            : (source->params.repr.bits.sample_depth
                   ? source->params.repr.bits.sample_depth
                   : 8);
    p->quality =
        source_bits > 8
            ? K7SENGINE_QUALITY_HIGH
            : K7SENGINE_QUALITY_STANDARD;
}

static bool image_has_dovi(const struct mp_image *source)
{
    return source->params.repr.sys ==
               PL_COLOR_SYSTEM_DOLBYVISION ||
           source->dovi ||
           source->params.repr.dovi;
}

static bool configure_input_format(struct mp_filter *f,
                                   struct mp_image *source)
{
    struct priv *p = f->priv;
    if (image_has_dovi(source) &&
        !p->dovi_warning_logged)
    {
        MP_WARN(
            f,
            "Dolby Vision detected; K7sEngine continues using the legacy "
            "RGB conversion path. DOVI/Profile 5 color reshaping is not "
            "fully supported for ONNX RGB models yet.\n");
        p->dovi_warning_logged = true;
    }
    const bool has_alpha =
        source->params.repr.alpha != PL_ALPHA_NONE ||
        (source->fmt.flags & MP_IMGFLAG_ALPHA);
    const bool high = p->quality == K7SENGINE_QUALITY_HIGH;
    const bool efficient =
        p->quality == K7SENGINE_QUALITY_EFFICIENT;
    const int source_bits =
        source->params.repr.bits.color_depth
            ? source->params.repr.bits.color_depth
            : (source->params.repr.bits.sample_depth
                   ? source->params.repr.bits.sample_depth
                   : 8);
    int input_imgfmt = 0;
    int engine_input_format = 0;

    if (p->model.output_channels == 1) {
        const bool keep_alpha =
            has_alpha && !efficient;
        const bool native_yuv =
            (source->fmt.flags & MP_IMGFLAG_YUV_P) &&
            !(source->fmt.flags & MP_IMGFLAG_GRAY) &&
            source->fmt.num_planes >= 3;
        const int shift_x =
            native_yuv ? source->fmt.chroma_xs : 0;
        const int shift_y =
            native_yuv ? source->fmt.chroma_ys : 0;
        const int bits = high ? 16 : 8;
        if (keep_alpha) {
            input_imgfmt =
                pixfmt2imgfmt(
                    bits == 16
                        ? AV_PIX_FMT_YUVA444P16LE
                        : AV_PIX_FMT_YUVA444P);
            engine_input_format =
                bits == 16
                    ? K7SENGINE_PIXEL_FORMAT_YUVA444P16
                    : K7SENGINE_PIXEL_FORMAT_YUVA444P8;
        } else if (bits == 16) {
            if (native_yuv && shift_x == 1 && shift_y == 1) {
                input_imgfmt =
                    pixfmt2imgfmt(AV_PIX_FMT_YUV420P16LE);
                engine_input_format =
                    K7SENGINE_PIXEL_FORMAT_YUV420P16;
            } else if (native_yuv &&
                       shift_x == 1 && shift_y == 0) {
                input_imgfmt =
                    pixfmt2imgfmt(AV_PIX_FMT_YUV422P16LE);
                engine_input_format =
                    K7SENGINE_PIXEL_FORMAT_YUV422P16;
            } else {
                input_imgfmt =
                    pixfmt2imgfmt(AV_PIX_FMT_YUV444P16LE);
                engine_input_format =
                    K7SENGINE_PIXEL_FORMAT_YUV444P16;
            }
        } else if (native_yuv &&
                   shift_x == 1 && shift_y == 1) {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_YUV420P);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_YUV420P8;
        } else if (native_yuv &&
                   shift_x == 1 && shift_y == 0) {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_YUV422P);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_YUV422P8;
        } else {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_YUV444P);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_YUV444P8;
        }
        p->input_component_bits = bits;
    } else if (efficient) {
        input_imgfmt =
            pixfmt2imgfmt(AV_PIX_FMT_GBRP);
        engine_input_format =
            K7SENGINE_PIXEL_FORMAT_GBRP8;
        p->input_component_bits = 8;
    } else if (high) {
        input_imgfmt = pixfmt2imgfmt(
            has_alpha ? AV_PIX_FMT_RGBA64LE : AV_PIX_FMT_GBRP16LE);
        engine_input_format =
            has_alpha
                ? K7SENGINE_PIXEL_FORMAT_RGBA64
                : K7SENGINE_PIXEL_FORMAT_GBRP16;
        p->input_component_bits = 16;
    } else {
        if (has_alpha) {
            input_imgfmt = IMGFMT_RGBA;
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_RGBA32;
            p->input_component_bits = 8;
        } else if (source_bits >= 11) {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_GBRP16LE);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_GBRP16;
            p->input_component_bits = 16;
        } else if (source_bits == 10) {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_GBRP10LE);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_GBRP10;
            p->input_component_bits = 10;
        } else {
            input_imgfmt =
                pixfmt2imgfmt(AV_PIX_FMT_GBRP);
            engine_input_format =
                K7SENGINE_PIXEL_FORMAT_GBRP8;
            p->input_component_bits = 8;
        }
    }
    if (!input_imgfmt) {
        MP_ERR(f, "Could not select a K7sEngine input format.\n");
        return false;
    }
    struct mp_autoconvert *selected =
        efficient || !has_alpha
            ? p->convert_opaque
            : p->convert_alpha;
    if (!selected) {
        MP_ERR(f, "K7sEngine converter is not initialized.\n");
        return false;
    }
    if (p->convert &&
        (p->input_imgfmt != input_imgfmt ||
         p->engine_input_format != engine_input_format)) {
        MP_ERR(f, "Source pixel format or alpha changed in the K7sEngine chain.\n");
        return false;
    }
    p->convert = selected;
    p->input_imgfmt = input_imgfmt;
    p->engine_input_format = engine_input_format;
    return true;
}

static bool configure_converters(
    struct mp_filter *f, struct mp_image *source)
{
    struct priv *p = f->priv;
    const bool high_quality =
        p->quality == K7SENGINE_QUALITY_HIGH;
    const bool efficient =
        p->quality == K7SENGINE_QUALITY_EFFICIENT;
    const int source_bits =
        source->params.repr.bits.color_depth
            ? source->params.repr.bits.color_depth
            : (source->params.repr.bits.sample_depth
                   ? source->params.repr.bits.sample_depth
                   : 8);
    if (p->model.output_channels == 1) {
        const bool native_yuv =
            (source->fmt.flags & MP_IMGFLAG_YUV_P) &&
            !(source->fmt.flags & MP_IMGFLAG_GRAY) &&
            source->fmt.num_planes >= 3;
        const int shift_x =
            native_yuv ? source->fmt.chroma_xs : 0;
        const int shift_y =
            native_yuv ? source->fmt.chroma_ys : 0;
        const bool keep_alpha =
            (source->params.repr.alpha != PL_ALPHA_NONE ||
             (source->fmt.flags & MP_IMGFLAG_ALPHA)) &&
            !efficient;
        int imgfmt = 0;
        if (keep_alpha) {
            imgfmt = pixfmt2imgfmt(
                high_quality
                    ? AV_PIX_FMT_YUVA444P16LE
                    : AV_PIX_FMT_YUVA444P);
        } else if (high_quality) {
            imgfmt = pixfmt2imgfmt(
                native_yuv && shift_x == 1 && shift_y == 1
                    ? AV_PIX_FMT_YUV420P16LE
                    : native_yuv && shift_x == 1 &&
                              shift_y == 0
                    ? AV_PIX_FMT_YUV422P16LE
                    : AV_PIX_FMT_YUV444P16LE);
        } else {
            imgfmt = pixfmt2imgfmt(
                native_yuv && shift_x == 1 && shift_y == 1
                    ? AV_PIX_FMT_YUV420P
                    : native_yuv && shift_x == 1 &&
                              shift_y == 0
                    ? AV_PIX_FMT_YUV422P
                    : AV_PIX_FMT_YUV444P);
        }
        mp_autoconvert_add_imgfmt(
            keep_alpha ? p->convert_alpha : p->convert_opaque,
            imgfmt, 0);
    } else {
        mp_autoconvert_add_imgfmt(
            p->convert_opaque,
            efficient
                ? pixfmt2imgfmt(AV_PIX_FMT_GBRP)
                : high_quality || source_bits > 10
                ? pixfmt2imgfmt(AV_PIX_FMT_GBRP16LE)
                : pixfmt2imgfmt(
                      source_bits == 10
                          ? AV_PIX_FMT_GBRP10LE
                          : AV_PIX_FMT_GBRP),
            0);
        mp_autoconvert_add_imgfmt(
            p->convert_alpha,
            high_quality ? IMGFMT_RGBA64 : IMGFMT_RGBA,
            0);
    }
    return true;
}

static void copy_output_attributes(
    struct mp_image *output,
    struct mp_image *reference)
{
    const struct pl_color_repr output_repr = output->params.repr;
    mp_image_copy_attributes(output, reference);
    output->params.repr.bits = output_repr.bits;
    output->params.repr.alpha = output_repr.alpha;

    const double scale_x =
        (double)output->w / reference->w;
    const double scale_y =
        (double)output->h / reference->h;
    output->params.crop.x0 = lrint(scale_x * reference->params.crop.x0);
    output->params.crop.x1 = lrint(scale_x * reference->params.crop.x1);
    output->params.crop.y0 = lrint(scale_y * reference->params.crop.y0);
    output->params.crop.y1 = lrint(scale_y * reference->params.crop.y1);
}

struct processed_output_desc {
    int imgfmt;
    int plane_count;
    int component_bytes;
    int packed_bytes;
    int chroma_shift_x;
    int chroma_shift_y;
};

static bool get_processed_output_desc(
    int pixel_format, struct processed_output_desc *desc)
{
    *desc = (struct processed_output_desc){0};
    switch (pixel_format) {
    case K7SENGINE_PIXEL_FORMAT_RGB24:
        desc->imgfmt = IMGFMT_RGB24;
        desc->plane_count = 1;
        desc->packed_bytes = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGBA32:
        desc->imgfmt = IMGFMT_RGBA;
        desc->plane_count = 1;
        desc->packed_bytes = 4;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGB48:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_RGB48LE);
        desc->plane_count = 1;
        desc->packed_bytes = 6;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGBA64:
        desc->imgfmt = IMGFMT_RGBA64;
        desc->plane_count = 1;
        desc->packed_bytes = 8;
        return true;
    case K7SENGINE_PIXEL_FORMAT_GBRP8:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP);
        desc->component_bytes = 1;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_GBRP10:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP10LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_GBRP16:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP16LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV420P8:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV420P);
        desc->component_bytes = 1;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        desc->chroma_shift_y = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P8:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV422P);
        desc->component_bytes = 1;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV444P8:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV444P);
        desc->component_bytes = 1;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV420P10:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV420P10LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        desc->chroma_shift_y = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P10:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV422P10LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV444P10:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV444P10LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV420P16:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV420P16LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        desc->chroma_shift_y = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P16:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV422P16LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        desc->chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV444P16:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV444P16LE);
        desc->component_bytes = 2;
        desc->plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUVA444P8:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUVA444P);
        desc->component_bytes = 1;
        desc->plane_count = 4;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUVA444P16:
        desc->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUVA444P16LE);
        desc->component_bytes = 2;
        desc->plane_count = 4;
        return true;
    default:
        return false;
    }
}

static struct mp_image *convert_output(
    struct mp_filter *f,
    const K7sEngine_ProcessedImage *source,
    struct mp_image *reference)
{
    int imgfmt = 0;
    int plane_count = 1;
    uint32_t bytes_per_pixel = 0;
    switch (source->pixel_format) {
    case K7SENGINE_PIXEL_FORMAT_RGB24:
        imgfmt = IMGFMT_RGB24;
        bytes_per_pixel = 3;
        break;
    case K7SENGINE_PIXEL_FORMAT_RGBA32:
        imgfmt = IMGFMT_RGBA;
        bytes_per_pixel = 4;
        break;
    case K7SENGINE_PIXEL_FORMAT_YUVA444P8:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUVA444P);
        plane_count = 4;
        bytes_per_pixel = 1;
        break;
    case K7SENGINE_PIXEL_FORMAT_RGBA64:
        imgfmt = IMGFMT_RGBA64;
        bytes_per_pixel = 8;
        break;
    case K7SENGINE_PIXEL_FORMAT_RGB48:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_RGB48LE);
        bytes_per_pixel = 6;
        break;
    case K7SENGINE_PIXEL_FORMAT_GBRP8:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP);
        plane_count = 3;
        bytes_per_pixel = 1;
        break;
    case K7SENGINE_PIXEL_FORMAT_GBRP10:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP10LE);
        plane_count = 3;
        bytes_per_pixel = 2;
        break;
    case K7SENGINE_PIXEL_FORMAT_GBRP16:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_GBRP16LE);
        plane_count = 3;
        bytes_per_pixel = 2;
        break;
    case K7SENGINE_PIXEL_FORMAT_YUV444P8:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV444P);
        plane_count = 3;
        bytes_per_pixel = 1;
        break;
    case K7SENGINE_PIXEL_FORMAT_YUV444P16:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUV444P16LE);
        plane_count = 3;
        bytes_per_pixel = 2;
        break;
    case K7SENGINE_PIXEL_FORMAT_YUVA444P16:
        imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUVA444P16LE);
        plane_count = 4;
        bytes_per_pixel = 2;
        break;
    default:
        MP_ERR(f, "K7sEngine returned an unsupported output format.\n");
        return NULL;
    }

    const size_t row_size = (size_t)source->width * bytes_per_pixel;
    if (!source->width || !source->height ||
        source->width > INT_MAX || source->height > INT_MAX ||
        !source->allocation || !imgfmt || row_size > INT32_MAX)
    {
        MP_ERR(f, "K7sEngine returned an invalid image.\n");
        return NULL;
    }

    struct mp_image *output = mp_image_alloc(
        imgfmt, source->width, source->height);
    if (!output) {
        MP_ERR(f, "Could not allocate K7sEngine output image.\n");
        return NULL;
    }
    copy_output_attributes(output, reference);

    for (int plane = 0; plane < plane_count; plane++) {
        if (!source->planes[plane] || !output->planes[plane] ||
            source->strides[plane] < (int32_t)row_size)
        {
            talloc_free(output);
            MP_ERR(f, "K7sEngine returned invalid output plane %d.\n",
                   plane);
            return NULL;
        }
        for (uint32_t y = 0; y < source->height; y++) {
            memcpy(output->planes[plane] +
                       (size_t)y * output->stride[plane],
                   source->planes[plane] +
                       (size_t)y * source->strides[plane],
                   row_size);
        }
    }
    return output;
}

static void free_adopted_job(void *opaque)
{
    talloc_free(opaque);
}

static struct mp_image *adopt_processed_output(
    struct mp_filter *f,
    const K7sEngine_ProcessedImage *source,
    struct mp_image *reference,
    struct k7e_job *job)
{
    struct processed_output_desc desc;
    if (!get_processed_output_desc(source->pixel_format, &desc) ||
        !desc.imgfmt || !source->width || !source->height ||
        source->width > INT_MAX || source->height > INT_MAX ||
        !source->allocation)
    {
        MP_ERR(f, "K7sEngine returned an invalid image.\n");
        return NULL;
    }

    struct mp_image wrapper = {0};
    mp_image_setfmt(&wrapper, desc.imgfmt);
    mp_image_set_size(&wrapper, source->width, source->height);
    for (int plane = 0; plane < desc.plane_count; plane++) {
        const int shift_x =
            desc.packed_bytes || plane == 0 ? 0 : desc.chroma_shift_x;
        const uint32_t plane_width =
            (source->width + (1u << shift_x) - 1) >> shift_x;
        const size_t row_size =
            (size_t)plane_width *
            (desc.packed_bytes
                 ? desc.packed_bytes
                 : desc.component_bytes);
        if (!source->planes[plane] || row_size > INT32_MAX ||
            source->strides[plane] < (int32_t)row_size)
        {
            MP_ERR(f,
                   "K7sEngine returned invalid output plane %d.\n",
                   plane);
            return NULL;
        }
        wrapper.planes[plane] = source->planes[plane];
        wrapper.stride[plane] = source->strides[plane];
    }
    struct mp_image *output =
        mp_image_new_custom_ref(&wrapper, job, free_adopted_job);
    if (!output) {
        MP_ERR(f, "Could not reference K7sEngine output image.\n");
        return NULL;
    }
    copy_output_attributes(output, reference);
    for (int n = 0; n < job->frame_count; n++)
        mp_image_unrefp(&job->frames[n]);
    return output;
}

static void k7e_job_destructor(void *ptr)
{
    struct k7e_job *job = ptr;
    if (job->frames) {
        for (int n = 0; n < job->frame_count; n++)
            mp_image_unrefp(&job->frames[n]);
    }
    if (job->free_image)
        job->free_image(&job->image);
    close_library(job->library_ref);
}

static bool get_engine_frame_layout(
    int pixel_format, int *plane_count, uint32_t *sample_bytes,
    int *chroma_shift_x)
{
    *chroma_shift_x = 0;
    switch (pixel_format) {
    case K7SENGINE_PIXEL_FORMAT_YUV420P8:
        *sample_bytes = 1;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P8:
        *sample_bytes = 1;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_GBRP8:
    case K7SENGINE_PIXEL_FORMAT_YUVA444P8:
    case K7SENGINE_PIXEL_FORMAT_YUV444P8:
        *sample_bytes = 1;
        *plane_count =
            pixel_format == K7SENGINE_PIXEL_FORMAT_YUVA444P8
                ? 4
                : 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV420P10:
        *sample_bytes = 2;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P10:
        *sample_bytes = 2;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV420P16:
        *sample_bytes = 2;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUV422P16:
        *sample_bytes = 2;
        *plane_count = 3;
        *chroma_shift_x = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_GBRP10:
    case K7SENGINE_PIXEL_FORMAT_GBRP16:
    case K7SENGINE_PIXEL_FORMAT_YUV444P10:
    case K7SENGINE_PIXEL_FORMAT_YUV444P16:
        *sample_bytes = 2;
        *plane_count = 3;
        return true;
    case K7SENGINE_PIXEL_FORMAT_YUVA444P16:
        *sample_bytes = 2;
        *plane_count = 4;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGB24:
        *sample_bytes = 3;
        *plane_count = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGB48:
        *sample_bytes = 6;
        *plane_count = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGBA64:
        *sample_bytes = 8;
        *plane_count = 1;
        return true;
    case K7SENGINE_PIXEL_FORMAT_RGBA32:
    case K7SENGINE_PIXEL_FORMAT_YUVA32:
        *sample_bytes = 4;
        *plane_count = 1;
        return true;
    default:
        return false;
    }
}

static bool build_job_inputs(struct mp_filter *f, struct k7e_job *job)
{
    struct priv *p = f->priv;
    for (int n = 0; n < p->model.temporal_frames; n++) {
        const int64_t absolute_index =
            clamp_index(p, p->next_output + n - p->radius);
        struct mp_image *image =
            p->frames[absolute_index - p->base_index];
        job->frames[n] = mp_image_new_ref(image);
        image = job->frames[n];
        if (!image) {
            MP_ERR(f, "Could not reference a K7sEngine input frame.\n");
            return false;
        }
        int plane_count = 0;
        uint32_t sample_bytes = 0;
        int chroma_shift_x = 0;
        if (!get_engine_frame_layout(
                p->engine_input_format,
                &plane_count, &sample_bytes,
                &chroma_shift_x)) {
            MP_ERR(f, "K7sEngine selected an unsupported input layout.\n");
            return false;
        }
        if (image->imgfmt != p->input_imgfmt ||
            image->num_planes < plane_count)
        {
            MP_ERR(f, "K7sEngine received an unsupported input frame.\n");
            return false;
        }
        job->inputs[n] = (K7sEngine_Frame){
            .struct_size = sizeof(K7sEngine_Frame),
            .pixel_format = p->engine_input_format,
            .width = image->w,
            .height = image->h,
        };
        for (int plane = 0; plane < plane_count; plane++) {
            const int shift_x =
                plane == 0 ? 0 : chroma_shift_x;
            const uint32_t plane_width =
                (image->w + (1u << shift_x) - 1) >>
                shift_x;
            const size_t row_size =
                (size_t)plane_width * sample_bytes;
            if (!image->planes[plane] || image->stride[plane] < 0 ||
                row_size > INT32_MAX ||
                (size_t)image->stride[plane] < row_size)
            {
                MP_ERR(f,
                       "K7sEngine received invalid input plane %d "
                       "(format=%s w=%d stride=%d required=%zu).\n",
                       plane, mp_imgfmt_to_name(image->imgfmt),
                       image->w, image->stride[plane], row_size);
                return false;
            }
            job->inputs[n].planes[plane] = image->planes[plane];
            job->inputs[n].strides[plane] = image->stride[plane];
        }
        job->inputs[n].color_range =
            image->params.repr.levels == PL_COLOR_LEVELS_LIMITED
                ? K7SENGINE_COLOR_RANGE_LIMITED
                : K7SENGINE_COLOR_RANGE_FULL;
        job->inputs[n].frame_id =
            ((p->input_generation & UINT32_MAX) << 32) |
            (uint32_t)absolute_index;
        switch (image->params.chroma_location) {
        case PL_CHROMA_LEFT:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_LEFT;
            break;
        case PL_CHROMA_CENTER:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_CENTER;
            break;
        case PL_CHROMA_TOP_LEFT:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_TOP_LEFT;
            break;
        case PL_CHROMA_TOP_CENTER:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_TOP_CENTER;
            break;
        case PL_CHROMA_BOTTOM_LEFT:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_BOTTOM_LEFT;
            break;
        case PL_CHROMA_BOTTOM_CENTER:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_BOTTOM_CENTER;
            break;
        default:
            job->inputs[n].chroma_location =
                K7SENGINE_CHROMA_UNKNOWN;
            break;
        }
    }
    return true;
}

static void configure_output_options(
    struct priv *p, struct k7e_job *job)
{
    const bool input_has_alpha =
        p->engine_input_format == K7SENGINE_PIXEL_FORMAT_RGBA32 ||
        p->engine_input_format == K7SENGINE_PIXEL_FORMAT_RGBA64 ||
        p->engine_input_format == K7SENGINE_PIXEL_FORMAT_YUVA444P8 ||
        p->engine_input_format == K7SENGINE_PIXEL_FORMAT_YUVA444P16 ||
        p->engine_input_format == K7SENGINE_PIXEL_FORMAT_YUVA32;

    if (p->opts->output_format) {
        p->output_engine_format = p->opts->output_format;
    } else if (p->quality == K7SENGINE_QUALITY_EFFICIENT) {
        p->output_engine_format =
            p->model.output_channels == 1
                ? K7SENGINE_PIXEL_FORMAT_YUV444P8
                : K7SENGINE_PIXEL_FORMAT_GBRP8;
    } else if (p->quality == K7SENGINE_QUALITY_HIGH) {
        if (p->model.output_channels == 1) {
            p->output_engine_format =
                input_has_alpha
                    ? K7SENGINE_PIXEL_FORMAT_YUVA444P16
                    : K7SENGINE_PIXEL_FORMAT_YUV444P16;
        } else {
            p->output_engine_format =
                input_has_alpha
                    ? K7SENGINE_PIXEL_FORMAT_RGBA64
                    : K7SENGINE_PIXEL_FORMAT_GBRP16;
        }
    } else if (p->model.output_channels == 1) {
        p->output_engine_format =
            input_has_alpha
                ? K7SENGINE_PIXEL_FORMAT_YUVA444P8
                : K7SENGINE_PIXEL_FORMAT_YUV444P8;
    } else if (p->input_component_bits == 10) {
        p->output_engine_format =
            input_has_alpha
                ? K7SENGINE_PIXEL_FORMAT_RGBA32
                : K7SENGINE_PIXEL_FORMAT_GBRP10;
    } else if (p->input_component_bits == 16) {
        p->output_engine_format =
            input_has_alpha
                ? K7SENGINE_PIXEL_FORMAT_RGBA64
                : K7SENGINE_PIXEL_FORMAT_GBRP16;
    } else {
        p->output_engine_format =
            input_has_alpha
                ? K7SENGINE_PIXEL_FORMAT_RGBA32
                : K7SENGINE_PIXEL_FORMAT_RGB24;
    }

    job->options = (K7sEngine_OutputOptions){
        .struct_size = sizeof(K7sEngine_OutputOptions),
        .pixel_format = p->output_engine_format,
        .quality_mode = p->quality,
        .color_range =
            job->frames[p->radius]->params.repr.levels ==
                    PL_COLOR_LEVELS_LIMITED
                ? K7SENGINE_COLOR_RANGE_LIMITED
                : K7SENGINE_COLOR_RANGE_FULL,
    };
}

static struct k7e_job *create_job(
    struct mp_filter *f, int stream_index)
{
    struct priv *p = f->priv;
    struct k7e_job *job = talloc_zero(NULL, struct k7e_job);
    if (!job)
        return NULL;
    talloc_set_destructor(job, k7e_job_destructor);
    job->owner = p;
    job->free_image = p->api.free_image;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            (LPCWSTR)(uintptr_t)p->api.process,
            (HMODULE *)&job->library_ref))
    {
        talloc_free(job);
        return NULL;
    }
    job->stream_index = stream_index;
    job->session = p->sessions[stream_index];
    job->frame_count = p->model.temporal_frames;
    job->frames =
        talloc_zero_array(job, struct mp_image *, job->frame_count);
    job->inputs =
        talloc_zero_array(job, K7sEngine_Frame, job->frame_count);
    if (!job->frames || !job->inputs) {
        talloc_free(job);
        return NULL;
    }
    job->image.struct_size = sizeof(job->image);
    if (!build_job_inputs(f, job)) {
        talloc_free(job);
        return NULL;
    }
    configure_output_options(p, job);
    return job;
}

static void process_job(void *opaque)
{
    struct k7e_job *job = opaque;
    struct priv *p = job->owner;
    struct mp_filter *filter = job->filter;
    job->result = p->api.process(
        job->session, job->inputs, job->frame_count,
        &job->options, &job->image);
    if (job->result != K7SENGINE_OK)
        job->error = talloc_strdup(job, engine_error(p));

    mp_mutex_lock(&p->job_lock);
    job->completed = true;
    p->active_jobs -= 1;
    p->stream_busy[job->stream_index] = false;
    mp_cond_signal(&p->job_done);
    mp_mutex_unlock(&p->job_lock);
    mp_filter_wakeup(filter);
}

static void remove_old_frames(struct priv *p)
{
    const int64_t keep_from = MPMAX(
        p->base_index, p->next_output - p->radius);
    while (p->num_frames && p->base_index < keep_from) {
        mp_image_unrefp(&p->frames[0]);
        MP_TARRAY_REMOVE_AT(p->frames, p->num_frames, 0);
        p->base_index += 1;
    }
}

static bool schedule_jobs(struct mp_filter *f)
{
    struct priv *p = f->priv;
    const int max_pending = p->opts->streams + 1;
    while (p->num_pending < max_pending && can_output(p)) {
        int stream_index = -1;
        mp_mutex_lock(&p->job_lock);
        for (int n = 0; n < p->num_sessions; n++) {
            if (!p->stream_busy[n]) {
                stream_index = n;
                p->stream_busy[n] = true;
                p->active_jobs += 1;
                break;
            }
        }
        mp_mutex_unlock(&p->job_lock);
        if (stream_index < 0)
            break;

        struct k7e_job *job = create_job(f, stream_index);
        if (!job) {
            mp_mutex_lock(&p->job_lock);
            p->stream_busy[stream_index] = false;
            p->active_jobs -= 1;
            mp_mutex_unlock(&p->job_lock);
            MP_ERR(f, "Could not prepare a K7sEngine inference job.\n");
            return false;
        }
        job->filter = f;
        MP_TARRAY_APPEND(p, p->pending, p->num_pending, job);

        if (!mp_thread_pool_queue(p->thread_pool, process_job, job)) {
            mp_mutex_lock(&p->job_lock);
            p->stream_busy[stream_index] = false;
            p->active_jobs -= 1;
            mp_mutex_unlock(&p->job_lock);
            MP_TARRAY_REMOVE_AT(p->pending, p->num_pending,
                                p->num_pending - 1);
            talloc_free(job);
            MP_ERR(f, "Could not queue a K7sEngine inference job.\n");
            return false;
        }
        p->next_output += 1;
        remove_old_frames(p);
    }
    return true;
}

static bool write_completed_job(struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (!p->num_pending)
        return false;

    struct k7e_job *job = p->pending[0];
    mp_mutex_lock(&p->job_lock);
    const bool completed = job->completed;
    mp_mutex_unlock(&p->job_lock);
    if (!completed)
        return false;
    MP_TARRAY_REMOVE_AT(p->pending, p->num_pending, 0);

    if (job->result != K7SENGINE_OK) {
        MP_ERR(f, "K7sEngine inference failed: %s\n",
               job->error ? job->error : "unknown K7sEngine error");
        talloc_free(job);
        mp_filter_internal_mark_failed(f);
        return true;
    }

    struct mp_image *output = NULL;
    struct processed_output_desc output_desc;
    const bool adopted = get_processed_output_desc(
        job->image.pixel_format, &output_desc);
    if (adopted) {
        output = adopt_processed_output(
            f, &job->image, job->frames[p->radius], job);
        if (!output)
            talloc_free(job);
    } else {
        output =
            convert_output(f, &job->image, job->frames[p->radius]);
        talloc_free(job);
    }
    if (!output) {
        mp_filter_internal_mark_failed(f);
        return true;
    }
    mp_pin_in_write(f->ppins[1],
                    MAKE_FRAME(MP_FRAME_VIDEO, output));
    return true;
}

static void clear_jobs(struct priv *p)
{
    mp_mutex_lock(&p->job_lock);
    while (p->active_jobs)
        mp_cond_wait(&p->job_done, &p->job_lock);
    mp_mutex_unlock(&p->job_lock);
    for (int n = 0; n < p->num_pending; n++)
        talloc_free(p->pending[n]);
    p->num_pending = 0;
}

static bool initialize_engine_resources(struct mp_filter *f);

static void passthrough_frame(struct mp_filter *f)
{
    if (!mp_pin_can_transfer_data(f->ppins[1], f->ppins[0]))
        return;
    struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
    mp_pin_in_write(f->ppins[1], frame);
}

static bool decide_passthrough_from_first_frame(
    struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (!mp_pin_can_transfer_data(f->ppins[1], f->ppins[0]))
        return false;

    struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
    if (frame.type != MP_FRAME_VIDEO) {
        mp_pin_in_write(f->ppins[1], frame);
        return true;
    }

    struct mp_image *source = frame.data;
    const uint64_t area =
        source->w > 0 && source->h > 0
            ? (uint64_t)source->w * (uint64_t)source->h
            : 0;
    p->resolution_decided = true;
    if (p->skip_res_pixels &&
        area > p->skip_res_pixels)
    {
        p->passthrough = true;
        MP_INFO(
            f,
            "K7sEngine bypassed: first frame %dx%d (%" PRIu64
            " pixels) exceeds skip-res=%" PRIu64 ".\n",
            source->w, source->h, area, p->skip_res_pixels);
        mp_pin_in_write(f->ppins[1], frame);
        return true;
    }

    mp_pin_out_unread(f->ppins[0], frame);
    return false;
}

static void k7e_process(struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (p->passthrough) {
        passthrough_frame(f);
        return;
    }
    if (!p->resolution_decided &&
        decide_passthrough_from_first_frame(f))
    {
        return;
    }

    bool output_needed =
        mp_pin_in_needs_data(f->ppins[1]);
    bool output_written = false;

    if (output_needed && write_completed_job(f)) {
        output_written = true;
        output_needed = false;
    }
    if (!schedule_jobs(f)) {
        mp_filter_internal_mark_failed(f);
        return;
    }
    if (output_needed && write_completed_job(f))
        return;

    if (p->eof) {
        if (!output_written && output_needed && !p->num_pending) {
            clear_frames(p);
            mp_pin_in_write(
                f->ppins[1], MAKE_FRAME(MP_FRAME_EOF, NULL));
        }
        return;
    }
    const int max_pending = p->opts->streams + 1;
    const int buffered_input_limit =
        p->model.temporal_frames + p->opts->streams - 1;
    if (p->num_pending >= max_pending &&
        p->num_frames >= buffered_input_limit)
        return;
    mp_mutex_lock(&p->job_lock);
    const bool all_streams_busy =
        p->active_jobs >= p->opts->streams;
    mp_mutex_unlock(&p->job_lock);
    if (all_streams_busy)
        return;

    if (!p->convert) {
        if (!mp_pin_out_request_data(f->ppins[0]))
            return;
        struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
        if (frame.type == MP_FRAME_VIDEO) {
            struct mp_image *source = frame.data;
            if (!initialize_engine_resources(f)) {
                mp_frame_unref(&frame);
                mp_filter_internal_mark_failed(f);
                return;
            }
            resolve_quality(p, source);
            if (!p->num_sessions &&
                (!create_session(f, source->w, source->h) ||
                 !configure_converters(f, source)))
            {
                mp_frame_unref(&frame);
                mp_filter_internal_mark_failed(f);
                return;
            }
            if (!configure_input_format(f, frame.data)) {
                mp_frame_unref(&frame);
                mp_filter_internal_mark_failed(f);
                return;
            }
        } else if (frame.type == MP_FRAME_EOF) {
            mp_pin_in_write(
                f->ppins[1], MAKE_FRAME(MP_FRAME_EOF, NULL));
            return;
        } else {
            MP_ERR(f, "K7sEngine received frame type %d.\n", frame.type);
            mp_frame_unref(&frame);
            mp_filter_internal_mark_failed(f);
            return;
        }
        mp_pin_out_unread(f->ppins[0], frame);
    }
    if (mp_pin_can_transfer_data(
            p->convert->f->pins[0], f->ppins[0])) {
        struct mp_frame frame = mp_pin_out_read(f->ppins[0]);
        mp_pin_in_write(p->convert->f->pins[0], frame);
    }

    if (!mp_pin_out_request_data(p->convert->f->pins[1]))
        return;

    struct mp_frame frame = mp_pin_out_read(p->convert->f->pins[1]);
    if (frame.type == MP_FRAME_EOF) {
        p->eof = true;
        if (!schedule_jobs(f)) {
            mp_filter_internal_mark_failed(f);
            return;
        }
        if (!output_written &&
            output_needed && write_completed_job(f))
            return;
        if (!output_written && output_needed && !p->num_pending) {
            clear_frames(p);
            mp_pin_in_write(
                f->ppins[1], MAKE_FRAME(MP_FRAME_EOF, NULL));
        }
        return;
    }
    if (frame.type != MP_FRAME_VIDEO) {
        MP_ERR(f, "K7sEngine received frame type %d.\n", frame.type);
        mp_frame_unref(&frame);
        mp_filter_internal_mark_failed(f);
        return;
    }

    struct mp_image *image = frame.data;
    if (p->num_frames &&
        (image->w != p->frames[0]->w || image->h != p->frames[0]->h))
    {
        MP_ERR(f, "Input dimensions changed inside the K7sEngine temporal window.\n");
        mp_frame_unref(&frame);
        mp_filter_internal_mark_failed(f);
        return;
    }
    MP_TARRAY_APPEND(p, p->frames, p->num_frames, image);
    if (!schedule_jobs(f)) {
        mp_filter_internal_mark_failed(f);
        return;
    }
    if (output_needed && write_completed_job(f))
        return;
    mp_mutex_lock(&p->job_lock);
    const bool stream_available =
        p->active_jobs < p->opts->streams;
    mp_mutex_unlock(&p->job_lock);
    if (stream_available &&
        (p->num_pending < max_pending ||
         p->num_frames < buffered_input_limit))
        mp_pin_out_request_data(p->convert->f->pins[1]);
}

static void k7e_reset(struct mp_filter *f)
{
    struct priv *p = f->priv;
    clear_jobs(p);
    clear_frames(p);
    p->input_generation += 1;
    if (!p->input_generation)
        p->input_generation = 1;
    p->resolution_decided = false;
    p->passthrough = false;
    p->dovi_warning_logged = false;
    p->eof = false;
}

static void k7e_destroy(struct mp_filter *f)
{
    struct priv *p = f->priv;
    clear_jobs(p);
    TA_FREEP(&p->thread_pool);
    clear_frames(p);
    if (p->api.destroy) {
        for (int n = 0; n < p->num_sessions; n++)
            p->api.destroy(p->sessions[n]);
    }
    close_library(p->library_handle);
    mp_cond_destroy(&p->job_done);
    mp_mutex_destroy(&p->job_lock);
    mp_filter_free_children(f);
}

static bool parse_skip_res(
    const char *value, uint64_t *pixels)
{
    if (!value || !value[0])
        return false;

    const char *first_text = value;
    while (isspace((unsigned char)*first_text))
        first_text += 1;
    if (!isdigit((unsigned char)*first_text))
        return false;
    char *first_end = NULL;
    errno = 0;
    const uint64_t first =
        strtoull(first_text, &first_end, 10);
    if (errno || first_end == value || first == 0)
        return false;

    while (isspace((unsigned char)*first_end))
        first_end += 1;
    if (!*first_end) {
        *pixels = first;
        return true;
    }

    const char separator = *first_end;
    if (separator != 'x' &&
        separator != 'X' &&
        separator != '*')
    {
        return false;
    }

    const char *second_text = first_end + 1;
    while (isspace((unsigned char)*second_text))
        second_text += 1;
    if (!isdigit((unsigned char)*second_text))
        return false;
    char *second_end = NULL;
    errno = 0;
    const uint64_t second =
        strtoull(second_text, &second_end, 10);
    if (errno || second_end == second_text || second == 0)
        return false;
    while (isspace((unsigned char)*second_end))
        second_end += 1;
    if (*second_end ||
        first > UINT64_MAX / second)
    {
        return false;
    }

    *pixels = first * second;
    return true;
}

static const struct mp_filter_info k7e_filter = {
    .name = "k7e",
    .process = k7e_process,
    .reset = k7e_reset,
    .destroy = k7e_destroy,
    .priv_size = sizeof(struct priv),
};

static bool initialize_engine_resources(struct mp_filter *f)
{
    struct priv *p = f->priv;
    if (p->engine_initialized)
        return true;
    if (!load_engine(f))
        return false;
    p->thread_pool = mp_thread_pool_create(
        f, p->opts->streams, p->opts->streams, p->opts->streams);
    if (!p->thread_pool) {
        MP_FATAL(f, "Could not create K7sEngine worker threads.\n");
        return false;
    }
    MP_INFO(f, "K7sEngine using %d concurrent inference stream%s.\n",
            p->opts->streams, p->opts->streams == 1 ? "" : "s");
    const bool explicit_high_output =
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_GBRP10 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_GBRP16 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV420P10 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV422P10 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV444P10 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV420P16 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV422P16 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUV444P16 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_RGBA64 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_RGB48 ||
        p->opts->output_format == K7SENGINE_PIXEL_FORMAT_YUVA444P16;
    const bool high_quality =
        p->opts->quality == K7SENGINE_QUALITY_HIGH ||
        (explicit_high_output &&
         p->opts->quality != K7SENGINE_QUALITY_EFFICIENT);
    p->quality =
        high_quality
            ? K7SENGINE_QUALITY_HIGH
            : (p->opts->quality == K7SENGINE_QUALITY_EFFICIENT
                   ? K7SENGINE_QUALITY_EFFICIENT
                   : (p->opts->quality == K7SENGINE_QUALITY_AUTO
                          ? K7SENGINE_QUALITY_AUTO
                          : K7SENGINE_QUALITY_STANDARD));
    p->convert_opaque = mp_autoconvert_create(f);
    p->convert_alpha = mp_autoconvert_create(f);
    if (!p->convert_opaque || !p->convert_alpha)
        return false;
    p->engine_initialized = true;
    return true;
}

static struct mp_filter *k7e_create(struct mp_filter *parent, void *options)
{
    struct mp_filter *f = mp_filter_create(parent, &k7e_filter);
    if (!f) {
        talloc_free(options);
        return NULL;
    }

    struct priv *p = f->priv;
    p->opts = talloc_steal(p, options);
    p->input_generation = 1;
    mp_mutex_init(&p->job_lock);
    mp_cond_init(&p->job_done);
    if (!p->opts->model || !p->opts->model[0]) {
        MP_FATAL(f, "The 'model' parameter is required.\n");
        goto error;
    }
    if (p->opts->skip_res && p->opts->skip_res[0] &&
        !parse_skip_res(
            p->opts->skip_res, &p->skip_res_pixels))
    {
        MP_FATAL(
            f,
            "Invalid skip-res '%s'; expected WIDTHxHEIGHT or pixel count.\n",
            p->opts->skip_res);
        goto error;
    }

    mp_filter_add_pin(f, MP_PIN_IN, "in");
    mp_filter_add_pin(f, MP_PIN_OUT, "out");
    return f;

error:
    talloc_free(f);
    return NULL;
}

#define OPT_BASE_STRUCT struct vf_k7e_opts
static const struct m_opt_choice_alternatives backend_names[] = {
    {"dml", K7SENGINE_BACKEND_DML},
    {"cuda", K7SENGINE_BACKEND_CUDA},
    {"trt", K7SENGINE_BACKEND_TENSORRT},
    {0}
};

static const struct m_opt_choice_alternatives output_format_names[] = {
    {"auto", 0},
    {"rgb24", K7SENGINE_PIXEL_FORMAT_RGB24},
    {"rgb48", K7SENGINE_PIXEL_FORMAT_RGB48},
    {"gbrp", K7SENGINE_PIXEL_FORMAT_GBRP8},
    {"gbrp8", K7SENGINE_PIXEL_FORMAT_GBRP8},
    {"gbrp10", K7SENGINE_PIXEL_FORMAT_GBRP10},
    {"gbrp16", K7SENGINE_PIXEL_FORMAT_GBRP16},
    {"rgba", K7SENGINE_PIXEL_FORMAT_RGBA32},
    {"rgba32", K7SENGINE_PIXEL_FORMAT_RGBA32},
    {"yuva", K7SENGINE_PIXEL_FORMAT_YUVA444P8},
    {"yuva444p", K7SENGINE_PIXEL_FORMAT_YUVA444P8},
    {"yuv420p", K7SENGINE_PIXEL_FORMAT_YUV420P8},
    {"yuv420p8", K7SENGINE_PIXEL_FORMAT_YUV420P8},
    {"yuv422p", K7SENGINE_PIXEL_FORMAT_YUV422P8},
    {"yuv422p8", K7SENGINE_PIXEL_FORMAT_YUV422P8},
    {"yuv444p", K7SENGINE_PIXEL_FORMAT_YUV444P8},
    {"yuv444p8", K7SENGINE_PIXEL_FORMAT_YUV444P8},
    {"yuv420p10", K7SENGINE_PIXEL_FORMAT_YUV420P10},
    {"yuv422p10", K7SENGINE_PIXEL_FORMAT_YUV422P10},
    {"yuv444p10", K7SENGINE_PIXEL_FORMAT_YUV444P10},
    {"rgba64", K7SENGINE_PIXEL_FORMAT_RGBA64},
    {"yuv420p16", K7SENGINE_PIXEL_FORMAT_YUV420P16},
    {"yuv422p16", K7SENGINE_PIXEL_FORMAT_YUV422P16},
    {"yuv444p16", K7SENGINE_PIXEL_FORMAT_YUV444P16},
    {"yuva444p16", K7SENGINE_PIXEL_FORMAT_YUVA444P16},
    {0}
};

static const struct m_opt_choice_alternatives quality_names[] = {
    {"auto", K7SENGINE_QUALITY_AUTO},
    {"standard", K7SENGINE_QUALITY_STANDARD},
    {"high", K7SENGINE_QUALITY_HIGH},
    {"efficient", K7SENGINE_QUALITY_EFFICIENT},
    {0}
};

static const m_option_t k7e_opts_fields[] = {
    {"model", OPT_STRING(model), .flags = M_OPT_FILE},
    {"library", OPT_STRING(library), .flags = M_OPT_FILE},
    {"runtime", OPT_STRING(runtime), .flags = M_OPT_FILE},
    {"backend", OPT_CHOICE_C(backend, backend_names)},
    {"device", OPT_INT(device), M_RANGE(0, 31)},
    {"threads", OPT_INT(threads), M_RANGE(1, 64)},
    {"streams", OPT_INT(streams), M_RANGE(1, 8)},
    {"output-format", OPT_CHOICE_C(output_format, output_format_names)},
    {"quality", OPT_CHOICE_C(quality, quality_names)},
    {"skip-res", OPT_STRING(skip_res)},
    {0}
};

const struct mp_user_filter_entry vf_k7e = {
    .desc = {
        .description = "K7sEngine ONNX super-resolution",
        .name = "k7e",
        .priv_size = sizeof(OPT_BASE_STRUCT),
        .priv_defaults = &(const OPT_BASE_STRUCT){
            .backend = K7SENGINE_BACKEND_DML,
            .device = 0,
            .threads = 1,
            .streams = 2,
            .output_format = 0,
            .quality = K7SENGINE_QUALITY_EFFICIENT,
        },
        .options = k7e_opts_fields,
    },
    .create = k7e_create,
};

