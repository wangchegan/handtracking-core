#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>

#include "sp_vio.h"
#include "sp_sys.h"

#define MAX_CAMERAS 2

static void *g_cam[MAX_CAMERAS] = {NULL, NULL};
static uint8_t *g_raw_buf[MAX_CAMERAS] = {NULL, NULL};
static int g_raw_buf_size[MAX_CAMERAS] = {0, 0};
static int g_camera_opened[MAX_CAMERAS] = {0, 0};

static int g_raw_width = 0;
static int g_raw_height = 0;
static int g_out_width = 0;
static int g_out_height = 0;
static int g_open = 0;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
/* 每台相机一把锁：让两路取帧可以真正并行 */
static pthread_mutex_t g_buf_lock[MAX_CAMERAS] = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER};
static char g_error[256] = {0};

static void set_error(const char *fmt, ...)
{
    va_list args;

    va_start(args, fmt);
    vsnprintf(g_error, sizeof(g_error), fmt, args);
    va_end(args);
}

static int is_even(int value)
{
    return (value % 2) == 0;
}

static void cleanup_locked(void)
{
    for (int i = 0; i < MAX_CAMERAS; i++) {
        if (g_camera_opened[i] && g_cam[i]) {
            sp_vio_close(g_cam[i]);
        }

        if (g_cam[i]) {
            sp_release_vio_module(g_cam[i]);
        }

        free(g_raw_buf[i]);

        g_raw_buf[i] = NULL;
        g_raw_buf_size[i] = 0;
        g_cam[i] = NULL;
        g_camera_opened[i] = 0;
    }

    g_raw_width = 0;
    g_raw_height = 0;
    g_out_width = 0;
    g_out_height = 0;
    g_open = 0;
}

/*
 * NV12 nearest-neighbor resize.
 *
 * Source and destination are both tightly packed NV12:
 *   Y  plane: width * height
 *   UV plane: width * height / 2
 */
static void nv12_resize_nn(uint8_t *dst,
                           const uint8_t *src,
                           int dst_w,
                           int dst_h,
                           int src_w,
                           int src_h)
{
    int src_y_size = src_w * src_h;
    int dst_y_size = dst_w * dst_h;

    for (int y = 0; y < dst_h; y++) {
        int src_y = y * src_h / dst_h;

        const uint8_t *src_row = src + src_y * src_w;
        uint8_t *dst_row = dst + y * dst_w;

        for (int x = 0; x < dst_w; x++) {
            int src_x = x * src_w / dst_w;
            dst_row[x] = src_row[src_x];
        }
    }

    int src_uv_w = src_w / 2;
    int src_uv_h = src_h / 2;
    int dst_uv_w = dst_w / 2;
    int dst_uv_h = dst_h / 2;

    for (int y = 0; y < dst_uv_h; y++) {
        int src_uv_y = y * src_uv_h / dst_uv_h;

        const uint8_t *src_uv_row =
            src + src_y_size + src_uv_y * src_w;

        uint8_t *dst_uv_row =
            dst + dst_y_size + y * dst_w;

        for (int x = 0; x < dst_uv_w; x++) {
            int src_uv_x = x * src_uv_w / dst_uv_w;

            dst_uv_row[x * 2] =
                src_uv_row[src_uv_x * 2];

            dst_uv_row[x * 2 + 1] =
                src_uv_row[src_uv_x * 2 + 1];
        }
    }
}

int imax219_open(int raw_width,
                 int raw_height,
                 int out_width,
                 int out_height,
                 int fps,
                 int camera_mask)
{
    int ret = 0;
    int widths[MAX_CAMERAS] = {raw_width, raw_width};
    int heights[MAX_CAMERAS] = {raw_height, raw_height};

    sp_sensors_parameters parms;

    pthread_mutex_lock(&g_lock);

    if (g_open) {
        set_error("camera is already open");
        pthread_mutex_unlock(&g_lock);
        return -1;
    }

    if (raw_width <= 0 || raw_height <= 0 ||
        out_width <= 0 || out_height <= 0) {
        set_error("invalid size raw=%dx%d out=%dx%d",
                  raw_width, raw_height, out_width, out_height);
        pthread_mutex_unlock(&g_lock);
        return -2;
    }

    if (!is_even(raw_width) || !is_even(raw_height) ||
        !is_even(out_width) || !is_even(out_height)) {
        set_error("all widths and heights must be even");
        pthread_mutex_unlock(&g_lock);
        return -3;
    }

    if (camera_mask < 1 || camera_mask > 3) {
        set_error("invalid camera mask %d", camera_mask);
        pthread_mutex_unlock(&g_lock);
        return -4;
    }

    memset(&parms, 0, sizeof(parms));

    parms.raw_width = raw_width;
    parms.raw_height = raw_height;
    parms.fps = fps;

    g_raw_width = raw_width;
    g_raw_height = raw_height;
    g_out_width = out_width;
    g_out_height = out_height;

    for (int i = 0; i < MAX_CAMERAS; i++) {
        if (!(camera_mask & (1 << i))) {
            continue;
        }

        g_cam[i] = sp_init_vio_module();
        if (!g_cam[i]) {
            set_error("sp_init_vio_module failed for camera %d", i);
            goto fail;
        }

        ret = sp_open_camera_v2(
            g_cam[i],
            i,
            -1,
            1,
            &parms,
            widths,
            heights
        );

        if (ret != 0) {
            set_error("sp_open_camera_v2 failed for camera %d: %d",
                      i, ret);
            goto fail;
        }

        g_camera_opened[i] = 1;

        int vendor_size = FRAME_BUFFER_SIZE(raw_width, raw_height);
        int tight_size = raw_width * raw_height * 3 / 2;

        g_raw_buf_size[i] =
            vendor_size > tight_size ? vendor_size : tight_size;

        g_raw_buf[i] = (uint8_t *)malloc(g_raw_buf_size[i]);
        if (!g_raw_buf[i]) {
            set_error("malloc failed for camera %d", i);
            goto fail;
        }
    }

    g_open = 1;

    usleep(1000000);

    pthread_mutex_unlock(&g_lock);
    return 0;

fail:
    cleanup_locked();
    pthread_mutex_unlock(&g_lock);
    return -5;
}

int imax219_get_nv12(int camera_id,
                     unsigned char *dst,
                     int dst_capacity,
                     int timeout_ms)
{
    int ret;
    int out_size;
    void *cam;
    uint8_t *raw;
    int rw, rh, ow, oh;

    /* 1) 短锁：只做校验与参数快照，绝不在取帧期间持有全局锁 */
    pthread_mutex_lock(&g_lock);

    if (!g_open) {
        set_error("camera is not open");
        pthread_mutex_unlock(&g_lock);
        return -1;
    }

    if (camera_id < 0 || camera_id >= MAX_CAMERAS) {
        set_error("invalid camera id %d", camera_id);
        pthread_mutex_unlock(&g_lock);
        return -2;
    }

    if (!g_camera_opened[camera_id] || !g_cam[camera_id]) {
        set_error("camera %d is not opened", camera_id);
        pthread_mutex_unlock(&g_lock);
        return -3;
    }

    cam = g_cam[camera_id];
    raw = g_raw_buf[camera_id];
    rw = g_raw_width;
    rh = g_raw_height;
    ow = g_out_width;
    oh = g_out_height;

    pthread_mutex_unlock(&g_lock);

    if (!dst) {
        set_error("destination buffer is null");
        return -4;
    }

    out_size = ow * oh * 3 / 2;

    if (dst_capacity < out_size) {
        set_error("buffer too small: need %d, got %d",
                  out_size, dst_capacity);
        return -5;
    }

    /*
     * 2) 只持有"本相机"的锁来做取帧 + 缩放。
     *    两路相机因此可以并行等待各自的帧，不再互相阻塞。
     *
     *    始终按原始尺寸(1920x1080)取帧：当前 IMX219 配置下，
     *    直接请求 640x640 会在 sp_vio_get_yuv() 内崩溃。
     */
    pthread_mutex_lock(&g_buf_lock[camera_id]);

    ret = sp_vio_get_yuv(
        cam,
        (char *)raw,
        rw,
        rh,
        timeout_ms
    );

    if (ret != 0) {
        pthread_mutex_unlock(&g_buf_lock[camera_id]);
        set_error("sp_vio_get_yuv failed for camera %d: %d",
                  camera_id, ret);
        return ret;
    }

    /* 在 C 层缩放到 Python 需要的尺寸；Python 只接收紧密 NV12 数据。 */
    nv12_resize_nn(
        (uint8_t *)dst,
        raw,
        ow,
        oh,
        rw,
        rh
    );

    pthread_mutex_unlock(&g_buf_lock[camera_id]);
    return 0;
}

int imax219_close(void)
{
    pthread_mutex_lock(&g_lock);
    cleanup_locked();
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int imax219_get_frame_size(int width, int height)
{
    return width * height * 3 / 2;
}

const char *imax219_last_error(void)
{
    return g_error;
}