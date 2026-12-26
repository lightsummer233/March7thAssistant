#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include "allocator.h"
#include "gpu.h"
#include "mat.h"
#include "net.h"

#define M7A_API __attribute__((visibility("default")))

namespace {

std::mutex g_gpu_mutex;
bool g_gpu_instance_ready = false;
int g_gpu_init_ret = -1;

void write_error(char* buf, int buf_len, const char* msg) {
    if (buf == nullptr || buf_len <= 0) {
        return;
    }
    if (msg == nullptr) {
        buf[0] = '\0';
        return;
    }
    std::snprintf(buf, static_cast<size_t>(buf_len), "%s", msg);
}

int ensure_gpu_instance_locked() {
    if (!g_gpu_instance_ready) {
        g_gpu_init_ret = ncnn::create_gpu_instance();
        g_gpu_instance_ready = (g_gpu_init_ret == 0);
    }
    return g_gpu_init_ret;
}

struct M7aNcnnSession {
    std::mutex run_mutex;
    ncnn::Net net;
    ncnn::UnlockedPoolAllocator* cpu_blob_allocator = nullptr;
    ncnn::PoolAllocator* cpu_workspace_allocator = nullptr;
    ncnn::VkBlobAllocator* vk_blob_allocator = nullptr;
    ncnn::VkStagingAllocator* vk_staging_allocator = nullptr;
    bool using_vulkan = false;
    int gpu_index = -1;
    std::vector<float> last_output;

    ~M7aNcnnSession() {
        // 必须先释放 Net 再销毁外部 Allocator，防止 NCNN 析构触发 abort。
        net.clear();
        if (vk_blob_allocator != nullptr) {
            vk_blob_allocator->clear();
            delete vk_blob_allocator;
            vk_blob_allocator = nullptr;
        }
        if (vk_staging_allocator != nullptr) {
            vk_staging_allocator->clear();
            delete vk_staging_allocator;
            vk_staging_allocator = nullptr;
        }
        if (cpu_blob_allocator != nullptr) {
            cpu_blob_allocator->clear();
            delete cpu_blob_allocator;
            cpu_blob_allocator = nullptr;
        }
        if (cpu_workspace_allocator != nullptr) {
            cpu_workspace_allocator->clear();
            delete cpu_workspace_allocator;
            cpu_workspace_allocator = nullptr;
        }
    }
};

}  // namespace

extern "C" {

M7A_API int m7a_ncnn_gpu_probe(char* name_buf, int name_buf_len) {
    if (name_buf != nullptr && name_buf_len > 0) {
        name_buf[0] = '\0';
    }
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
    int init_ret = ensure_gpu_instance_locked();
    if (init_ret != 0) {
        return -1;
    }
    int count = ncnn::get_gpu_count();
    if (count > 0 && name_buf != nullptr && name_buf_len > 0) {
        int idx = ncnn::get_default_gpu_index();
        if (idx < 0 || idx >= count) {
            idx = 0;
        }
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(idx);
        const char* dev_name = info.device_name();
        if (dev_name != nullptr) {
            std::snprintf(name_buf, static_cast<size_t>(name_buf_len), "%s", dev_name);
        }
    }
    return count;
}

M7A_API int m7a_ncnn_gpu_supports_fp16(void) {
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
    if (ensure_gpu_instance_locked() != 0 || ncnn::get_gpu_count() <= 0) {
        return 0;
    }
    int idx = ncnn::get_default_gpu_index();
    if (idx < 0 || idx >= ncnn::get_gpu_count()) {
        idx = 0;
    }
    const ncnn::GpuInfo& info = ncnn::get_gpu_info(idx);
    int mask = 0;
    if (info.support_fp16_packed()) {
        mask |= 1;
    }
    if (info.support_fp16_storage()) {
        mask |= 2;
    }
    if (info.support_fp16_arithmetic()) {
        mask |= 4;
    }
    return mask;
}

M7A_API void* m7a_ncnn_session_create(
    const char* param_path,
    const char* bin_path,
    int use_vulkan,
    int num_threads,
    int use_fp16_storage,
    int use_fp16_arithmetic,
    char* err_buf,
    int err_buf_len
) {
    write_error(err_buf, err_buf_len, "");
    if (param_path == nullptr || bin_path == nullptr) {
        write_error(err_buf, err_buf_len, "param_path or bin_path is null");
        return nullptr;
    }

    auto* session = new (std::nothrow) M7aNcnnSession();
    if (session == nullptr) {
        write_error(err_buf, err_buf_len, "out of memory allocating session");
        return nullptr;
    }

    int effective_threads = num_threads > 0 ? num_threads : 2;
    session->net.opt.num_threads = effective_threads;
    session->net.opt.lightmode = true;
    session->net.opt.use_bf16_storage = false;
    session->net.opt.use_fp16_packed = (use_fp16_storage != 0);
    session->net.opt.use_fp16_storage = (use_fp16_storage != 0);
    session->net.opt.use_fp16_arithmetic = (use_fp16_arithmetic != 0);

    session->cpu_blob_allocator = new (std::nothrow) ncnn::UnlockedPoolAllocator();
    session->cpu_workspace_allocator = new (std::nothrow) ncnn::PoolAllocator();
    if (session->cpu_blob_allocator == nullptr || session->cpu_workspace_allocator == nullptr) {
        write_error(err_buf, err_buf_len, "out of memory allocating CPU allocators");
        delete session;
        return nullptr;
    }
    session->cpu_blob_allocator->set_size_compare_ratio(0.75f);
    session->cpu_workspace_allocator->set_size_compare_ratio(0.75f);
    session->net.opt.blob_allocator = session->cpu_blob_allocator;
    session->net.opt.workspace_allocator = session->cpu_workspace_allocator;

    if (use_vulkan != 0) {
        ncnn::VulkanDevice* vkdev = nullptr;
        int gpu_index = -1;
        {
            std::lock_guard<std::mutex> lock(g_gpu_mutex);
            if (ensure_gpu_instance_locked() != 0) {
                write_error(err_buf, err_buf_len, "ncnn::create_gpu_instance() failed");
                delete session;
                return nullptr;
            }
            int gpu_count = ncnn::get_gpu_count();
            if (gpu_count <= 0) {
                write_error(err_buf, err_buf_len, "no Vulkan GPU device available");
                delete session;
                return nullptr;
            }
            gpu_index = ncnn::get_default_gpu_index();
            if (gpu_index < 0 || gpu_index >= gpu_count) {
                gpu_index = 0;
            }
            vkdev = ncnn::get_gpu_device(gpu_index);
        }
        if (vkdev == nullptr) {
            write_error(err_buf, err_buf_len, "ncnn::get_gpu_device() returned null");
            delete session;
            return nullptr;
        }
        session->vk_blob_allocator = new (std::nothrow) ncnn::VkBlobAllocator(vkdev, 16 * 1024 * 1024);
        session->vk_staging_allocator = new (std::nothrow) ncnn::VkStagingAllocator(vkdev);
        if (session->vk_blob_allocator == nullptr || session->vk_staging_allocator == nullptr) {
            write_error(err_buf, err_buf_len, "out of memory allocating Vulkan allocators");
            delete session;
            return nullptr;
        }
        session->vk_staging_allocator->set_size_compare_ratio(0.75f);
        session->net.set_vulkan_device(vkdev);
        session->net.opt.use_vulkan_compute = true;
        session->net.opt.blob_vkallocator = session->vk_blob_allocator;
        session->net.opt.workspace_vkallocator = session->vk_blob_allocator;
        session->net.opt.staging_vkallocator = session->vk_staging_allocator;
        session->using_vulkan = true;
        session->gpu_index = gpu_index;
    } else {
        session->net.opt.use_vulkan_compute = false;
        session->using_vulkan = false;
    }

    int ret_param = session->net.load_param(param_path);
    if (ret_param != 0) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "load_param failed (ret=%d)", ret_param);
        write_error(err_buf, err_buf_len, msg);
        delete session;
        return nullptr;
    }
    int ret_model = session->net.load_model(bin_path);
    if (ret_model != 0) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "load_model failed (ret=%d)", ret_model);
        write_error(err_buf, err_buf_len, msg);
        delete session;
        return nullptr;
    }
    return static_cast<void*>(session);
}

M7A_API int m7a_ncnn_session_run(
    void* handle,
    const char* input_name,
    const char* output_name,
    const float* input_data,
    int in_c,
    int in_h,
    int in_w,
    const float** out_data,
    int* out_ndim,
    int* out_dims,
    char* err_buf,
    int err_buf_len
) {
    write_error(err_buf, err_buf_len, "");
    if (handle == nullptr || input_name == nullptr || output_name == nullptr || input_data == nullptr ||
        out_data == nullptr || out_ndim == nullptr || out_dims == nullptr) {
        write_error(err_buf, err_buf_len, "invalid null argument");
        return -1;
    }
    if (in_c <= 0 || in_h <= 0 || in_w <= 0) {
        write_error(err_buf, err_buf_len, "invalid input shape");
        return -2;
    }

    auto* session = static_cast<M7aNcnnSession*>(handle);
    std::lock_guard<std::mutex> lock(session->run_mutex);

    ncnn::Mat mat_in(in_w, in_h, in_c);
    if (mat_in.empty()) {
        write_error(err_buf, err_buf_len, "failed to allocate input ncnn::Mat");
        return -3;
    }
    const size_t plane_elems = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    const size_t plane_bytes = plane_elems * sizeof(float);
    for (int q = 0; q < in_c; ++q) {
        std::memcpy(mat_in.channel(q), input_data + static_cast<size_t>(q) * plane_elems, plane_bytes);
    }

    ncnn::Extractor ex = session->net.create_extractor();
    int ret_in = ex.input(input_name, mat_in);
    if (ret_in != 0) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "extractor.input(%s) failed (ret=%d)", input_name, ret_in);
        write_error(err_buf, err_buf_len, msg);
        return -4;
    }

    ncnn::Mat mat_out;
    int ret_out = ex.extract(output_name, mat_out);
    if (ret_out != 0) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "extractor.extract(%s) failed (ret=%d)", output_name, ret_out);
        write_error(err_buf, err_buf_len, msg);
        return -5;
    }
    if (mat_out.empty() || mat_out.elemsize != sizeof(float) || mat_out.elempack != 1) {
        char msg[160];
        std::snprintf(
            msg,
            sizeof(msg),
            "unexpected output Mat (empty=%d, elemsize=%zu, elempack=%d)",
            mat_out.empty() ? 1 : 0,
            mat_out.elemsize,
            mat_out.elempack
        );
        write_error(err_buf, err_buf_len, msg);
        return -6;
    }

    out_dims[0] = 0;
    out_dims[1] = 0;
    out_dims[2] = 0;
    out_dims[3] = 0;

    if (mat_out.dims == 1) {
        *out_ndim = 1;
        out_dims[0] = mat_out.w;
        const size_t total = static_cast<size_t>(mat_out.w);
        session->last_output.resize(total);
        std::memcpy(session->last_output.data(), static_cast<const float*>(mat_out.data), total * sizeof(float));
    } else if (mat_out.dims == 2) {
        *out_ndim = 2;
        out_dims[0] = mat_out.h;
        out_dims[1] = mat_out.w;
        const size_t total = static_cast<size_t>(mat_out.h) * static_cast<size_t>(mat_out.w);
        session->last_output.resize(total);
        std::memcpy(session->last_output.data(), static_cast<const float*>(mat_out.data), total * sizeof(float));
    } else if (mat_out.dims == 3) {
        *out_ndim = 3;
        out_dims[0] = mat_out.c;
        out_dims[1] = mat_out.h;
        out_dims[2] = mat_out.w;
        const size_t out_plane = static_cast<size_t>(mat_out.h) * static_cast<size_t>(mat_out.w);
        session->last_output.resize(static_cast<size_t>(mat_out.c) * out_plane);
        for (int q = 0; q < mat_out.c; ++q) {
            std::memcpy(
                session->last_output.data() + static_cast<size_t>(q) * out_plane,
                mat_out.channel(q),
                out_plane * sizeof(float)
            );
        }
    } else if (mat_out.dims == 4) {
        *out_ndim = 4;
        out_dims[0] = mat_out.c;
        out_dims[1] = mat_out.d;
        out_dims[2] = mat_out.h;
        out_dims[3] = mat_out.w;
        const size_t out_plane =
            static_cast<size_t>(mat_out.d) * static_cast<size_t>(mat_out.h) * static_cast<size_t>(mat_out.w);
        session->last_output.resize(static_cast<size_t>(mat_out.c) * out_plane);
        for (int q = 0; q < mat_out.c; ++q) {
            std::memcpy(
                session->last_output.data() + static_cast<size_t>(q) * out_plane,
                mat_out.channel(q),
                out_plane * sizeof(float)
            );
        }
    } else {
        write_error(err_buf, err_buf_len, "unsupported output Mat dims");
        return -7;
    }

    *out_data = session->last_output.data();
    return 0;
}

M7A_API void m7a_ncnn_session_clear_allocators(void* handle, int clear_vk_blob) {
    if (handle == nullptr) {
        return;
    }
    auto* session = static_cast<M7aNcnnSession*>(handle);
    std::lock_guard<std::mutex> lock(session->run_mutex);
    if (session->cpu_blob_allocator != nullptr) {
        session->cpu_blob_allocator->clear();
    }
    if (session->cpu_workspace_allocator != nullptr) {
        session->cpu_workspace_allocator->clear();
    }
    if (session->vk_staging_allocator != nullptr) {
        session->vk_staging_allocator->clear();
    }
    if (clear_vk_blob != 0 && session->vk_blob_allocator != nullptr) {
        session->vk_blob_allocator->clear();
    }
}

M7A_API void m7a_ncnn_session_destroy(void* handle) {
    if (handle == nullptr) {
        return;
    }
    auto* session = static_cast<M7aNcnnSession*>(handle);
    delete session;
}

}  // extern "C"
