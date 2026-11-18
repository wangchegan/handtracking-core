// hbrt_engine_perf.cpp - RDK X5 全链路性能原型用的异步推理引擎
//
// 与生产版 hbrt_engine.cpp 的关系：
//   * 生产版保留不动（YOLO 基线仍用它），本文件单独编译成 hbrt_engine_perf 模块；
//   * 相对生产版补齐了 X5_FULL_PIPELINE_PERFORMANCE_IMPLEMENTATION_PLAN.md §5.2
//     要求的限制：多输入、严格长度校验、输入对齐区清零、输出按 valid shape 与
//     byte stride 拷贝、量化元数据暴露、非阻塞取槽、显式 close()。
//
// 并发不变量（与生产版一致，违反会导致 HBRT 驱动 use-after-free 卡死）：
//   1) 每个成功提交的 token 必须恰好 wait 一次；
//   2) submit 只从 free_slots_ 取槽，绝不触碰别人正在使用的槽；
//   3) wait 在锁内校验并转移 slot 状态，输出先拷成独立 numpy 再归还槽位。
//
// 本引擎只支持单个 submit 线程 + 单个 wait 消费者（由调度器保证）。

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "hb_dnn.h"
#include "hb_sys.h"

namespace py = pybind11;

namespace {

void check(int32_t ret, const char *what) {
  if (ret != 0) {
    throw std::runtime_error(std::string(what) + " failed, ret=" + std::to_string(ret));
  }
}

size_t dtype_size(int32_t t) {
  switch (t) {
    // image types are byte-addressable; NV12 is Y + interleaved UV
    case HB_DNN_IMG_TYPE_Y:
    case HB_DNN_IMG_TYPE_NV12:
    case HB_DNN_IMG_TYPE_NV12_SEPARATE:
    case HB_DNN_IMG_TYPE_YUV444:
    case HB_DNN_IMG_TYPE_RGB:
    case HB_DNN_IMG_TYPE_BGR:
    case HB_DNN_TENSOR_TYPE_S8:
    case HB_DNN_TENSOR_TYPE_U8: return 1;
    case HB_DNN_TENSOR_TYPE_F16:
    case HB_DNN_TENSOR_TYPE_S16:
    case HB_DNN_TENSOR_TYPE_U16: return 2;
    case HB_DNN_TENSOR_TYPE_F32:
    case HB_DNN_TENSOR_TYPE_S32:
    case HB_DNN_TENSOR_TYPE_U32: return 4;
    case HB_DNN_TENSOR_TYPE_F64:
    case HB_DNN_TENSOR_TYPE_S64:
    case HB_DNN_TENSOR_TYPE_U64: return 8;
    default:
      throw std::runtime_error("unsupported tensor dtype id " + std::to_string(t));
  }
}

bool is_image_type(int32_t t) {
  return t == HB_DNN_IMG_TYPE_Y || t == HB_DNN_IMG_TYPE_NV12 ||
         t == HB_DNN_IMG_TYPE_NV12_SEPARATE || t == HB_DNN_IMG_TYPE_YUV444 ||
         t == HB_DNN_IMG_TYPE_RGB || t == HB_DNN_IMG_TYPE_BGR;
}

py::dtype numpy_dtype(int32_t t) {
  switch (t) {
    case HB_DNN_IMG_TYPE_Y:
    case HB_DNN_IMG_TYPE_NV12:
    case HB_DNN_IMG_TYPE_NV12_SEPARATE:
    case HB_DNN_IMG_TYPE_YUV444:
    case HB_DNN_IMG_TYPE_RGB:
    case HB_DNN_IMG_TYPE_BGR:
    case HB_DNN_TENSOR_TYPE_U8:  return py::dtype::of<uint8_t>();
    case HB_DNN_TENSOR_TYPE_F32: return py::dtype::of<float>();
    case HB_DNN_TENSOR_TYPE_S32: return py::dtype::of<int32_t>();
    case HB_DNN_TENSOR_TYPE_U32: return py::dtype::of<uint32_t>();
    case HB_DNN_TENSOR_TYPE_S8:  return py::dtype::of<int8_t>();
    case HB_DNN_TENSOR_TYPE_F16: return py::dtype::of<uint16_t>();  // raw bits
    case HB_DNN_TENSOR_TYPE_S16: return py::dtype::of<int16_t>();
    case HB_DNN_TENSOR_TYPE_U16: return py::dtype::of<uint16_t>();
    case HB_DNN_TENSOR_TYPE_S64: return py::dtype::of<int64_t>();
    case HB_DNN_TENSOR_TYPE_U64: return py::dtype::of<uint64_t>();
    case HB_DNN_TENSOR_TYPE_F64: return py::dtype::of<double>();
    default:
      throw std::runtime_error("unsupported tensor dtype id " + std::to_string(t));
  }
}

// number of elements in the valid shape
size_t valid_elements(const hbDNNTensorProperties &p) {
  size_t n = 1;
  for (int i = 0; i < p.validShape.numDimensions; ++i)
    n *= (size_t)p.validShape.dimensionSize[i];
  return n;
}

size_t valid_bytes(const hbDNNTensorProperties &p) {
  if (is_image_type(p.tensorType)) {
    // 图像张量的逻辑 shape 可以是 NCHW (1,3,H,W) 或 NHWC (1,H,W,3)，
    // 物理字节数只取决于 H×W 与像素格式，必须先按 layout 找对 H/W。
    const int nd = p.validShape.numDimensions;
    if (nd < 2) throw std::runtime_error("image tensor with <2 dims");
    size_t h, w;
    if (p.tensorLayout == HB_DNN_LAYOUT_NHWC && nd >= 4) {
      h = (size_t)p.validShape.dimensionSize[1];
      w = (size_t)p.validShape.dimensionSize[2];
    } else {
      h = (size_t)p.validShape.dimensionSize[nd - 2];
      w = (size_t)p.validShape.dimensionSize[nd - 1];
    }
    switch (p.tensorType) {
      case HB_DNN_IMG_TYPE_Y: return h * w;
      case HB_DNN_IMG_TYPE_RGB:
      case HB_DNN_IMG_TYPE_BGR:
      case HB_DNN_IMG_TYPE_YUV444: return h * w * 3;
      default: return h * w * 3 / 2;
    }
  }
  return valid_elements(p) * dtype_size(p.tensorType);
}

bool is_contiguous(const hbDNNTensorProperties &p) {
  const int nd = p.validShape.numDimensions;
  ssize_t expect = (ssize_t)dtype_size(p.tensorType);
  for (int d = nd - 1; d >= 0; --d) {
    if ((ssize_t)p.stride[d] != expect) return false;
    expect *= (ssize_t)p.validShape.dimensionSize[d];
  }
  return true;
}

py::dict describe(const hbDNNTensorProperties &p) {
  py::list shape, aligned_shape, stride;
  for (int i = 0; i < p.validShape.numDimensions; ++i) {
    shape.append(p.validShape.dimensionSize[i]);
    aligned_shape.append(p.alignedShape.dimensionSize[i]);
    stride.append(p.stride[i]);  // bytes
  }
  py::list scale, shift;
  if (p.quantiType == SCALE) {
    for (int i = 0; i < p.scale.scaleLen; ++i) scale.append(p.scale.scaleData[i]);
  }
  if (p.quantiType == SHIFT) {
    for (int i = 0; i < p.shift.shiftLen; ++i) shift.append((int)p.shift.shiftData[i]);
  }
  py::dict d;
  d["shape"] = shape;
  d["aligned_shape"] = aligned_shape;
  d["stride"] = stride;                 // bytes
  d["layout"] = p.tensorLayout;
  d["dtype"] = p.tensorType;
  d["dtype_size"] = (int)dtype_size(p.tensorType);
  d["valid_bytes"] = (long)valid_bytes(p);
  d["aligned_bytes"] = p.alignedByteSize;
  d["num_dimensions"] = p.validShape.numDimensions;
  d["quanti_type"] = (int)p.quantiType;  // 0 none, 1 shift, 2 scale
  d["quantize_axis"] = p.quantizeAxis;
  d["scale"] = scale;
  d["shift"] = shift;
  d["contiguous"] = is_contiguous(p);
  return d;
}

struct Slot {
  std::vector<hbSysMem> in_mem;
  std::vector<hbDNNTensor> in_tensor;
  std::vector<hbSysMem> out_mem;
  std::vector<hbDNNTensor> out_tensor;
  hbDNNTaskHandle_t task = nullptr;
  uint64_t gen = 0;
};

}  // namespace

// 统一加载多个模型文件，得到一个 packed handle；多个 PerfEngine 可共享它。
// 用于验证"每个模型各自 hbDNNInitializeFromFiles"是否才是 CPU 暴涨的原因。
class PackedRuntime : public std::enable_shared_from_this<PackedRuntime> {
 public:
  explicit PackedRuntime(std::vector<std::string> paths) {
    if (paths.empty()) throw std::runtime_error("PackedRuntime needs at least one file");
    std::vector<const char *> files;
    files.reserve(paths.size());
    for (const auto &p : paths) files.push_back(p.c_str());
    check(hbDNNInitializeFromFiles(&packed_, files.data(), (int32_t)files.size()),
          "hbDNNInitializeFromFiles(multi)");
    char const **names = nullptr;
    int32_t n = 0;
    check(hbDNNGetModelNameList(&names, &n, packed_), "hbDNNGetModelNameList");
    for (int32_t i = 0; i < n; ++i) names_.push_back(names[i]);
  }
  ~PackedRuntime() {
    if (packed_ && !quarantined_) {
      hbDNNRelease(packed_);
      packed_ = nullptr;
    }
  }
  hbPackedDNNHandle_t packed() const { return packed_; }
  void quarantine() { quarantined_ = true; }
  const std::vector<std::string> &names() const { return names_; }
  py::list model_names() const {
    py::list l;
    for (const auto &s : names_) l.append(s);
    return l;
  }
  int model_count() const { return (int)names_.size(); }

 private:
  bool quarantined_ = false;
  hbPackedDNNHandle_t packed_ = nullptr;
  std::vector<std::string> names_;
};

class PerfEngine : public std::enable_shared_from_this<PerfEngine> {
 public:
  // 单文件模式：自己持有 packed handle
  PerfEngine(const std::string &model_path, int num_slots = 4,
             const std::string &model_name = "")
      : num_slots_(num_slots < 1 ? 1 : num_slots) {
    const char *files[1] = {model_path.c_str()};
    check(hbDNNInitializeFromFiles(&packed_, files, 1), "hbDNNInitializeFromFiles");
    owns_packed_ = true;

    char const **names = nullptr;
    int32_t name_cnt = 0;
    check(hbDNNGetModelNameList(&names, &name_cnt, packed_), "hbDNNGetModelNameList");
    if (name_cnt < 1) throw std::runtime_error("model file contains no model");
    std::string pick = model_name.empty() ? names[0] : model_name;
    model_names_.assign(names, names + name_cnt);
    check(hbDNNGetModelHandle(&model_, packed_, pick.c_str()), "hbDNNGetModelHandle");
    name_ = pick;
    attach_and_alloc();
  }

  // 共享 packed handle 模式：由 PackedRuntime 统一加载多个模型文件，本实例只挂其中一个模型。
  // 目的是验证"三个引擎各自 hbDNNInitializeFromFiles"是否才是 CPU 暴涨的原因。
  PerfEngine(std::shared_ptr<PackedRuntime> rt, const std::string &model_name,
             int num_slots)
      : num_slots_(num_slots < 1 ? 1 : num_slots),
        runtime_(rt),
        packed_(rt->packed()) {
    owns_packed_ = false;
    model_names_ = rt->names();
    if (model_names_.empty()) throw std::runtime_error("packed runtime has no model");
    std::string pick = model_name.empty() ? model_names_[0] : model_name;
    check(hbDNNGetModelHandle(&model_, packed_, pick.c_str()), "hbDNNGetModelHandle(shared)");
    name_ = pick;
    attach_and_alloc();
  }

  ~PerfEngine() { release_all(2000); }

  // wait_ms defaults to 2000 ms. Use force_timeout for injection; SDK zero waits indefinitely.
  void close(int32_t wait_ms = 2000, bool force_timeout = false) { release_all(wait_ms, force_timeout); }

  // 非阻塞取槽：没有空槽返回 None，调用者（调度器）自行决定稍后重试。
  py::object try_submit(py::list bufs) {
    if (closed_ || faulted_) throw std::runtime_error("engine closed or faulted");
    if ((int)bufs.size() != in_cnt_)
      throw std::runtime_error("expected " + std::to_string(in_cnt_) + " input buffers, got " +
                               std::to_string(bufs.size()));
    // 先做全部长度/类型校验，再取槽，避免占槽后抛错
    std::vector<py::buffer_info> infos;
    infos.reserve((size_t)in_cnt_);
    for (int32_t i = 0; i < in_cnt_; ++i) {
      py::buffer_info info = bufs[(size_t)i].cast<py::buffer>().request();
      size_t nbytes = (size_t)info.size * (size_t)info.itemsize;
      if (nbytes != in_valid_bytes_[(size_t)i])
        throw std::runtime_error("input " + std::to_string(i) + " size mismatch: got " +
                                 std::to_string(nbytes) + ", model expects " +
                                 std::to_string(in_valid_bytes_[(size_t)i]));
      if (nbytes > (size_t)in_props_[(size_t)i].alignedByteSize)
        throw std::runtime_error("input buffer exceeds aligned size");
      infos.push_back(std::move(info));
    }

    int idx = -1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (free_slots_.empty()) return py::none();
      idx = free_slots_.back();
      free_slots_.pop_back();
    }

    Slot &s = slots_[(size_t)idx];
    try {
      py::gil_scoped_release rel;
      for (int32_t i = 0; i < in_cnt_; ++i) {
        const size_t n = in_valid_bytes_[(size_t)i];
        const size_t aligned = (size_t)in_props_[(size_t)i].alignedByteSize;
        // 对齐区先清零，再写有效数据，防止短输入残留上一帧尾部
        std::memset(s.in_mem[(size_t)i].virAddr, 0, aligned);
        std::memcpy(s.in_mem[(size_t)i].virAddr, infos[(size_t)i].ptr, n);
        check(hbSysFlushMem(&s.in_mem[(size_t)i], HB_SYS_MEM_CACHE_CLEAN), "hbSysFlushMem(in)");
      }
      std::vector<hbDNNTensor *> outp((size_t)out_cnt_);
      for (int32_t k = 0; k < out_cnt_; ++k) outp[(size_t)k] = &s.out_tensor[(size_t)k];
      hbDNNInferCtrlParam ctrl;
      HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
      check(hbDNNInfer(&s.task, outp.data(), s.in_tensor.data(), model_, &ctrl), "hbDNNInfer");
    } catch (...) {
      if (s.task) {
        faulted_ = true;
        throw;  // preserve all task-owned buffers until shutdown
      }
      // 取槽之后任何一步抛错都要把槽还回去，否则槽会永久泄漏
      s.task = nullptr;
      {
        std::lock_guard<std::mutex> lk(mu_);
        free_slots_.push_back(idx);
      }
      cv_.notify_one();
      throw;
    }
    s.gen += 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      submitted_ += 1;
    }
    return py::cast(((uint64_t)idx << 32) | (s.gen & 0xffffffffull));
  }

  py::list wait(uint64_t token, int timeout_ms = 10000) {
    const int idx = (int)(token >> 32);
    const uint64_t gen = token & 0xffffffffull;
    if (idx < 0 || idx >= num_slots_) throw std::runtime_error("bad token");
    Slot &s = slots_[(size_t)idx];
    if (!s.task || s.gen != gen)
      throw std::runtime_error("stale token: slot reused or submit/wait unpaired");

    // 分项计时：设备等待 / 输出缓存失效 / 拷贝出。方向文档 §6.1 要求把这三段分开，
    // 否则"深度 68 ms"里到底有多少是设备执行、多少是 4.6 MB 搬运，永远说不清。
    const auto _t0 = std::chrono::steady_clock::now();
    {
      py::gil_scoped_release rel;
      int rc = hbDNNWaitTaskDone(s.task, timeout_ms);
      if (rc != 0) faulted_ = true;
      check(rc, "hbDNNWaitTaskDone");
    }
    const auto _t1 = std::chrono::steady_clock::now();
    {
      py::gil_scoped_release rel;
      for (auto &m : s.out_mem)
        check(hbSysFlushMem(&m, HB_SYS_MEM_CACHE_INVALIDATE), "hbSysFlushMem(out)");
    }
    const auto _t2 = std::chrono::steady_clock::now();

    py::list result;
    bool copy_ok = false;
    try {
      for (int32_t k = 0; k < out_cnt_; ++k) result.append(make_copy(s.out_tensor[(size_t)k]));
      copy_ok = true;
    } catch (...) {
      copy_ok = false;
    }

    {
      py::gil_scoped_release rel;
      hbDNNReleaseTask(s.task);
      s.task = nullptr;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      free_slots_.push_back(idx);
    }
    cv_.notify_one();
    const auto _t3 = std::chrono::steady_clock::now();
    auto _ms = [](std::chrono::steady_clock::time_point a,
                  std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    {
      std::lock_guard<std::mutex> lk(mu_);
      last_wait_stats_["device_wait_ms"] = _ms(_t0, _t1);
      last_wait_stats_["out_sync_ms"] = _ms(_t1, _t2);
      last_wait_stats_["out_copy_ms"] = _ms(_t2, _t3);
      last_wait_stats_["out_bytes"] = (double)out_total_bytes_;
    }
    if (!copy_ok) {
      faulted_ = true;
      throw std::runtime_error("output copy failed; task released and slot returned");
    }
    return result;
  }

  py::dict info() const {
    py::list ins, outs;
    for (const auto &p : in_props_) ins.append(describe(p));
    for (const auto &p : out_props_) outs.append(describe(p));
    py::dict d;
    d["model_name"] = name_;
    d["model_names"] = model_names_;
    d["inputs"] = ins;
    d["outputs"] = outs;
    d["input_count"] = (int)in_cnt_;
    d["output_count"] = (int)out_cnt_;
    d["slots"] = num_slots_;
    d["closed"] = closed_;
    return d;
  }

  int pending() {
    std::lock_guard<std::mutex> lk(mu_);
    return num_slots_ - (int)free_slots_.size();
  }

  int num_slots() const { return num_slots_; }
  int input_count() const { return (int)in_cnt_; }
  bool is_faulted() const { return faulted_; }
  uint64_t submitted() const { return submitted_; }

  py::dict last_wait_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    return last_wait_stats_;
  }

  // 调试用：每个槽位是否仍持有一个在跑/未取回的任务，以及它是否在空闲链表里。
  // 二者应当互补（has_task == false 才应该在 free_slots_ 里），否则就是记账错。
  py::list slot_report() {
    std::lock_guard<std::mutex> lk(mu_);
    py::list out;
    for (int i = 0; i < num_slots_; ++i) {
      bool in_free = false;
      for (int f : free_slots_) if (f == i) { in_free = true; break; }
      py::dict d;
      d["slot"] = i;
      d["has_task"] = (slots_[(size_t)i].task != nullptr);
      d["in_free_list"] = in_free;
      d["gen"] = (uint64_t)slots_[(size_t)i].gen;
      out.append(d);
    }
    return out;
  }
  py::dict close_report() const { return close_report_; }

 private:
  // 读取张量属性并分配 slot（两种构造方式共用）
  void attach_and_alloc() {
    check(hbDNNGetInputCount(&in_cnt_, model_), "hbDNNGetInputCount");
    check(hbDNNGetOutputCount(&out_cnt_, model_), "hbDNNGetOutputCount");
    in_props_.resize((size_t)in_cnt_);
    out_props_.resize((size_t)out_cnt_);
    for (int32_t i = 0; i < in_cnt_; ++i)
      check(hbDNNGetInputTensorProperties(&in_props_[(size_t)i], model_, i),
            "hbDNNGetInputTensorProperties");
    for (int32_t i = 0; i < out_cnt_; ++i)
      check(hbDNNGetOutputTensorProperties(&out_props_[(size_t)i], model_, i),
            "hbDNNGetOutputTensorProperties");

    out_total_bytes_ = 0;
    for (int32_t i = 0; i < out_cnt_; ++i)
      out_total_bytes_ += valid_bytes(out_props_[(size_t)i]);

    in_valid_bytes_.resize((size_t)in_cnt_);
    for (int32_t i = 0; i < in_cnt_; ++i)
      in_valid_bytes_[(size_t)i] = valid_bytes(in_props_[(size_t)i]);

    slots_.resize((size_t)num_slots_);
    for (int i = 0; i < num_slots_; ++i) {
      Slot &s = slots_[(size_t)i];
      s.in_mem.resize((size_t)in_cnt_);
      s.in_tensor.resize((size_t)in_cnt_);
      for (int32_t k = 0; k < in_cnt_; ++k) {
        check(hbSysAllocCachedMem(&s.in_mem[(size_t)k], in_props_[(size_t)k].alignedByteSize),
              "hbSysAllocCachedMem(in)");
        std::memset(s.in_mem[(size_t)k].virAddr, 0, (size_t)in_props_[(size_t)k].alignedByteSize);
        s.in_tensor[(size_t)k].sysMem[0] = s.in_mem[(size_t)k];
        s.in_tensor[(size_t)k].properties = in_props_[(size_t)k];
      }
      s.out_mem.resize((size_t)out_cnt_);
      s.out_tensor.resize((size_t)out_cnt_);
      for (int32_t k = 0; k < out_cnt_; ++k) {
        check(hbSysAllocCachedMem(&s.out_mem[(size_t)k], out_props_[(size_t)k].alignedByteSize),
              "hbSysAllocCachedMem(out)");
        std::memset(s.out_mem[(size_t)k].virAddr, 0, (size_t)out_props_[(size_t)k].alignedByteSize);
        s.out_tensor[(size_t)k].sysMem[0] = s.out_mem[(size_t)k];
        s.out_tensor[(size_t)k].properties = out_props_[(size_t)k];
      }
      free_slots_.push_back(i);
    }
  }

  void release_all(int32_t wait_ms = 2000, bool force_timeout = false) {
    if (closed_) return;
    closed_ = true;
    int32_t released = 0, timed_out = 0;
    for (auto &s : slots_) {
      if (s.task) {
        // 测试钩子：不调用 SDK，直接把该槽位当作"等待超时"处理，用来确定性地覆盖
        // "超时 -> 不释放内存 -> 标记 faulted" 这条分支（真实超时无法用短超时制造）。
        int32_t rc = force_timeout ? -1 : hbDNNWaitTaskDone(s.task, wait_ms);
        if (rc == 0) {
          hbDNNReleaseTask(s.task);
          s.task = nullptr;
          released++;
        } else {
          // 超时：设备可能仍在访问这些缓冲，**不能**释放内存（宁可泄漏也不能 UAF）。
          timed_out++;
          faulted_ = true;
          continue;
        }
      }
      for (auto &m : s.out_mem) hbSysFreeMem(&m);
      for (auto &m : s.in_mem) hbSysFreeMem(&m);
      s.out_mem.clear();
      s.in_mem.clear();
    }
    close_report_["released"] = released;
    close_report_["wait_timeouts"] = timed_out;
    close_report_["quarantined_until_process_exit"] = (timed_out > 0);
    if (timed_out > 0) {
      // Retain tensors, task handles AND packed model ownership. Leaking only
      // sysMem is insufficient: SDK may still reference the tensor descriptors.
      if (runtime_) runtime_->quarantine();
      (void)new decltype(slots_)(std::move(slots_));
      packed_ = nullptr;  // deliberately do NOT release; isolated process must exit
      return;
    }
    // 共享 packed handle 时由 PackedRuntime 负责释放
    if (packed_ && owns_packed_) {
      hbDNNRelease(packed_);
    }
    packed_ = nullptr;
  }

  // 输出拷成独立 numpy：按 valid shape，按 byte stride 逐元素寻址，裁掉对 padding。
  py::array make_copy(const hbDNNTensor &t) const {
    const hbDNNTensorProperties &p = t.properties;
    const int nd = p.validShape.numDimensions;
    const size_t elem = dtype_size(p.tensorType);
    std::vector<ssize_t> shape(nd > 0 ? (size_t)nd : 1u, 1);
    for (int d = 0; d < nd; ++d) shape[(size_t)d] = (ssize_t)p.validShape.dimensionSize[d];

    py::array arr(numpy_dtype(p.tensorType), shape);
    uint8_t *dst = static_cast<uint8_t *>(arr.request().ptr);
    const uint8_t *src = static_cast<const uint8_t *>(t.sysMem[0].virAddr);

    if (is_contiguous(p)) {
      std::memcpy(dst, src, valid_bytes(p));
      return arr;
    }
    // 通用 N 维按 stride（字节）拷贝
    std::vector<ssize_t> idx((size_t)nd, 0);
    const size_t total = valid_elements(p);
    for (size_t n = 0; n < total; ++n) {
      ssize_t off = 0;
      for (int d = 0; d < nd; ++d) off += idx[(size_t)d] * (ssize_t)p.stride[d];
      std::memcpy(dst + n * elem, src + off, elem);
      for (int d = nd - 1; d >= 0; --d) {
        if (++idx[(size_t)d] < (ssize_t)p.validShape.dimensionSize[d]) break;
        idx[(size_t)d] = 0;
      }
    }
    return arr;
  }

  hbPackedDNNHandle_t packed_ = nullptr;
  bool owns_packed_ = true;
  std::shared_ptr<PackedRuntime> runtime_;   // 共享模式下保持 runtime 存活
  hbDNNHandle_t model_ = nullptr;
  std::string name_;
  std::vector<std::string> model_names_;
  int32_t in_cnt_ = 0, out_cnt_ = 0;
  std::vector<hbDNNTensorProperties> in_props_, out_props_;
  std::vector<size_t> in_valid_bytes_;
  std::vector<Slot> slots_;
  int num_slots_ = 4;
  uint64_t submitted_ = 0;
  py::dict last_wait_stats_ = py::dict();
  size_t out_total_bytes_ = 0;
  bool closed_ = false;
  std::atomic<bool> faulted_{false};
  py::dict close_report_ = py::dict();

  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<int> free_slots_;
};

PYBIND11_MODULE(hbrt_engine_perf, m) {
  m.doc() = "RDK X5 multi-input async hbDNN engine for the full-pipeline performance prototype";
  py::class_<PackedRuntime, std::shared_ptr<PackedRuntime>>(m, "PackedRuntime")
      .def(py::init<std::vector<std::string>>(), py::arg("model_paths"),
           "一次 hbDNNInitializeFromFiles 加载多个模型文件，供多个 Engine 共享")
      .def("model_names", &PackedRuntime::model_names)
      .def_property_readonly("model_count", &PackedRuntime::model_count);
  py::class_<PerfEngine, std::shared_ptr<PerfEngine>>(m, "Engine")
      .def(py::init<const std::string &, int, const std::string &>(),
           py::arg("model_path"), py::arg("slots") = 4, py::arg("model_name") = "")
      .def(py::init<std::shared_ptr<PackedRuntime>, const std::string &, int>(),
           py::arg("runtime"), py::arg("model_name"), py::arg("slots") = 4,
           "基于共享 PackedRuntime 的引擎（不再各自 InitializeFromFiles）")
      .def("try_submit", &PerfEngine::try_submit, py::arg("inputs"),
           "非阻塞提交（多输入、按模型顺序的连续缓冲），有空槽返回 token，否则返回 None")
      .def("wait", &PerfEngine::wait, py::arg("token"), py::arg("timeout_ms") = 10000,
           "等待 token 完成，返回输出张量的独立拷贝（按 valid shape / byte stride）")
      .def("info", &PerfEngine::info)
      .def("close", &PerfEngine::close, py::arg("wait_ms") = 2000, py::arg("force_timeout") = false,
           "关闭；wait_ms 为等待在跑任务的超时（传 0 可强制触发超时分支）")
      .def_property_readonly("faulted", &PerfEngine::is_faulted)
      .def_property_readonly("submitted", &PerfEngine::submitted)
      .def("last_wait_stats", &PerfEngine::last_wait_stats,
           "上一次 wait 的分项耗时：device_wait_ms / out_sync_ms / out_copy_ms / out_bytes")
      .def_property_readonly("close_report", &PerfEngine::close_report)
      .def("slot_report", &PerfEngine::slot_report,
           "调试：逐槽位报告 has_task / in_free_list / gen")
      .def_property_readonly("slots", &PerfEngine::num_slots)
      .def_property_readonly("input_count", &PerfEngine::input_count)
      .def_property_readonly("pending", &PerfEngine::pending)
      .def("__repr__", [](PerfEngine &e) {
        return "<hbrt_engine_perf.Engine " + e.info()["model_name"].cast<std::string>() + ">";
      });
}
