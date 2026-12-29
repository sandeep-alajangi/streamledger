#include "streamledger/arrow_c_abi.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace streamledger::arrow {

namespace {

std::atomic<int64_t> g_live_buffers{0};
std::atomic<int64_t> g_live_schemas{0};

struct SchemaPrivateData {
  std::string format;
  std::string name;
  std::vector<ArrowSchema> child_storage;
  std::vector<ArrowSchema*> child_ptrs;

  ~SchemaPrivateData() noexcept {
    for (auto& child : child_storage) {
      if (child.release != nullptr) {
        child.release(&child);
      }
    }
  }
};

struct ArrayPrivateData {
  std::vector<const void*> buffers;
  std::vector<std::shared_ptr<const void>> owners;
  std::vector<ArrowArray> child_storage;
  std::vector<ArrowArray*> child_ptrs;

  ~ArrayPrivateData() noexcept {
    for (auto& child : child_storage) {
      if (child.release != nullptr) {
        child.release(&child);
      }
    }
  }
};

void release_schema_callback(ArrowSchema* schema) noexcept {
  if (schema == nullptr || schema->release == nullptr) {
    return;
  }
  auto* priv = static_cast<SchemaPrivateData*>(schema->private_data);
  if (priv != nullptr) {
    delete priv;
    g_live_schemas.fetch_sub(1, std::memory_order_relaxed);
  }
  schema->format = nullptr;
  schema->name = nullptr;
  schema->metadata = nullptr;
  schema->children = nullptr;
  schema->dictionary = nullptr;
  schema->private_data = nullptr;
  schema->release = nullptr;
}

void release_array_callback(ArrowArray* array) noexcept {
  if (array == nullptr || array->release == nullptr) {
    return;
  }
  auto* priv = static_cast<ArrayPrivateData*>(array->private_data);
  if (priv != nullptr) {
    delete priv;
    g_live_buffers.fetch_sub(1, std::memory_order_relaxed);
  }
  array->buffers = nullptr;
  array->children = nullptr;
  array->dictionary = nullptr;
  array->private_data = nullptr;
  array->release = nullptr;
}

struct SchemaVecGuard {
  std::vector<ArrowSchema>& vec;
  bool active{true};
  ~SchemaVecGuard() noexcept {
    if (active) {
      for (auto& c : vec) release_schema(&c);
    }
  }
};

struct ArrayVecGuard {
  std::vector<ArrowArray>& vec;
  bool active{true};
  ~ArrayVecGuard() noexcept {
    if (active) {
      for (auto& c : vec) release_array(&c);
    }
  }
};

}  // namespace

int64_t live_arrow_buffers() noexcept {
  return g_live_buffers.load(std::memory_order_acquire);
}

int64_t live_arrow_schemas() noexcept {
  return g_live_schemas.load(std::memory_order_acquire);
}

std::shared_ptr<AlignedBuffer> AlignedBuffer::allocate(size_t num_bytes,
                                                       size_t alignment) {
  const size_t eff_align = std::max(alignment, sizeof(void*));
  const size_t alloc_size = std::max<size_t>(num_bytes, 1);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, eff_align, alloc_size) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  return std::shared_ptr<AlignedBuffer>(new AlignedBuffer(ptr, num_bytes));
}

AlignedBuffer::~AlignedBuffer() noexcept {
  if (data_ != nullptr) {
    std::free(data_);
    data_ = nullptr;
  }
}

void make_primitive_schema(const std::string& format,
                           const std::string& name,
                           int64_t flags,
                           ArrowSchema* out_schema) {
  if (out_schema == nullptr) {
    throw std::invalid_argument("out_schema must not be null");
  }
  auto priv = std::make_unique<SchemaPrivateData>();
  priv->format = format;
  priv->name = name;

  SchemaPrivateData* raw = priv.release();
  g_live_schemas.fetch_add(1, std::memory_order_relaxed);

  *out_schema = ArrowSchema{};
  out_schema->format = raw->format.c_str();
  out_schema->name = raw->name.c_str();
  out_schema->metadata = nullptr;
  out_schema->flags = flags;
  out_schema->n_children = 0;
  out_schema->children = nullptr;
  out_schema->dictionary = nullptr;
  out_schema->private_data = raw;
  out_schema->release = &release_schema_callback;
}

void make_fixed_size_list_schema(const std::string& name,
                                 int32_t list_size,
                                 ArrowSchema&& child_schema,
                                 ArrowSchema* out_schema) {
  struct ChildGuard {
    ArrowSchema& s;
    ~ChildGuard() noexcept { release_schema(&s); }
  } guard{child_schema};

  if (out_schema == nullptr) {
    throw std::invalid_argument("out_schema must not be null");
  }
  auto priv = std::make_unique<SchemaPrivateData>();
  priv->format = "+w:" + std::to_string(list_size);
  priv->name = name;
  priv->child_storage.reserve(1);
  priv->child_ptrs.reserve(1);
  priv->child_storage.push_back(child_schema);
  child_schema.release = nullptr;  // Ownership safely transferred to priv.
  priv->child_ptrs.push_back(&priv->child_storage[0]);

  SchemaPrivateData* raw = priv.release();
  g_live_schemas.fetch_add(1, std::memory_order_relaxed);

  *out_schema = ArrowSchema{};
  out_schema->format = raw->format.c_str();
  out_schema->name = raw->name.c_str();
  out_schema->metadata = nullptr;
  out_schema->flags = 0;
  out_schema->n_children = 1;
  out_schema->children = raw->child_ptrs.data();
  out_schema->dictionary = nullptr;
  out_schema->private_data = raw;
  out_schema->release = &release_schema_callback;
}

void make_struct_schema(const std::string& name,
                        std::vector<ArrowSchema>&& children,
                        ArrowSchema* out_schema) {
  SchemaVecGuard guard{children, true};
  if (out_schema == nullptr) {
    throw std::invalid_argument("out_schema must not be null");
  }
  auto priv = std::make_unique<SchemaPrivateData>();
  priv->format = "+s";
  priv->name = name;
  priv->child_ptrs.reserve(children.size());
  priv->child_storage = std::move(children);
  guard.active = false;  // Ownership now managed by priv's destructor.
  for (auto& child : priv->child_storage) {
    priv->child_ptrs.push_back(&child);
  }

  SchemaPrivateData* raw = priv.release();
  g_live_schemas.fetch_add(1, std::memory_order_relaxed);

  *out_schema = ArrowSchema{};
  out_schema->format = raw->format.c_str();
  out_schema->name = raw->name.c_str();
  out_schema->metadata = nullptr;
  out_schema->flags = 0;
  out_schema->n_children = static_cast<int64_t>(raw->child_ptrs.size());
  out_schema->children = raw->child_ptrs.empty() ? nullptr : raw->child_ptrs.data();
  out_schema->dictionary = nullptr;
  out_schema->private_data = raw;
  out_schema->release = &release_schema_callback;
}

void make_primitive_array(int64_t length,
                          const void* data_ptr,
                          std::shared_ptr<const void> owner,
                          ArrowArray* out_array) {
  if (out_array == nullptr) {
    throw std::invalid_argument("out_array must not be null");
  }
  auto priv = std::make_unique<ArrayPrivateData>();
  priv->buffers = {nullptr, data_ptr};
  if (owner) {
    priv->owners.push_back(std::move(owner));
  }

  ArrayPrivateData* raw = priv.release();
  g_live_buffers.fetch_add(1, std::memory_order_relaxed);

  *out_array = ArrowArray{};
  out_array->length = length;
  out_array->null_count = 0;
  out_array->offset = 0;
  out_array->n_buffers = 2;
  out_array->n_children = 0;
  out_array->buffers = raw->buffers.data();
  out_array->children = nullptr;
  out_array->dictionary = nullptr;
  out_array->private_data = raw;
  out_array->release = &release_array_callback;
}

void make_varlen_array(int64_t length,
                       const void* offsets_ptr,
                       const void* data_ptr,
                       std::vector<std::shared_ptr<const void>> owners,
                       ArrowArray* out_array) {
  if (out_array == nullptr) {
    throw std::invalid_argument("out_array must not be null");
  }
  auto priv = std::make_unique<ArrayPrivateData>();
  priv->buffers = {nullptr, offsets_ptr, data_ptr};
  priv->owners = std::move(owners);

  ArrayPrivateData* raw = priv.release();
  g_live_buffers.fetch_add(1, std::memory_order_relaxed);

  *out_array = ArrowArray{};
  out_array->length = length;
  out_array->null_count = 0;
  out_array->offset = 0;
  out_array->n_buffers = 3;
  out_array->n_children = 0;
  out_array->buffers = raw->buffers.data();
  out_array->children = nullptr;
  out_array->dictionary = nullptr;
  out_array->private_data = raw;
  out_array->release = &release_array_callback;
}

void make_fixed_size_list_array(int64_t list_length,
                                ArrowArray&& child_array,
                                ArrowArray* out_array) {
  struct ChildGuard {
    ArrowArray& a;
    ~ChildGuard() noexcept { release_array(&a); }
  } guard{child_array};

  if (out_array == nullptr) {
    throw std::invalid_argument("out_array must not be null");
  }
  auto priv = std::make_unique<ArrayPrivateData>();
  priv->buffers = {nullptr};
  priv->child_storage.reserve(1);
  priv->child_ptrs.reserve(1);
  priv->child_storage.push_back(child_array);
  child_array.release = nullptr;
  priv->child_ptrs.push_back(&priv->child_storage[0]);

  ArrayPrivateData* raw = priv.release();
  g_live_buffers.fetch_add(1, std::memory_order_relaxed);

  *out_array = ArrowArray{};
  out_array->length = list_length;
  out_array->null_count = 0;
  out_array->offset = 0;
  out_array->n_buffers = 1;
  out_array->n_children = 1;
  out_array->buffers = raw->buffers.data();
  out_array->children = raw->child_ptrs.data();
  out_array->dictionary = nullptr;
  out_array->private_data = raw;
  out_array->release = &release_array_callback;
}

void make_struct_array(int64_t num_rows,
                       std::vector<ArrowArray>&& children,
                       ArrowArray* out_array) {
  ArrayVecGuard guard{children, true};
  if (out_array == nullptr) {
    throw std::invalid_argument("out_array must not be null");
  }
  auto priv = std::make_unique<ArrayPrivateData>();
  priv->buffers = {nullptr};
  priv->child_ptrs.reserve(children.size());
  priv->child_storage = std::move(children);
  guard.active = false;
  for (auto& child : priv->child_storage) {
    priv->child_ptrs.push_back(&child);
  }

  ArrayPrivateData* raw = priv.release();
  g_live_buffers.fetch_add(1, std::memory_order_relaxed);

  *out_array = ArrowArray{};
  out_array->length = num_rows;
  out_array->null_count = 0;
  out_array->offset = 0;
  out_array->n_buffers = 1;
  out_array->n_children = static_cast<int64_t>(raw->child_ptrs.size());
  out_array->buffers = raw->buffers.data();
  out_array->children = raw->child_ptrs.empty() ? nullptr : raw->child_ptrs.data();
  out_array->dictionary = nullptr;
  out_array->private_data = raw;
  out_array->release = &release_array_callback;
}

}  // namespace streamledger::arrow
