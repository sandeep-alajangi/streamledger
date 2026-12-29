#ifndef STREAMLEDGER_ARROW_C_ABI_H
#define STREAMLEDGER_ARROW_C_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Standard Apache Arrow C Data Interface ABI
// Specification: https://arrow.apache.org/docs/format/CDataInterface.html
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
  // Array type description
  const char* format;
  const char* name;
  const char* metadata;
  int64_t flags;
  int64_t n_children;
  struct ArrowSchema** children;
  struct ArrowSchema* dictionary;

  // Release callback
  void (*release)(struct ArrowSchema*);
  // Opaque producer-specific data
  void* private_data;
};

struct ArrowArray {
  // Array data description
  int64_t length;
  int64_t null_count;
  int64_t offset;
  int64_t n_buffers;
  int64_t n_children;
  const void** buffers;
  struct ArrowArray** children;
  struct ArrowArray* dictionary;

  // Release callback
  void (*release)(struct ArrowArray*);
  // Opaque producer-specific data
  void* private_data;
};

#endif  // ARROW_C_DATA_INTERFACE

#ifdef __cplusplus
}  // extern "C"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace streamledger::arrow {

/// Returns the number of live ArrowArray buffer guards currently held by
/// consumers (C++ or Python/PyArrow). Used to verify deterministic zero-leak
/// refcount cleanup across the C ABI boundary.
int64_t live_arrow_buffers() noexcept;

/// Returns the number of live ArrowSchema guards currently held by consumers.
int64_t live_arrow_schemas() noexcept;

/// Safely releases an ArrowSchema if non-null and not already released.
inline void release_schema(ArrowSchema* schema) noexcept {
  if (schema != nullptr && schema->release != nullptr) {
    schema->release(schema);
  }
}

/// Safely releases an ArrowArray if non-null and not already released.
inline void release_array(ArrowArray* array) noexcept {
  if (array != nullptr && array->release != nullptr) {
    array->release(array);
  }
}

/// RAII guard for owning an ArrowSchema on the C++ side.
class ScopedArrowSchema {
 public:
  ScopedArrowSchema() noexcept { reset_empty(); }
  ~ScopedArrowSchema() noexcept { release_schema(&schema_); }

  ScopedArrowSchema(const ScopedArrowSchema&) = delete;
  ScopedArrowSchema& operator=(const ScopedArrowSchema&) = delete;

  ScopedArrowSchema(ScopedArrowSchema&& other) noexcept : schema_(other.schema_) {
    other.reset_empty();
  }
  ScopedArrowSchema& operator=(ScopedArrowSchema&& other) noexcept {
    if (this != &other) {
      release_schema(&schema_);
      schema_ = other.schema_;
      other.reset_empty();
    }
    return *this;
  }

  ArrowSchema* get() noexcept { return &schema_; }
  const ArrowSchema* get() const noexcept { return &schema_; }
  ArrowSchema release_to_caller() noexcept {
    ArrowSchema out = schema_;
    reset_empty();
    return out;
  }

 private:
  void reset_empty() noexcept {
    schema_ = ArrowSchema{};
  }
  ArrowSchema schema_{};
};

/// RAII guard for owning an ArrowArray on the C++ side.
class ScopedArrowArray {
 public:
  ScopedArrowArray() noexcept { reset_empty(); }
  ~ScopedArrowArray() noexcept { release_array(&array_); }

  ScopedArrowArray(const ScopedArrowArray&) = delete;
  ScopedArrowArray& operator=(const ScopedArrowArray&) = delete;

  ScopedArrowArray(ScopedArrowArray&& other) noexcept : array_(other.array_) {
    other.reset_empty();
  }
  ScopedArrowArray& operator=(ScopedArrowArray&& other) noexcept {
    if (this != &other) {
      release_array(&array_);
      array_ = other.array_;
      other.reset_empty();
    }
    return *this;
  }

  ArrowArray* get() noexcept { return &array_; }
  const ArrowArray* get() const noexcept { return &array_; }
  ArrowArray release_to_caller() noexcept {
    ArrowArray out = array_;
    reset_empty();
    return out;
  }

 private:
  void reset_empty() noexcept {
    array_ = ArrowArray{};
  }
  ArrowArray array_{};
};

/// Aligned heap buffer with refcounted ownership suitable for Arrow export.
class AlignedBuffer {
 public:
  static std::shared_ptr<AlignedBuffer> allocate(size_t num_bytes,
                                                 size_t alignment = 64);
  ~AlignedBuffer() noexcept;

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }

 private:
  AlignedBuffer(void* data, size_t size) noexcept : data_(data), size_(size) {}
  void* data_{nullptr};
  size_t size_{0};
};

/// Builds a primitive ArrowSchema (e.g., format="f", "l", "C", "u", "Z").
void make_primitive_schema(const std::string& format,
                           const std::string& name,
                           int64_t flags,
                           ArrowSchema* out_schema);

/// Builds a FixedSizeList<child> ArrowSchema ("+w:<list_size>").
void make_fixed_size_list_schema(const std::string& name,
                                 int32_t list_size,
                                 ArrowSchema&& child_schema,
                                 ArrowSchema* out_schema);

/// Builds a Struct ("+s") ArrowSchema owning the provided child schemas.
void make_struct_schema(const std::string& name,
                        std::vector<ArrowSchema>&& children,
                        ArrowSchema* out_schema);

/// Builds a zero-copy primitive ArrowArray referencing [data_ptr, ...),
/// keeping `owner` alive via atomic reference count until ArrowArray::release.
void make_primitive_array(int64_t length,
                          const void* data_ptr,
                          std::shared_ptr<const void> owner,
                          ArrowArray* out_array);

/// Builds a variable-length binary/utf8 ArrowArray (n_buffers = 3:
/// [null_bitmap=nullptr, offsets, data]) with refcounted owners.
void make_varlen_array(int64_t length,
                       const void* offsets_ptr,
                       const void* data_ptr,
                       std::vector<std::shared_ptr<const void>> owners,
                       ArrowArray* out_array);

/// Builds a FixedSizeList ArrowArray wrapping a flat primitive child array.
void make_fixed_size_list_array(int64_t list_length,
                                ArrowArray&& child_array,
                                ArrowArray* out_array);

/// Builds a Struct ("+s") ArrowArray owning the given child arrays.
void make_struct_array(int64_t num_rows,
                       std::vector<ArrowArray>&& children,
                       ArrowArray* out_array);

}  // namespace streamledger::arrow

#endif  // __cplusplus
#endif  // STREAMLEDGER_ARROW_C_ABI_H
