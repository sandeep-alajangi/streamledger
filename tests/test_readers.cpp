#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/c_api.h"
#include "streamledger/crc32.hpp"
#include "streamledger/shard_reader.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

namespace {

fs::path temp_file_path(const std::string& filename) {
  auto dir = fs::temp_directory_path() / "streamledger_test_readers";
  fs::create_directories(dir);
  return dir / filename;
}

}  // namespace

SL_TEST(crc32_ieee_check_vector) {
  const char* check = "123456789";
  const uint32_t crc = streamledger::Crc32::compute(check, 9);
  SL_EXPECT_EQ(crc, 0xCBF43926U);
}

SL_TEST(slshard_roundtrip_and_zero_copy_arrow_export) {
  const auto path = temp_file_path("roundtrip.slshard");
  constexpr uint64_t kRows = 256;
  constexpr uint32_t kDim = 16;

  std::vector<float> features(kRows * kDim);
  std::vector<int64_t> labels(kRows);
  for (uint64_t r = 0; r < kRows; ++r) {
    labels[r] = static_cast<int64_t>(r % 10);
    for (uint32_t c = 0; c < kDim; ++c) {
      features[r * kDim + c] = static_cast<float>(r * 100 + c) * 0.25F;
    }
  }

  streamledger::ShardWriter::write_float32_shard(path.string(), kRows, kDim, features, labels);

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  auto reader = streamledger::MmapShardReader::open(path.string(), /*verify_payload_crc=*/true);
  SL_EXPECT_EQ(reader->num_records(), kRows);
  SL_EXPECT_EQ(reader->feature_dim(), kDim);

  // Verify 64-byte alignment of mmap section offsets.
  SL_EXPECT_EQ(reader->header().features_offset % 64U, 0U);
  SL_EXPECT_EQ(reader->header().labels_offset % 64U, 0U);

  // Export slice [32, 96) as Arrow RecordBatch (Struct<FixedSizeList<float32, 16>, int64>).
  constexpr uint64_t kStart = 32;
  constexpr uint64_t kCount = 64;
  streamledger::arrow::ScopedArrowArray arr;
  streamledger::arrow::ScopedArrowSchema schema;
  reader->export_batch_arrow(kStart, kCount, arr.get(), schema.get());

  // Exact zero-copy virtual address equality check:
  // Arrow child[0] = FixedSizeList -> child[0] = flat float32 buffer[1]
  // Arrow child[1] = Int64 labels -> buffer[1]
  const void* expected_feat_ptr = reader->features_ptr(kStart);
  const void* expected_lbl_ptr = reader->labels_ptr(kStart);

  SL_EXPECT_EQ(arr.get()->length, static_cast<int64_t>(kCount));
  SL_EXPECT_EQ(arr.get()->n_children, 2);

  const ArrowArray* feat_list = arr.get()->children[0];
  const ArrowArray* feat_flat = feat_list->children[0];
  const ArrowArray* lbl_arr = arr.get()->children[1];

  SL_EXPECT_EQ(feat_flat->buffers[1], expected_feat_ptr);
  SL_EXPECT_EQ(lbl_arr->buffers[1], expected_lbl_ptr);

  // Close the reader BEFORE releasing the ArrowArray: refcounted MmapRegion
  // must keep virtual memory alive and readable under ASan!
  reader.reset();

  const auto* exported_feat = static_cast<const float*>(feat_flat->buffers[1]);
  const auto* exported_lbl = static_cast<const int64_t*>(lbl_arr->buffers[1]);
  for (uint64_t i = 0; i < kCount; ++i) {
    const uint64_t r = kStart + i;
    SL_EXPECT_EQ(exported_lbl[i], static_cast<int64_t>(r % 10));
    for (uint32_t c = 0; c < kDim; ++c) {
      SL_EXPECT_NEAR(exported_feat[i * kDim + c],
                     static_cast<float>(r * 100 + c) * 0.25F, 1e-6);
    }
  }

  // Release Arrow structs and assert zero live buffer/schema leaks.
  streamledger::arrow::release_array(arr.get());
  streamledger::arrow::release_schema(schema.get());
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  fs::remove(path);
}

SL_TEST(slshard_detects_payload_crc_corruption) {
  const auto path = temp_file_path("corrupt.slshard");
  std::vector<float> features(64, 1.5F);
  std::vector<int64_t> labels(8, 3);
  streamledger::ShardWriter::write_float32_shard(path.string(), 8, 8, features, labels);

  // Flip a single bit inside the features payload.
  {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(128);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x01;
    f.seekp(128);
    f.write(&b, 1);
  }

  SL_EXPECT_THROWS(streamledger::MmapShardReader::open(path.string(), true));
  fs::remove(path);
}

SL_TEST(slshard_rejects_unaligned_and_overlapping_headers) {
  const auto path = temp_file_path("bad_hdr.slshard");
  std::vector<float> features(8 * 4, 1.0F);
  std::vector<int64_t> labels(8, 2);
  streamledger::ShardWriter::write_float32_shard(path.string(), 8, 4, features, labels);

  auto rewrite_header = [&](auto mutator) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    streamledger::ShardHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    mutator(hdr);
    hdr.header_crc32 =
        streamledger::Crc32::compute(&hdr, offsetof(streamledger::ShardHeader, header_crc32));
    f.seekp(0);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.flush();
  };

  // Case 1: unaligned features_offset (not 64B aligned)
  rewrite_header([](streamledger::ShardHeader& h) { h.features_offset += 4; });
  SL_EXPECT_THROWS(streamledger::MmapShardReader::open(path.string(), false));

  // Case 2: overlapping features and labels sections
  streamledger::ShardWriter::write_float32_shard(path.string(), 8, 4, features, labels);
  rewrite_header([](streamledger::ShardHeader& h) { h.labels_offset = h.features_offset; });
  SL_EXPECT_THROWS(streamledger::MmapShardReader::open(path.string(), false));

  fs::remove(path);
}

SL_TEST(webdataset_tar_roundtrip_and_arrow_export) {
  const auto path = temp_file_path("samples.tar");
  std::vector<streamledger::WebDatasetTarWriter::SampleInput> inputs;
  for (int i = 0; i < 12; ++i) {
    streamledger::WebDatasetTarWriter::SampleInput s;
    s.key = "sample_" + std::to_string(i);
    s.payload_ext = "bin";
    s.payload.resize(static_cast<size_t>(17 + i * 13));
    for (size_t j = 0; j < s.payload.size(); ++j) {
      s.payload[j] = static_cast<uint8_t>((i * 31 + j) & 0xFFU);
    }
    s.label = i * 7;
    inputs.push_back(std::move(s));
  }

  streamledger::WebDatasetTarWriter::write_tar(path.string(), inputs);

  auto reader = streamledger::WebDatasetTarReader::open(path.string());
  SL_EXPECT_EQ(reader->num_samples(), 12U);

  // Verify single-sample zero-copy uint8 Arrow export points directly into mmap.
  {
    streamledger::arrow::ScopedArrowArray arr;
    streamledger::arrow::ScopedArrowSchema schema;
    reader->export_sample_arrow(5, arr.get(), schema.get());
    SL_EXPECT_EQ(arr.get()->buffers[1], reader->sample_payload_ptr(5));
    SL_EXPECT_EQ(arr.get()->length, static_cast<int64_t>(inputs[5].payload.size()));
    const auto* bytes = static_cast<const uint8_t*>(arr.get()->buffers[1]);
    SL_EXPECT_EQ(std::memcmp(bytes, inputs[5].payload.data(), inputs[5].payload.size()), 0);
  }

  // Verify batch RecordBatch export ("key", "payload", "label").
  {
    streamledger::arrow::ScopedArrowArray batch_arr;
    streamledger::arrow::ScopedArrowSchema batch_schema;
    reader->export_batch_arrow(2, 5, batch_arr.get(), batch_schema.get());
    SL_EXPECT_EQ(batch_arr.get()->length, 5);
    SL_EXPECT_EQ(batch_arr.get()->n_children, 3);
    const auto* lbls = static_cast<const int64_t*>(batch_arr.get()->children[2]->buffers[1]);
    for (int i = 0; i < 5; ++i) {
      SL_EXPECT_EQ(lbls[i], static_cast<int64_t>((2 + i) * 7));
    }
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  fs::remove(path);
}

SL_TEST(c_api_smoke_test) {
  const auto path = temp_file_path("c_api.slshard");
  std::vector<float> features(4 * 8, 2.0F);
  std::vector<int64_t> labels{1, 2, 3, 4};

  SL_EXPECT_EQ(sl_shard_write_f32(path.c_str(), 4, 8, features.data(), labels.data()), 0);
  SLShardReader* r = sl_shard_open(path.c_str(), 1);
  SL_EXPECT_TRUE(r != nullptr);
  SL_EXPECT_EQ(sl_shard_num_records(r), 4U);
  SL_EXPECT_EQ(sl_shard_feature_dim(r), 8U);

  ArrowArray arr{};
  ArrowSchema schema{};
  SL_EXPECT_EQ(sl_shard_export_features_arrow(r, 1, 2, &arr, &schema), 0);
  SL_EXPECT_EQ(reinterpret_cast<uintptr_t>(arr.buffers[1]),
               sl_shard_features_data_ptr(r, 1));
  arr.release(&arr);
  schema.release(&schema);

  sl_shard_close(r);
  SL_EXPECT_EQ(sl_live_arrow_buffers(), 0);
  SL_EXPECT_EQ(sl_live_arrow_schemas(), 0);
  fs::remove(path);
}

int main() {
  return streamledger::test::run_all_tests();
}
