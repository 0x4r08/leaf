#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace leaf::format {

enum class GgufType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
};

const char * tensor_type_name(TensorType type);
size_t tensor_type_block_elems(TensorType type);
size_t tensor_type_block_bytes(TensorType type);
size_t tensor_type_row_bytes(TensorType type, uint64_t row_elems);

struct MetaValue {
    enum class Kind { UInt, Int, Float, Bool, String, Array } kind = Kind::UInt;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string str;
    GgufType array_type = GgufType::UINT8;
    std::vector<MetaValue> array;

    uint64_t as_u64(uint64_t fallback = 0) const;
    int64_t as_i64(int64_t fallback = 0) const;
    double as_f64(double fallback = 0.0) const;
    bool as_bool(bool fallback = false) const;
    const std::string & as_string() const;
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    TensorType type = TensorType::F32;
    uint64_t offset = 0;

    uint64_t ne(size_t i) const { return i < dims.size() ? dims[i] : 1; }
    uint64_t element_count() const;
    size_t byte_size() const;
};

class GgufFile {
public:
    static std::unique_ptr<GgufFile> open(const std::string & path, std::string & error);

    ~GgufFile();
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    const MetaValue * find(const std::string & key) const;
    bool get_u64(const std::string & key, uint64_t & out) const;
    bool get_i64(const std::string & key, int64_t & out) const;
    bool get_f64(const std::string & key, double & out) const;
    bool get_str(const std::string & key, std::string & out) const;

    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    const TensorInfo * tensor(const std::string & name) const;

    const uint8_t * tensor_data(const TensorInfo & info) const {
        return data_ + data_offset_ + info.offset;
    }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t file_size() const { return file_size_; }
    const std::string & path() const { return path_; }

private:
    GgufFile() = default;

    std::string path_;
    int fd_ = -1;
    const uint8_t * data_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, MetaValue> meta_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

}  // namespace leaf::format
