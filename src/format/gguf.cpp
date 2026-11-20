#include "format/gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <limits>

namespace leaf::format {

namespace {

constexpr uint32_t kMaxArrayElems = 1u << 26;

struct Reader {
    const uint8_t * p;
    const uint8_t * end;
    bool ok = true;

    bool need(size_t n) {
        if (!ok || n > size_t(end - p)) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return *p++;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v;
        std::memcpy(&v, p, 4);
        p += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || n > size_t(end - p)) {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char *>(p), size_t(n));
        p += n;
        return s;
    }
};

MetaValue read_value(Reader & r, GgufType type, int depth) {
    MetaValue v;
    if (depth > 8) {
        r.ok = false;
        return v;
    }
    switch (type) {
        case GgufType::UINT8: v.kind = MetaValue::Kind::UInt; v.u = r.u8(); break;
        case GgufType::INT8: v.kind = MetaValue::Kind::Int; v.i = int8_t(r.u8()); break;
        case GgufType::UINT16: {
            v.kind = MetaValue::Kind::UInt;
            const uint32_t a = r.u8(), b = r.u8();
            v.u = uint16_t(a | (b << 8));
            break;
        }
        case GgufType::INT16: {
            v.kind = MetaValue::Kind::Int;
            const uint32_t a = r.u8(), b = r.u8();
            v.i = int16_t(uint16_t(a | (b << 8)));
            break;
        }
        case GgufType::UINT32: v.kind = MetaValue::Kind::UInt; v.u = r.u32(); break;
        case GgufType::INT32: v.kind = MetaValue::Kind::Int; v.i = int32_t(r.u32()); break;
        case GgufType::UINT64: v.kind = MetaValue::Kind::UInt; v.u = r.u64(); break;
        case GgufType::INT64: v.kind = MetaValue::Kind::Int; v.i = int64_t(r.u64()); break;
        case GgufType::FLOAT32: {
            v.kind = MetaValue::Kind::Float;
            const uint32_t bits = r.u32();
            float f;
            std::memcpy(&f, &bits, 4);
            v.f = f;
            break;
        }
        case GgufType::FLOAT64: {
            v.kind = MetaValue::Kind::Float;
            const uint64_t bits = r.u64();
            double d;
            std::memcpy(&d, &bits, 8);
            v.f = d;
            break;
        }
        case GgufType::BOOL: v.kind = MetaValue::Kind::Bool; v.b = r.u8() != 0; break;
        case GgufType::STRING: v.kind = MetaValue::Kind::String; v.str = r.str(); break;
        case GgufType::ARRAY: {
            v.kind = MetaValue::Kind::Array;
            v.array_type = GgufType(r.u32());
            const uint64_t n = r.u64();
            if (n > kMaxArrayElems) {
                r.ok = false;
                return v;
            }
            v.array.reserve(size_t(n));
            for (uint64_t i = 0; i < n && r.ok; ++i) {
                v.array.push_back(read_value(r, v.array_type, depth + 1));
            }
            break;
        }
        default:
            r.ok = false;
            break;
    }
    return v;
}

uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) / a * a;
}

}  // namespace

const char * tensor_type_name(TensorType type) {
    switch (type) {
        case TensorType::F32: return "F32";
        case TensorType::F16: return "F16";
        case TensorType::Q4_0: return "Q4_0";
        case TensorType::Q4_1: return "Q4_1";
        case TensorType::Q5_0: return "Q5_0";
        case TensorType::Q5_1: return "Q5_1";
        case TensorType::Q8_0: return "Q8_0";
        case TensorType::Q8_1: return "Q8_1";
        case TensorType::Q2_K: return "Q2_K";
        case TensorType::Q3_K: return "Q3_K";
        case TensorType::Q4_K: return "Q4_K";
        case TensorType::Q5_K: return "Q5_K";
        case TensorType::Q6_K: return "Q6_K";
        case TensorType::Q8_K: return "Q8_K";
        case TensorType::IQ2_XXS: return "IQ2_XXS";
        case TensorType::IQ2_XS: return "IQ2_XS";
        case TensorType::IQ3_XXS: return "IQ3_XXS";
        case TensorType::IQ1_S: return "IQ1_S";
        case TensorType::IQ4_NL: return "IQ4_NL";
        case TensorType::IQ3_S: return "IQ3_S";
        case TensorType::IQ2_S: return "IQ2_S";
        case TensorType::IQ4_XS: return "IQ4_XS";
        case TensorType::I8: return "I8";
        case TensorType::I16: return "I16";
        case TensorType::I32: return "I32";
        case TensorType::I64: return "I64";
        case TensorType::F64: return "F64";
        case TensorType::IQ1_M: return "IQ1_M";
        case TensorType::BF16: return "BF16";
    }
    return "?";
}

size_t tensor_type_block_elems(TensorType type) {
    switch (type) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
        case TensorType::I8:
        case TensorType::I16:
        case TensorType::I32:
        case TensorType::I64:
        case TensorType::F64:
            return 1;
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q8_1:
            return 32;
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::Q8_K:
        case TensorType::IQ2_XXS:
        case TensorType::IQ2_XS:
        case TensorType::IQ3_XXS:
        case TensorType::IQ1_S:
        case TensorType::IQ3_S:
        case TensorType::IQ2_S:
        case TensorType::IQ4_XS:
        case TensorType::IQ1_M:
            return 256;
        case TensorType::IQ4_NL:
            return 32;
    }
    return 1;
}

size_t tensor_type_block_bytes(TensorType type) {
    switch (type) {
        case TensorType::F32: return 4;
        case TensorType::F16: return 2;
        case TensorType::BF16: return 2;
        case TensorType::I8: return 1;
        case TensorType::I16: return 2;
        case TensorType::I32: return 4;
        case TensorType::I64: return 8;
        case TensorType::F64: return 8;
        case TensorType::Q4_0: return 18;
        case TensorType::Q4_1: return 20;
        case TensorType::Q5_0: return 22;
        case TensorType::Q5_1: return 24;
        case TensorType::Q8_0: return 34;
        case TensorType::Q8_1: return 36;
        case TensorType::Q2_K: return 84;
        case TensorType::Q3_K: return 110;
        case TensorType::Q4_K: return 144;
        case TensorType::Q5_K: return 176;
        case TensorType::Q6_K: return 210;
        case TensorType::Q8_K: return 292;
        case TensorType::IQ2_XXS: return 66;
        case TensorType::IQ2_XS: return 74;
        case TensorType::IQ3_XXS: return 98;
        case TensorType::IQ1_S: return 50;
        case TensorType::IQ4_NL: return 18;
        case TensorType::IQ3_S: return 110;
        case TensorType::IQ2_S: return 82;
        case TensorType::IQ4_XS: return 136;
        case TensorType::IQ1_M: return 56;
    }
    return 0;
}

size_t tensor_type_row_bytes(TensorType type, uint64_t row_elems) {
    const size_t be = tensor_type_block_elems(type);
    const size_t bb = tensor_type_block_bytes(type);
    return size_t((row_elems + be - 1) / be) * bb;
}

uint64_t TensorInfo::element_count() const {
    uint64_t n = 1;
    for (uint64_t d : dims) {
        n *= d;
    }
    return n;
}

size_t TensorInfo::byte_size() const {
    if (dims.empty()) {
        return 0;
    }
    const uint64_t rows = element_count() / dims[0];
    return tensor_type_row_bytes(type, dims[0]) * rows;
}

uint64_t MetaValue::as_u64(uint64_t fallback) const {
    switch (kind) {
        case Kind::UInt: return u;
        case Kind::Int: return i < 0 ? fallback : uint64_t(i);
        case Kind::Float: return uint64_t(f);
        case Kind::Bool: return b ? 1 : 0;
        default: return fallback;
    }
}

int64_t MetaValue::as_i64(int64_t fallback) const {
    switch (kind) {
        case Kind::UInt: return int64_t(u);
        case Kind::Int: return i;
        case Kind::Float: return int64_t(f);
        case Kind::Bool: return b ? 1 : 0;
        default: return fallback;
    }
}

double MetaValue::as_f64(double fallback) const {
    switch (kind) {
        case Kind::UInt: return double(u);
        case Kind::Int: return double(i);
        case Kind::Float: return f;
        case Kind::Bool: return b ? 1.0 : 0.0;
        default: return fallback;
    }
}

bool MetaValue::as_bool(bool fallback) const {
    switch (kind) {
        case Kind::UInt: return u != 0;
        case Kind::Int: return i != 0;
        case Kind::Float: return f != 0.0;
        case Kind::Bool: return b;
        default: return fallback;
    }
}

const std::string & MetaValue::as_string() const {
    static const std::string empty;
    return kind == Kind::String ? str : empty;
}

std::unique_ptr<GgufFile> GgufFile::open(const std::string & path, std::string & error) {
    auto file = std::unique_ptr<GgufFile>(new GgufFile());
    file->path_ = path;

    file->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file->fd_ < 0) {
        error = "cannot open " + path + ": " + std::strerror(errno);
        return nullptr;
    }

    struct stat st {};
    if (::fstat(file->fd_, &st) != 0 || st.st_size <= 0) {
        error = "cannot stat " + path;
        ::close(file->fd_);
        file->fd_ = -1;
        return nullptr;
    }
    file->file_size_ = uint64_t(st.st_size);

    void * map = ::mmap(nullptr, size_t(file->file_size_), PROT_READ, MAP_PRIVATE, file->fd_, 0);
    if (map == MAP_FAILED) {
        error = "cannot map " + path + ": " + std::strerror(errno);
        ::close(file->fd_);
        file->fd_ = -1;
        return nullptr;
    }
    file->data_ = static_cast<const uint8_t *>(map);

    Reader r{file->data_, file->data_ + file->file_size_};
    if (r.u32() != 0x46554747) {  // 'GGUF'
        error = path + " is not a GGUF file";
        return nullptr;
    }
    const uint32_t version = r.u32();
    if (version < 2 || version > 3) {
        error = "unsupported GGUF version " + std::to_string(version);
        return nullptr;
    }
    const uint64_t tensor_count = r.u64();
    const uint64_t kv_count = r.u64();
    if (!r.ok || tensor_count > 100000 || kv_count > 100000) {
        error = "corrupt GGUF header";
        return nullptr;
    }

    for (uint64_t i = 0; i < kv_count && r.ok; ++i) {
        std::string key = r.str();
        const GgufType type = GgufType(r.u32());
        MetaValue value = read_value(r, type, 0);
        file->meta_.emplace(std::move(key), std::move(value));
    }

    file->tensors_.reserve(size_t(tensor_count));
    for (uint64_t i = 0; i < tensor_count && r.ok; ++i) {
        TensorInfo info;
        info.name = r.str();
        const uint32_t n_dims = r.u32();
        if (n_dims > 4) {
            r.ok = false;
            break;
        }
        info.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            info.dims[d] = r.u64();
        }
        info.type = TensorType(r.u32());
        info.offset = r.u64();
        file->tensors_.push_back(std::move(info));
    }
    if (!r.ok) {
        error = "corrupt GGUF metadata or tensor table";
        return nullptr;
    }

    uint64_t alignment = 32;
    if (const MetaValue * a = file->find("general.alignment")) {
        alignment = a->as_u64(32);
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        alignment = 32;
    }
    file->data_offset_ = align_up(uint64_t(r.p - file->data_), alignment);
    if (file->data_offset_ > file->file_size_) {
        error = "GGUF data offset out of range";
        return nullptr;
    }

    for (const TensorInfo & info : file->tensors_) {
        if (info.offset > file->file_size_ - file->data_offset_ ||
            info.byte_size() > file->file_size_ - file->data_offset_ - info.offset) {
            error = "tensor " + info.name + " extends past end of file";
            return nullptr;
        }
        file->tensor_index_.emplace(info.name, file->tensors_.size());
    }
    // Rebuild the index with the real positions.
    file->tensor_index_.clear();
    for (size_t i = 0; i < file->tensors_.size(); ++i) {
        file->tensor_index_.emplace(file->tensors_[i].name, i);
    }

    return file;
}

GgufFile::~GgufFile() {
    if (data_) {
        ::munmap(const_cast<uint8_t *>(data_), size_t(file_size_));
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

const MetaValue * GgufFile::find(const std::string & key) const {
    const auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

bool GgufFile::get_u64(const std::string & key, uint64_t & out) const {
    const MetaValue * v = find(key);
    if (!v) return false;
    out = v->as_u64();
    return true;
}

bool GgufFile::get_i64(const std::string & key, int64_t & out) const {
    const MetaValue * v = find(key);
    if (!v) return false;
    out = v->as_i64();
    return true;
}

bool GgufFile::get_f64(const std::string & key, double & out) const {
    const MetaValue * v = find(key);
    if (!v) return false;
    out = v->as_f64();
    return true;
}

bool GgufFile::get_str(const std::string & key, std::string & out) const {
    const MetaValue * v = find(key);
    if (!v || v->kind != MetaValue::Kind::String) return false;
    out = v->str;
    return true;
}

const TensorInfo * GgufFile::tensor(const std::string & name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace leaf::format
