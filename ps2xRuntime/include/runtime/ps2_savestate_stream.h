#pragma once

#if defined(DQ8_ENABLE_DEBUG_SAVESTATES)

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace ps2_savestate
{
    class Writer
    {
    public:
        void writeBytes(const void *data, size_t size)
        {
            if (size == 0)
                return;
            const auto *bytes = static_cast<const uint8_t *>(data);
            m_data.insert(m_data.end(), bytes, bytes + size);
        }

        template <typename T>
        void writePod(const T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            writeBytes(&value, sizeof(T));
        }

        void writeBool(bool value)
        {
            const uint8_t b = value ? 1u : 0u;
            writePod(b);
        }

        void writeString(const std::string &str)
        {
            const uint32_t len = static_cast<uint32_t>(str.size());
            writePod(len);
            if (len > 0)
                writeBytes(str.data(), len);
        }

        template <typename T>
        void writePodVector(const std::vector<T> &vec)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            const uint32_t count = static_cast<uint32_t>(vec.size());
            writePod(count);
            if (count > 0)
                writeBytes(vec.data(), static_cast<size_t>(count) * sizeof(T));
        }

        const std::vector<uint8_t> &data() const noexcept { return m_data; }
        std::vector<uint8_t> take() noexcept { return std::move(m_data); }

    private:
        std::vector<uint8_t> m_data;
    };

    class Reader
    {
    public:
        Reader(const uint8_t *data, size_t size) noexcept : m_data(data), m_size(size) {}

        bool ok() const noexcept { return m_ok; }
        size_t remaining() const noexcept { return m_ok && m_pos <= m_size ? (m_size - m_pos) : 0u; }

        bool readBytes(void *dst, size_t size)
        {
            if (!m_ok || size > m_size - m_pos)
            {
                m_ok = false;
                return false;
            }
            if (size > 0)
            {
                std::memcpy(dst, m_data + m_pos, size);
                m_pos += size;
            }
            return true;
        }

        template <typename T>
        bool readPod(T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            return readBytes(&value, sizeof(T));
        }

        bool readBool(bool &value)
        {
            uint8_t b = 0;
            if (!readPod(b))
                return false;
            value = (b != 0u);
            return true;
        }

        bool readString(std::string &str, uint32_t maxLen = 1u << 20)
        {
            uint32_t len = 0;
            if (!readPod(len) || len > maxLen || len > m_size - m_pos)
            {
                m_ok = false;
                return false;
            }
            str.resize(len);
            if (len > 0 && !readBytes(str.data(), len))
                return false;
            return true;
        }

        template <typename T>
        bool readPodVector(std::vector<T> &vec, uint32_t maxCount = 1u << 24)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            uint32_t count = 0;
            if (!readPod(count) || count > maxCount)
            {
                m_ok = false;
                return false;
            }
            const size_t byteSize = static_cast<size_t>(count) * sizeof(T);
            if (byteSize > m_size - m_pos)
            {
                m_ok = false;
                return false;
            }
            vec.resize(count);
            if (byteSize > 0 && !readBytes(vec.data(), byteSize))
                return false;
            return true;
        }

    private:
        const uint8_t *m_data = nullptr;
        size_t m_size = 0;
        size_t m_pos = 0;
        bool m_ok = true;
    };

    void saveSifState(Writer &writer);
    bool loadSifState(Reader &reader);
    void saveCdState(Writer &writer);
    bool loadCdState(Reader &reader);
    bool hasOpenMcFiles();
}

#endif // DQ8_ENABLE_DEBUG_SAVESTATES
