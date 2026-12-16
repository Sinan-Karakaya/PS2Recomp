// Based on Blackline Interactive implementation
#include "runtime/ps2_memory.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
#include <immintrin.h>
#endif

extern std::atomic<bool> g_ps2Vu1StageAsync;
extern std::mutex g_ps2Path3MaskMutex;
extern std::atomic<bool> g_gsFrontendTiming;

std::atomic<uint64_t> g_vif1UnpackNanos{0};
std::atomic<uint64_t> g_vif1UnpackFastCalls{0};
std::atomic<uint64_t> g_vif1UnpackSlowCalls{0};
std::atomic<uint64_t> g_vif1MpgCalls{0};
std::atomic<uint64_t> g_vif1MpgSameCalls{0};

enum VIFCmd : uint8_t
{
    VIF_NOP = 0x00,
    VIF_STCYCL = 0x01,
    VIF_OFFSET = 0x02,
    VIF_BASE = 0x03,
    VIF_ITOP = 0x04,
    VIF_STMOD = 0x05,
    VIF_MSKPATH3 = 0x06,
    VIF_MARK = 0x07,
    VIF_FLUSHE = 0x10,
    VIF_FLUSH = 0x11,
    VIF_FLUSHA = 0x13,
    VIF_MSCAL = 0x14,
    VIF_MSCALF = 0x15,
    VIF_MSCNT = 0x17,
    VIF_STMASK = 0x20,
    VIF_STROW = 0x30,
    VIF_STCOL = 0x31,
    VIF_MPG = 0x4A,
    VIF_DIRECT = 0x50,
    VIF_DIRECTHL = 0x51,
};

namespace
{
    constexpr uint8_t kGifFmtImage = 2u;

    uint32_t gifImageQwcFromTag(const uint8_t *data, uint32_t sizeBytes)
    {
        if (!data || sizeBytes < 16u)
            return 0u;

        uint64_t tagLo = 0u;
        std::memcpy(&tagLo, data, sizeof(tagLo));
        const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
        if (flg != kGifFmtImage)
            return 0u;

        return static_cast<uint32_t>(tagLo & 0x7FFFu);
    }

    inline uint32_t extend16Lane(uint16_t raw, bool zeroExtend)
    {
        return zeroExtend
            ? static_cast<uint32_t>(raw)
            : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
    }

    inline uint32_t extend8Lane(uint8_t raw, bool zeroExtend)
    {
        return zeroExtend
            ? static_cast<uint32_t>(raw)
            : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
    }

    inline void extend16x4(const uint8_t *src, bool zeroExtend, uint8_t *dst)
    {
#if defined(__AVX2__) || defined(__SSE4_1__)
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
        const __m128i vec = zeroExtend ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), vec);
#else
        uint16_t raw[4];
        std::memcpy(raw, src, sizeof(raw));
        uint32_t out[4] = {
            extend16Lane(raw[0], zeroExtend),
            extend16Lane(raw[1], zeroExtend),
            extend16Lane(raw[2], zeroExtend),
            extend16Lane(raw[3], zeroExtend)};
        std::memcpy(dst, out, sizeof(out));
#endif
    }

    inline void extend8x4(const uint8_t *src, bool zeroExtend, uint8_t *dst)
    {
#if defined(__AVX2__) || defined(__SSE4_1__)
        uint32_t raw4 = 0u;
        std::memcpy(&raw4, src, sizeof(raw4));
        const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(raw4));
        const __m128i vec = zeroExtend ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), vec);
#else
        uint32_t out[4] = {
            extend8Lane(src[0], zeroExtend),
            extend8Lane(src[1], zeroExtend),
            extend8Lane(src[2], zeroExtend),
            extend8Lane(src[3], zeroExtend)};
        std::memcpy(dst, out, sizeof(out));
#endif
    }
}

void PS2Memory::processVIF0Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF0Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF0Data(const uint8_t *data, uint32_t sizeBytes)
{
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;
    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd = 0u;
        std::memcpy(&cmd, data + pos, sizeof(cmd));
        pos += 4u;

        const uint8_t opcode = static_cast<uint8_t>((cmd >> 24) & 0x7Fu);
        const uint16_t imm = static_cast<uint16_t>(cmd & 0xFFFFu);
        const uint8_t num = static_cast<uint8_t>((cmd >> 16) & 0xFFu);
        const bool irq = (cmd & 0x80000000u) != 0u;

        vif0_regs.code = cmd;
        vif0_regs.num = num;
        if (irq)
        {
            vif0_regs.stat |= (1u << 11);
            m_pendingVifInterrupts.fetch_or(0x1u, std::memory_order_relaxed);
        }

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif0_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            vif0_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif0_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif0_regs.mark = imm;
            vif0_regs.stat |= (1u << 6);
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4u > sizeBytes)
                break;
            std::memcpy(&vif0_regs.mask, data + pos, sizeof(vif0_regs.mask));
            pos += 4u;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.row, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.col, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            const uint32_t destAddr = static_cast<uint32_t>(imm & 0x1FFu) * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            uint32_t copyBytes = 0u;
            if (m_vu0Code && destAddr < PS2_VU0_CODE_SIZE && mpgBytes > 0u)
            {
                copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU0_CODE_SIZE)
                    copyBytes = PS2_VU0_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    std::memcpy(m_vu0Code + destAddr, data + pos, copyBytes);
                    markVU0CodeModified();
                }
            }

            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if ((opcode & 0x60u) == 0x60u)
        {
            const uint8_t vn = static_cast<uint8_t>((opcode >> 2) & 0x3u);
            const uint8_t vl = static_cast<uint8_t>(opcode & 0x3u);
            const int components = static_cast<int>(vn) + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3u) ? 4 : 16;
                break;
            default:
                break;
            }
            const int bitsPerVector = (vl == 3u && vn == 3u) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = static_cast<uint32_t>((bitsPerVector + 7) / 8);
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            uint32_t cl = vif0_regs.cycle & 0xFFu;
            uint32_t wl = (vif0_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;
            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }
            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3u) & ~3u;

            if (m_vu0Data && pos + totalBytes <= sizeBytes && vl == 0u)
            {
                uint32_t vuAddr = static_cast<uint32_t>(imm & 0x3FFu);
                if ((imm & 0x8000u) != 0u)
                    vuAddr = (vuAddr + (vif0_regs.tops & 0x3FFu)) & 0x3FFu;
                const uint8_t *srcBase = data + pos;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);
                    uint32_t destVec = (cl >= wl) ? ((vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu)
                                                  : ((vuAddr + writeIndex) & 0x3FFu);
                    const uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU0_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }
                    if (!sourceAvailable || srcIndex >= sourceVectorCount)
                        continue;
                    const uint8_t *srcVec = srcBase + srcIndex * bytesPerVector;
                    ++srcIndex;
                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu0Data + destOff, sizeof(lanes));
                    const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint32_t scalar = 0u;
                        std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                        lanes[c] = scalar;
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_vu0Data + destOff), _mm_loadu_si128(reinterpret_cast<const __m128i *>(lanes)));
                }
            }
            pos += totalBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            break;
        }
    }
}

void PS2Memory::processVIF1Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF1Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF1Data(const uint8_t *data, uint32_t sizeBytes)
{
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;

    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd;
        memcpy(&cmd, data + pos, 4);
        pos += 4;

        uint8_t opcode = (cmd >> 24) & 0x7F;
        uint16_t imm = cmd & 0xFFFF;
        uint8_t num = (cmd >> 16) & 0xFF;
        const bool irq = (cmd & 0x80000000u) != 0u;

        // Track most-recent command for VIFn_CODE emulation.
        vif1_regs.code = cmd;
        vif1_regs.num = num;
        if (irq)
        {
            vif1_regs.stat |= (1u << 11); // INT
            m_pendingVifInterrupts.fetch_or(0x2u, std::memory_order_relaxed);
        }

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif1_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_OFFSET)
        {
            // VIF double-buffer setup. OFFSET clears DBF and resets TOPS to BASE.
            // Do not rewrite BASE from the previous TOPS value.
            vif1_regs.ofst = imm & 0x3FFu;
            vif1_regs.tops = vif1_regs.base & 0x3FFu;
            vif1_regs.stat &= ~(1u << 7); // clear DBF
            continue;
        }
        else if (opcode == VIF_BASE)
        {
            // BASE only updates the base register. TOPS changes on OFFSET/MSCAL.
            vif1_regs.base = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            // ITOP VIFcode writes pending ITOPS; VU XITOP observes it after MSCAL/MSCNT.
            vif1_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif1_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MSKPATH3)
        {
            // VIF command docs: MSKPATH3 uses IMMEDIATE bit 15.
            bool unmasked = false;
            {
                std::unique_lock<std::mutex> maskLock(g_ps2Path3MaskMutex, std::defer_lock);
                if (g_ps2Vu1StageAsync.load(std::memory_order_acquire))
                    maskLock.lock();
                const bool wasMasked = m_path3Masked;
                m_path3Masked = (imm & 0x8000u) != 0u;
                unmasked = wasMasked && !m_path3Masked;
            }
            if (unmasked)
                flushMaskedPath3Packets();
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif1_regs.mark = imm;
            vif1_regs.stat |= (1u << 6); // MRK
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_MSCAL || opcode == VIF_MSCALF)
        {
            uint32_t startPC = (uint32_t)imm * 8u;

            // Values visible to the VU program for this MSCAL.
            // DobieStation semantics: ITOP = ITOPS; TOP = current TOPS;
            // then TOPS/DBF are prepared for the next buffer.
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vu1MscalCallback)
                m_vu1MscalCallback(startPC, runTop, runItop);
            continue;
        }
        else if (opcode == VIF_MSCNT)
        {
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vu1MscntCallback)
                m_vu1MscntCallback(runTop, runItop);
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4 > sizeBytes)
                break;
            uint32_t maskValue = 0;
            std::memcpy(&maskValue, data + pos, sizeof(maskValue));
            vif1_regs.mask = maskValue;
            pos += 4;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.row, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.col, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            uint32_t destAddr = (uint32_t)imm * 8u;
            // VIF MPG semantics: NUM==0 means 256 instructions (2048 bytes).
            // MPG payload is instruction-packed and should not be QW-aligned.
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            if (m_vu1Code && destAddr < PS2_VU1_CODE_SIZE && mpgBytes > 0)
            {
                uint32_t copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU1_CODE_SIZE)
                    copyBytes = PS2_VU1_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    if (m_vu1WriteBarrier)
                    {
                        m_vu1WriteBarrier(kVu1BarrierAll);
                    }
                    const bool unchanged = (std::memcmp(m_vu1Code + destAddr, data + pos, copyBytes) == 0);
                    if (g_gsFrontendTiming.load(std::memory_order_relaxed))
                    {
                        g_vif1MpgCalls.fetch_add(1u, std::memory_order_relaxed);
                        if (unchanged)
                            g_vif1MpgSameCalls.fetch_add(1u, std::memory_order_relaxed);
                    }
                    if (!unchanged)
                    {
                        std::memcpy(m_vu1Code + destAddr, data + pos, copyBytes);
                        markVU1CodeModified();
                    }
                }
            }
            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL)
        {
            uint32_t qwCount = imm;
            if (qwCount == 0)
                qwCount = 65536;
            const uint32_t availableQw = (sizeBytes - pos) / 16u;
            const bool truncated = qwCount > availableQw;
            if (qwCount > availableQw)
                qwCount = availableQw;

            if (qwCount > 0)
            {
                const bool directHl = (opcode == VIF_DIRECTHL);
                uint32_t consumedQw = 0u;
                if (m_vif1PendingPath2ImageQwc != 0u)
                {
                    // GIF image continuation consumes DIRECT payload, never VIFcodes.
                    consumedQw = std::min(m_vif1PendingPath2ImageQwc, qwCount);
                    std::vector<uint8_t> imagePacket(16u + consumedQw * 16u, 0u);
                    const uint64_t imageTag = static_cast<uint64_t>(consumedQw) |
                        ((consumedQw == m_vif1PendingPath2ImageQwc) ? (1ull << 15) : 0ull) |
                        (static_cast<uint64_t>(kGifFmtImage) << 58);
                    std::memcpy(imagePacket.data(), &imageTag, sizeof(imageTag));
                    std::memcpy(imagePacket.data() + 16u, data + pos, consumedQw * 16u);
                    submitGifPacket(GifPathId::Path2, imagePacket.data(),
                                    static_cast<uint32_t>(imagePacket.size()), true, directHl);
                    m_vif1PendingPath2ImageQwc -= consumedQw;
                }

                const uint32_t remainingQw = qwCount - consumedQw;
                const uint8_t *remainingData = data + pos + consumedQw * 16u;
                if (remainingQw != 0u)
                    submitGifPacket(GifPathId::Path2, remainingData, remainingQw * 16u, true, directHl);
                const uint32_t imageQw = gifImageQwcFromTag(remainingData, remainingQw * 16u);
                if (imageQw != 0u)
                {
                    const uint32_t inlineImageQw = remainingQw - 1u;
                    if (imageQw > inlineImageQw)
                    {
                        m_vif1PendingPath2ImageQwc = imageQw - inlineImageQw;
                        m_vif1PendingPath2DirectHl = directHl;
                    }
                }
            }

            pos += qwCount * 16;
            if (truncated)
            {
                pos = sizeBytes;
                break;
            }
            continue;
        }
        else if ((opcode & 0x60) == 0x60)
        {
            uint8_t vn = (opcode >> 2) & 0x3;
            uint8_t vl = opcode & 0x3;
            const bool maskEnable = (opcode & 0x10u) != 0u;
            int components = vn + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3) ? 4 : 16;
                break;
            default:
                break;
            }
            int bitsPerVector = (vl == 3 && vn == 3) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = (bitsPerVector + 7) / 8;
            // UNPACK semantics: NUM is 8-bit and NUM==0 means 256 vectors (writes).
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);

            // STCYCL controls write cycles for UNPACK.
            uint32_t cl = vif1_regs.cycle & 0xFFu;
            uint32_t wl = (vif1_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;

            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }

            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3) & ~3u;

            uint32_t vuAddr = (uint32_t)imm & 0x3FFu;
            if ((imm & 0x8000u) != 0u)
                vuAddr = (vuAddr + (vif1_regs.tops & 0x3FFu)) & 0x3FFu;

            const bool zeroExtend = (imm & 0x4000u) != 0u;

            if (m_vu1Data && totalBytes > 0 && pos + totalBytes <= sizeBytes)
            {
                if (m_vu1WriteBarrier)
                {
                    // Tops-relative UNPACK targets the buffer the next MSCAL will
                    // read; absolute writes can hit either buffer.
                    static const bool barrierAll = std::getenv("DQ8_VU1_BARRIER_ALL") != nullptr;
                    m_vu1WriteBarrier((!barrierAll && (imm & 0x8000u) != 0u)
                                          ? (vif1_regs.tops & 0x3FFu)
                                          : kVu1BarrierAll);
                }
                const bool timedUnpack = g_gsFrontendTiming.load(std::memory_order_relaxed);
                struct UnpackTimer
                {
                    bool active;
                    bool fast = false;
                    std::chrono::steady_clock::time_point start;
                    ~UnpackTimer()
                    {
                        if (!active)
                            return;
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count();
                        g_vif1UnpackNanos.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
                        (fast ? g_vif1UnpackFastCalls : g_vif1UnpackSlowCalls).fetch_add(1u, std::memory_order_relaxed);
                    }
                } unpackTimer{timedUnpack, false,
                              timedUnpack ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{}};

                const uint8_t *srcBase = data + pos;
                const uint32_t mode = vif1_regs.mode & 3u;
                if (!maskEnable && mode == 0u && (cl == wl || wl == 1u))
                {
                    const uint32_t stride = (cl == wl) ? 1u : cl;
                    if (vl == 0u && vn == 3u)
                    {
                        if (stride == 1u)
                        {
                            const uint32_t maxVec = PS2_VU1_DATA_SIZE / 16u;
                            const uint32_t firstCount = std::min(writeVectorCount, maxVec - vuAddr);
                            std::memcpy(m_vu1Data + vuAddr * 16u, srcBase, firstCount * 16u);
                            if (firstCount < writeVectorCount)
                            {
                                const uint32_t remCount = std::min(writeVectorCount - firstCount, maxVec);
                                std::memcpy(m_vu1Data, srcBase + firstCount * 16u, remCount * 16u);
                            }
                        }
                        else
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                                std::memcpy(m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u, srcBase + i * 16u, 16u);
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 0u && (vn == 1u || vn == 2u))
                    {
                        const uint32_t copyBytes = (vn == 1u) ? 8u : 12u;
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                        {
                            const uint32_t destOff = ((vuAddr + i * stride) & 0x3FFu) * 16u;
                            std::memcpy(m_vu1Data + destOff, srcBase + i * copyBytes, copyBytes);
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 1u && vn == 3u)
                    {
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            extend16x4(srcBase + i * 8u, zeroExtend,
                                       m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u);
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 1u && vn == 2u)
                    {
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                        {
                            uint16_t raw[3];
                            std::memcpy(raw, srcBase + i * 6u, sizeof(raw));
                            const uint32_t dst[3] = {
                                extend16Lane(raw[0], zeroExtend),
                                extend16Lane(raw[1], zeroExtend),
                                extend16Lane(raw[2], zeroExtend)};
                            std::memcpy(m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u, dst, sizeof(dst));
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 1u && vn == 1u)
                    {
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                        {
                            uint16_t raw[2];
                            std::memcpy(raw, srcBase + i * 4u, sizeof(raw));
                            const uint32_t dst[2] = {
                                extend16Lane(raw[0], zeroExtend),
                                extend16Lane(raw[1], zeroExtend)};
                            std::memcpy(m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u, dst, sizeof(dst));
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 2u && vn == 3u)
                    {
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            extend8x4(srcBase + i * 4u, zeroExtend,
                                      m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u);
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (vl == 2u && vn == 2u)
                    {
                        for (uint32_t i = 0u; i < writeVectorCount; ++i)
                        {
                            const uint8_t *raw = srcBase + i * 3u;
                            const uint32_t dst[3] = {
                                extend8Lane(raw[0], zeroExtend),
                                extend8Lane(raw[1], zeroExtend),
                                extend8Lane(raw[2], zeroExtend)};
                            std::memcpy(m_vu1Data + ((vuAddr + i * stride) & 0x3FFu) * 16u, dst, sizeof(dst));
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                }
                else if (maskEnable && mode == 0u && cl >= 1u && wl == 1u)
                {
                    const uint32_t mByte = vif1_regs.mask & 0xFFu;
                    if (mByte == 0x40u && vn == 2u && vl <= 2u)
                    {
                        const uint32_t row3 = vif1_regs.row[3];
                        if (vl == 0u)
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            {
                                uint32_t dst[4];
                                std::memcpy(dst, srcBase + i * 12u, 12u);
                                dst[3] = row3;
                                std::memcpy(m_vu1Data + ((vuAddr + i * cl) & 0x3FFu) * 16u, dst, sizeof(dst));
                            }
                        }
                        else if (vl == 1u)
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            {
                                uint16_t raw[3];
                                std::memcpy(raw, srcBase + i * 6u, sizeof(raw));
                                const uint32_t dst[4] = {
                                    extend16Lane(raw[0], zeroExtend),
                                    extend16Lane(raw[1], zeroExtend),
                                    extend16Lane(raw[2], zeroExtend),
                                    row3};
                                std::memcpy(m_vu1Data + ((vuAddr + i * cl) & 0x3FFu) * 16u, dst, sizeof(dst));
                            }
                        }
                        else
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            {
                                const uint8_t *raw = srcBase + i * 3u;
                                const uint32_t dst[4] = {
                                    extend8Lane(raw[0], zeroExtend),
                                    extend8Lane(raw[1], zeroExtend),
                                    extend8Lane(raw[2], zeroExtend),
                                    row3};
                                std::memcpy(m_vu1Data + ((vuAddr + i * cl) & 0x3FFu) * 16u, dst, sizeof(dst));
                            }
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                    if (mByte == 0x50u && vn == 1u && vl <= 1u)
                    {
                        const uint32_t row2 = vif1_regs.row[2];
                        const uint32_t row3 = vif1_regs.row[3];
                        if (vl == 0u)
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            {
                                uint32_t dst[4];
                                std::memcpy(dst, srcBase + i * 8u, 8u);
                                dst[2] = row2;
                                dst[3] = row3;
                                std::memcpy(m_vu1Data + ((vuAddr + i * cl) & 0x3FFu) * 16u, dst, sizeof(dst));
                            }
                        }
                        else
                        {
                            for (uint32_t i = 0u; i < writeVectorCount; ++i)
                            {
                                uint16_t raw[2];
                                std::memcpy(raw, srcBase + i * 4u, sizeof(raw));
                                const uint32_t dst[4] = {
                                    extend16Lane(raw[0], zeroExtend),
                                    extend16Lane(raw[1], zeroExtend),
                                    row2,
                                    row3};
                                std::memcpy(m_vu1Data + ((vuAddr + i * cl) & 0x3FFu) * 16u, dst, sizeof(dst));
                            }
                        }
                        unpackTimer.fast = true;
                        pos += totalBytes;
                        continue;
                    }
                }
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);

                    uint32_t destVec = 0;
                    if (cl >= wl)
                    {
                        destVec = (vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu;
                    }
                    else
                    {
                        destVec = (vuAddr + writeIndex) & 0x3FFu;
                    }

                    uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU1_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }

                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu1Data + destOff, sizeof(lanes));
                    uint32_t decompressed[4] = {lanes[0], lanes[1], lanes[2], lanes[3]};
                    bool decoded = false;

                    const uint8_t *srcVec = nullptr;
                    if (sourceAvailable && srcIndex < sourceVectorCount)
                    {
                        srcVec = srcBase + srcIndex * bytesPerVector;
                        ++srcIndex;
                        decoded = true;
                    }

                    auto extend16 = [&](uint16_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
                    };

                    auto extend8 = [&](uint8_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
                    };

                    bool handledFormat = true;
                    if (!decoded)
                    {
                        handledFormat = false;
                    }
                    else if (vl == 0u)
                    {
                        if (components == 1)
                        {
                            uint32_t scalar = 0;
                            std::memcpy(&scalar, srcVec, sizeof(scalar));
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint32_t scalar = 0;
                                std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                                decompressed[c] = scalar;
                            }
                        }
                    }
                    else if (vl == 1u)
                    {
                        if (components == 1)
                        {
                            uint16_t raw = 0;
                            std::memcpy(&raw, srcVec, sizeof(raw));
                            const uint32_t scalar = extend16(raw);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint16_t raw = 0;
                                std::memcpy(&raw, srcVec + c * 2u, sizeof(raw));
                                decompressed[c] = extend16(raw);
                            }
                        }
                    }
                    else if (vl == 2u)
                    {
                        if (components == 1)
                        {
                            const uint32_t scalar = extend8(srcVec[0]);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                decompressed[c] = extend8(srcVec[c]);
                            }
                        }
                    }
                    else if (vl == 3u && vn == 3u)
                    {
                        // V4-5: packed color-like format in a single 16-bit value.
                        uint16_t packed = 0;
                        std::memcpy(&packed, srcVec, sizeof(packed));
                        decompressed[0] = packed & 0x1Fu;
                        decompressed[1] = (packed >> 5) & 0x1Fu;
                        decompressed[2] = (packed >> 10) & 0x1Fu;
                        decompressed[3] = (packed >> 15) & 0x01u;
                    }
                    else
                    {
                        handledFormat = false;
                    }

                    // Unknown compressed format fallback: preserve legacy raw-copy behavior.
                    if (!handledFormat && decoded && !maskEnable && (vif1_regs.mode == 0u || vif1_regs.mode == 3u))
                    {
                        uint32_t copyBytes = (bytesPerVector < 16u) ? bytesPerVector : 16u;
                        std::memcpy(m_vu1Data + destOff, srcVec, copyBytes);
                        continue;
                    }

                    const bool canAdd = (vl != 3u || vn != 3u);
                    const uint32_t mode = vif1_regs.mode & 3u;
                    const uint32_t colIdx = (cyclePos > 3u) ? 3u : cyclePos;
                    const uint32_t maskCycle = (cyclePos > 3u) ? 3u : cyclePos;

                    for (uint32_t field = 0u; field < 4u; ++field)
                    {
                        uint32_t maskSpec = 0u;
                        if (maskEnable)
                        {
                            const uint32_t shift = ((maskCycle * 4u) + field) * 2u;
                            maskSpec = (vif1_regs.mask >> shift) & 0x3u;
                        }

                        // In fill-write cycles with suspended source reads, treat raw-data selections as row-fill.
                        if (!decoded && maskSpec == 0u)
                            maskSpec = 1u;

                        uint32_t writeVal = lanes[field];
                        if (maskSpec == 0u)
                        {
                            if (handledFormat)
                            {
                                writeVal = decompressed[field];
                                if (canAdd && (mode == 1u || mode == 2u))
                                {
                                    writeVal = writeVal + vif1_regs.row[field];
                                    if (mode == 2u)
                                        vif1_regs.row[field] = writeVal;
                                }
                            }
                        }
                        else if (maskSpec == 1u)
                        {
                            writeVal = vif1_regs.row[field];
                        }
                        else if (maskSpec == 2u)
                        {
                            writeVal = vif1_regs.col[colIdx];
                        }
                        else
                        {
                            continue; // write-protect
                        }

                        lanes[field] = writeVal;
                    }

                    std::memcpy(m_vu1Data + destOff, lanes, sizeof(lanes));
                }
            }
            pos += totalBytes;

            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            continue;
        }
    }
}
