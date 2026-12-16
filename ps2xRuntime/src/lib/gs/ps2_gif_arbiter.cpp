#include "runtime/gs/ps2_gif_arbiter.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>

extern std::atomic<bool> g_ps2Vu1StageAsync;
extern std::atomic<uint64_t> g_ps2GifMaxDrainSeq;
std::atomic<uint64_t> g_ps2GifArbiterMinSeq{std::numeric_limits<uint64_t>::max()};
std::atomic<bool> g_ps2GifArbiterDraining{false};

GifArbiter::GifArbiter(ProcessPacketFn processFn)
    : m_processFn(std::move(processFn))
{
}

bool GifArbiter::isImagePacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16u)
        return false;

    uint64_t tagLo = 0;
    std::memcpy(&tagLo, data, sizeof(tagLo));
    const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
    return flg == 2u;
}

void GifArbiter::submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes,
                        bool path2DirectHl, uint64_t sequence)
{
    if (!data || sizeBytes < 16 || !m_processFn)
        return;

    std::lock_guard<std::mutex> lock(m_mutex);
    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path2DirectHl = (pathId == GifPathId::Path2) && path2DirectHl;
    pkt.path3Image = (pathId == GifPathId::Path3) && isImagePacket(data, sizeBytes);
    pkt.sequence = sequence;
    pkt.offset = static_cast<uint32_t>(m_arena.size());
    pkt.size = sizeBytes;
    m_arena.insert(m_arena.end(), data, data + sizeBytes);
    m_queue.push_back(pkt);
    if (m_queue.size() == 1u)
        g_ps2GifArbiterMinSeq.store(pkt.sequence, std::memory_order_release);
    else if (pkt.sequence < g_ps2GifArbiterMinSeq.load(std::memory_order_relaxed))
        g_ps2GifArbiterMinSeq.store(pkt.sequence, std::memory_order_release);
}

namespace
{
    thread_local const GifArbiter *t_activeDrainArbiter = nullptr;
}

void GifArbiter::drain()
{
    if (!m_processFn || t_activeDrainArbiter == this)
        return;

    if (g_ps2Vu1StageAsync.load(std::memory_order_relaxed))
    {
        const uint64_t minSeq = g_ps2GifArbiterMinSeq.load(std::memory_order_acquire);
        if (minSeq == std::numeric_limits<uint64_t>::max())
            return;
        if (minSeq > g_ps2GifMaxDrainSeq.load(std::memory_order_acquire))
            return;
    }

    // ProcessPacketFn can submit packets and call drain() again. A nested call
    // on the same thread returns immediately, while concurrent callers serialize
    // under m_mutex so m_drainQueue / m_drainArena are never touched by two threads.
    bool ownsDrain = false;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_draining || m_queue.empty())
            return;
        const uint64_t maxSeq = g_ps2GifMaxDrainSeq.load(std::memory_order_acquire);
        if (maxSeq != std::numeric_limits<uint64_t>::max())
        {
            bool anyReady = false;
            for (const GifArbiterPacket &pkt : m_queue)
            {
                if (pkt.sequence <= maxSeq)
                {
                    anyReady = true;
                    break;
                }
            }
            if (!anyReady)
                return;
        }
        m_draining = true;
        g_ps2GifArbiterDraining.store(true, std::memory_order_release);
        ownsDrain = true;
    }

    t_activeDrainArbiter = this;
    struct DrainGuard
    {
        GifArbiter &self;
        bool &ownsDrain;
        ~DrainGuard()
        {
            t_activeDrainArbiter = nullptr;
            if (ownsDrain)
            {
                std::lock_guard<std::mutex> lock(self.m_mutex);
                self.m_draining = false;
                g_ps2GifArbiterDraining.store(false, std::memory_order_release);
                ownsDrain = false;
            }
        }
    } drainGuard{*this, ownsDrain};

    // Bounded: a callback that submits forever must not spin here.
    const uint32_t maxPasses = g_ps2Vu1StageAsync.load(std::memory_order_relaxed) ? 64u : 4u;
    for (uint32_t pass = 0u; pass < maxPasses; ++pass)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_queue.empty())
            {
                g_ps2GifArbiterMinSeq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
                m_draining = false;
                g_ps2GifArbiterDraining.store(false, std::memory_order_release);
                ownsDrain = false;
                return;
            }
            const uint64_t maxSeq = g_ps2GifMaxDrainSeq.load(std::memory_order_acquire);
            if (maxSeq == std::numeric_limits<uint64_t>::max())
            {
                m_queue.swap(m_drainQueue);
                m_arena.swap(m_drainArena);
                g_ps2GifArbiterMinSeq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
            }
            else
            {
                bool anyReady = false;
                bool allReady = true;
                bool sawNotReady = false;
                bool contiguousPrefix = true;
                size_t prefixEnd = 0u;
                for (size_t i = 0u; i < m_queue.size(); ++i)
                {
                    if (m_queue[i].sequence <= maxSeq)
                    {
                        anyReady = true;
                        if (sawNotReady)
                            contiguousPrefix = false;
                        else
                            prefixEnd = i + 1u;
                    }
                    else
                    {
                        allReady = false;
                        sawNotReady = true;
                    }
                }
                if (!anyReady)
                {
                    m_draining = false;
                    g_ps2GifArbiterDraining.store(false, std::memory_order_release);
                    ownsDrain = false;
                    return;
                }
                if (allReady)
                {
                    m_queue.swap(m_drainQueue);
                    m_arena.swap(m_drainArena);
                    g_ps2GifArbiterMinSeq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
                }
                else if (contiguousPrefix)
                {
                    const uint32_t tailOffset = m_queue[prefixEnd].offset;
                    m_drainQueue.assign(m_queue.begin(), m_queue.begin() + static_cast<ptrdiff_t>(prefixEnd));
                    m_drainArena.assign(m_arena.begin(), m_arena.begin() + static_cast<ptrdiff_t>(tailOffset));
                    const size_t remainCount = m_queue.size() - prefixEnd;
                    const size_t remainBytes = m_arena.size() - tailOffset;
                    if (remainBytes != 0u && tailOffset != 0u)
                        std::memmove(m_arena.data(), m_arena.data() + tailOffset, remainBytes);
                    m_arena.resize(remainBytes);
                    uint64_t newMin = std::numeric_limits<uint64_t>::max();
                    for (size_t i = 0u; i < remainCount; ++i)
                    {
                        GifArbiterPacket pkt = m_queue[prefixEnd + i];
                        pkt.offset -= tailOffset;
                        if (pkt.sequence < newMin)
                            newMin = pkt.sequence;
                        m_queue[i] = pkt;
                    }
                    m_queue.resize(remainCount);
                    g_ps2GifArbiterMinSeq.store(newMin, std::memory_order_release);
                }
                else
                {
                    m_drainQueue.clear();
                    m_drainArena.clear();
                    size_t keepCount = 0u;
                    uint32_t keepArenaSize = 0u;
                    uint64_t newMin = std::numeric_limits<uint64_t>::max();
                    const size_t total = m_queue.size();
                    for (size_t i = 0u; i < total; ++i)
                    {
                        GifArbiterPacket pkt = m_queue[i];
                        const uint8_t *src = m_arena.data() + pkt.offset;
                        if (pkt.sequence <= maxSeq)
                        {
                            GifArbiterPacket ready = pkt;
                            ready.offset = static_cast<uint32_t>(m_drainArena.size());
                            m_drainArena.insert(m_drainArena.end(), src, src + pkt.size);
                            m_drainQueue.push_back(ready);
                        }
                        else
                        {
                            if (keepArenaSize != pkt.offset && pkt.size > 0u)
                                std::memmove(m_arena.data() + keepArenaSize, src, pkt.size);
                            pkt.offset = keepArenaSize;
                            keepArenaSize += pkt.size;
                            if (pkt.sequence < newMin)
                                newMin = pkt.sequence;
                            m_queue[keepCount++] = pkt;
                        }
                    }
                    m_queue.resize(keepCount);
                    m_arena.resize(keepArenaSize);
                    g_ps2GifArbiterMinSeq.store(newMin, std::memory_order_release);
                }
            }
        }

        if (m_drainQueue.size() > 1u)
        {
            const bool vu1Async = g_ps2Vu1StageAsync.load(std::memory_order_relaxed);
            std::stable_sort(m_drainQueue.begin(), m_drainQueue.end(),
                             [vu1Async](const GifArbiterPacket &a, const GifArbiterPacket &b)
                             {
                                 // Logical time first: a VIF1/VU1 packet keeps its
                                 // DIRECT and XGKICK output strictly ordered.
                                 if (a.sequence != b.sequence)
                                     return a.sequence < b.sequence;
                                 if (vu1Async && a.sequence != 0u)
                                     return false;
                                 // DIRECTHL cannot preempt PATH3 IMAGE transfers.
                                 if (a.path2DirectHl != b.path2DirectHl || a.path3Image != b.path3Image)
                                 {
                                     if (a.path3Image && b.path2DirectHl)
                                         return true;
                                     if (a.path2DirectHl && b.path3Image)
                                         return false;
                                 }
                                 return pathPriority(a.pathId) < pathPriority(b.pathId);
                             });
        }

        const uint8_t *const base = m_drainArena.data();
        const size_t count = m_drainQueue.size();
        for (size_t i = 0; i < count; ++i)
        {
            const GifArbiterPacket &pkt = m_drainQueue[i];
            if (pkt.size == 0u)
            {
                continue;
            }
            if (static_cast<size_t>(pkt.offset) + pkt.size > m_drainArena.size())
            {
                std::fprintf(stderr, "[gifarb] bad entry off=%u size=%u arena=%zu path=%u seq=%llu\n",
                             pkt.offset, pkt.size, m_drainArena.size(),
                             static_cast<unsigned>(pkt.pathId),
                             static_cast<unsigned long long>(pkt.sequence));
                continue;
            }
            m_processFn(base + pkt.offset, pkt.size);
        }
        m_drainQueue.clear();
        m_drainArena.clear();
    }
}

uint8_t GifArbiter::pathPriority(GifPathId id)
{
    return static_cast<uint8_t>(id);
}
