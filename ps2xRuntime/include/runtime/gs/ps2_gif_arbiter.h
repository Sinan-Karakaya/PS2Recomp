#ifndef PS2_GIF_ARBITER_H
#define PS2_GIF_ARBITER_H

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>

enum class GifPathId : uint8_t
{
    Path1 = 1,
    Path2 = 2,
    Path3 = 3,
};

// Packet metadata only: the bytes live in the arbiter's arena, so a drain
// window costs one growing buffer instead of one heap allocation per packet.
struct GifArbiterPacket
{
    GifPathId pathId = GifPathId::Path1;
    bool path2DirectHl = false;
    bool path3Image = false;
    uint64_t sequence = 0; // 0 = no logical time; ties sort by path priority
    uint32_t offset = 0;
    uint32_t size = 0;
};

class GifArbiter
{
public:
    using ProcessPacketFn = std::function<void(const uint8_t *, uint32_t)>;

    GifArbiter() = default;
    explicit GifArbiter(ProcessPacketFn processFn);

    void setProcessPacketFn(ProcessPacketFn fn) { m_processFn = std::move(fn); }

    // sequence == 0 keeps the historical behaviour: packets in the same drain
    // window are ordered by path priority. A non-zero sequence carries the
    // logical time of the VIF1/VU1 job that produced the packet.
    void submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes,
                bool path2DirectHl = false, uint64_t sequence = 0);

    void drain();
    bool empty() const { return m_queue.empty(); }

private:
    ProcessPacketFn m_processFn;
    // The EE submits path2/path3 while the VU1 stage submits path1, so the
    // live queue is guarded. drain() swaps it out and processes unlocked.
    std::mutex m_mutex;
    std::vector<GifArbiterPacket> m_queue;
    std::vector<uint8_t> m_arena;
    // A nested drain returns immediately; the outer loop pumps its packets.
    std::vector<GifArbiterPacket> m_drainQueue;
    std::vector<uint8_t> m_drainArena;
    bool m_draining = false;

    static bool isImagePacket(const uint8_t *data, uint32_t sizeBytes);
    static uint8_t pathPriority(GifPathId id);
};

#endif
