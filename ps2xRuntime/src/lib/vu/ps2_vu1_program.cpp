#include "ps2_vu1_program.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <utility>

#ifdef PS2X_VU_PROGRAM_EXTERN_INCLUDE
#include PS2X_VU_PROGRAM_EXTERN_INCLUDE
#endif

extern std::atomic<bool> g_gsFrontendTiming;
std::atomic<uint64_t> g_vu1ExactUpperCalls{0};

namespace ps2_vu_program
{
namespace
{
// Sorted by entry PC; the last element only terminates the table.
const Entry kEntries[] = {
#ifdef PS2X_VU_PROGRAM_INCLUDE
#include PS2X_VU_PROGRAM_INCLUDE
#endif
    {0xFFFFFFFFu, 0u, nullptr, nullptr, nullptr},
};

bool matches(const Entry &entry, const uint8_t *code, uint32_t codeSize)
{
    for (uint32_t index = 0; index < entry.footprintPairs; ++index)
    {
        const uint32_t offset = static_cast<uint32_t>(entry.footprint[index]) * 8u;
        uint64_t word;
        if (offset + 8u > codeSize)
            return false;
        std::memcpy(&word, code + offset, sizeof(word));
        if (word != entry.words[index])
            return false;
    }
    return true;
}

struct CacheSlot
{
    const uint8_t *code = nullptr;
    uint64_t generation = 0u;
    uint64_t epoch = 0u;
    Routine run = nullptr;
    bool valid = false;
};

std::atomic<uint64_t> g_epoch{0u};
}

void forgetRoutines()
{
    g_epoch.fetch_add(1u, std::memory_order_relaxed);
}

bool compiledWithBlockSyncKick()
{
#ifdef PS2X_VU_BLOCK_SYNC_KICK
    return true;
#else
    return false;
#endif
}

Routine find(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation)
{
    // Microcode changes far less often than routines are entered, so each
    // answer stands until the code generation moves on.
    thread_local std::array<CacheSlot, 2048> cache{};
    CacheSlot &slot = cache[(pc / 8u) & 2047u];
    const uint64_t epoch = g_epoch.load(std::memory_order_relaxed);
    if (slot.valid && slot.code == code && slot.generation == generation && slot.epoch == epoch)
        return slot.run;

    Routine routine = nullptr;
    const Entry *const begin = std::begin(kEntries);
    const Entry *const end = std::end(kEntries) - 1;
    const Entry *entry = std::lower_bound(begin, end, pc,
                                          [](const Entry &candidate, uint32_t value) { return candidate.pc < value; });
    for (; entry != end && entry->pc == pc; ++entry)
    {
        if (matches(*entry, code, codeSize))
        {
            routine = entry->run;
            break;
        }
    }
    slot = {code, generation, epoch, routine, true};
    return routine;
}

namespace
{
std::string &profileDirectory()
{
    static std::string directory = [] {
        const char *value = std::getenv("PS2_VU_PROGRAM_PROFILE");
        return std::string(value ? value : "");
    }();
    return directory;
}
}

void setProfileDirectory(std::string directory)
{
    profileDirectory() = std::move(directory);
}

namespace
{
constexpr uint32_t kMaxMissingReports = 16u;
std::atomic<uint32_t> g_missingReported{0u};
std::atomic<bool> g_missingOverflowed{false};
std::mutex g_missingMutex;
std::set<std::pair<uint64_t, uint32_t>> g_missingSeen;

uint64_t imageHash(const uint8_t *code, uint32_t codeSize)
{
    uint64_t hash = 14695981039346656037ull;
    for (uint32_t i = 0; i < codeSize; ++i)
        hash = (hash ^ code[i]) * 1099511628211ull;
    return hash;
}

// A program with no compiled routine still runs, in the interpreter, which is
// several times slower than the compiled one. Without this the only sign is a
// frame rate that drops in one scene. Reported once per image and entry, up to
// kMaxMissingReports, with the image id that PS2_VU_PROGRAM_PROFILE names the
// saved file after.
void reportMissing(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation)
{
    // A build with no compiled programs, such as the generic runtime's tests,
    // is not missing any.
    if (std::size(kEntries) <= 1u || g_missingOverflowed.load(std::memory_order_relaxed))
        return;
    // The image is hashed once per entry and microcode generation, as find()
    // answers once; a program that stays missing is looked up on every run.
    struct Seen
    {
        const uint8_t *code = nullptr;
        uint64_t generation = 0u;
        uint64_t epoch = 0u;
        uint32_t pc = 0u;
        bool valid = false;
    };
    thread_local std::array<Seen, 2048> recent{};
    Seen &slot = recent[(pc / 8u) & 2047u];
    const uint64_t epoch = g_epoch.load(std::memory_order_relaxed);
    if (slot.valid && slot.code == code && slot.generation == generation && slot.epoch == epoch &&
        slot.pc == pc)
        return;
    slot = {code, generation, epoch, pc, true};

    const uint64_t hash = imageHash(code, codeSize);
    const std::lock_guard lock(g_missingMutex);
    if (g_missingOverflowed.load(std::memory_order_relaxed) || !g_missingSeen.emplace(hash, pc).second)
        return;
    if (g_missingSeen.size() > kMaxMissingReports)
    {
        g_missingOverflowed.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "[VU1] more programs without a compiled routine; not reporting further ones\n");
        return;
    }
    g_missingReported.fetch_add(1u, std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[VU1] no compiled routine for the program reached at 0x%X (image %016llx): running it in the "
                 "interpreter, which is slower. PS2_VU_PROGRAM_PROFILE=<dir> saves it for compilation.\n",
                 pc, static_cast<unsigned long long>(hash));
}
}

uint32_t reportedMissingCount()
{
    return g_missingReported.load(std::memory_order_relaxed);
}

void forgetReportedMissing()
{
    {
        const std::lock_guard lock(g_missingMutex);
        g_missingSeen.clear();
        g_missingReported.store(0u, std::memory_order_relaxed);
        g_missingOverflowed.store(false, std::memory_order_relaxed);
    }
    forgetRoutines(); // each thread's recent answers are keyed by this epoch
}

void recordMissing(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation)
{
    reportMissing(code, codeSize, pc, generation);
    const std::string &directory = profileDirectory();
    if (directory.empty())
        return;
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    static std::set<std::pair<uint64_t, uint32_t>> recorded;
    const uint64_t hash = imageHash(code, codeSize);
    if (!recorded.emplace(hash, pc).second)
        return;
    char name[20];
    std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
    const std::filesystem::path root(directory);
    const std::filesystem::path image = root / (std::string("vu1-") + name + ".code");
    std::error_code error;
    std::filesystem::create_directories(root, error);
    if (!std::filesystem::exists(image, error))
        std::ofstream(image, std::ios::binary).write(reinterpret_cast<const char *>(code), codeSize);
    std::ofstream(root / "entries.txt", std::ios::app) << name << ' ' << std::hex << pc << '\n';
}

void noteJump(PS2Memory *memory, uint32_t target)
{
    if (!memory || profileDirectory().empty())
        return;
    // Once per target and microcode generation, as recordMissing hashes the
    // whole image.
    thread_local uint64_t seenGeneration = ~0ull;
    thread_local std::bitset<PS2_VU1_CODE_SIZE / 8u> seen;
    const uint64_t generation = memory->getVU1CodeGeneration();
    if (generation != seenGeneration)
    {
        seen.reset();
        seenGeneration = generation;
    }
    const uint32_t pair = (target / 8u) % seen.size();
    if (seen.test(pair))
        return;
    seen.set(pair);
    const uint8_t *code = memory->getVU1Code();
    if (!find(code, PS2_VU1_CODE_SIZE, target, generation))
        recordMissing(code, PS2_VU1_CODE_SIZE, target, generation);
}

void Access::pendVf(VU1Interpreter &vu, uint8_t reg, uint8_t lanes, uint64_t ready)
{
    auto *slot = ps2_vu_detail::allocateScheduledEntry(vu.m_vfWritePipeline, vu.m_activeVfWrites, ready);
    if (!slot)
        return;
    *slot = {};
    slot->valid = true;
    slot->readyCycle = ready;
    slot->sequence = ++vu.m_nextWriteSequence;
    slot->reg = reg;
    slot->laneMask = lanes;
    std::memcpy(slot->value.data(), vu.m_state.vf[reg], sizeof(slot->value));
    for (uint32_t component = 0; component < 4u; ++component)
        if ((lanes & lane(component)) != 0u)
        {
            vu.m_vfLatestWrite[reg][component] = slot->sequence;
            vu.m_vfReady[reg][component] = ready;
        }
}

void Access::pendVi(VU1Interpreter &vu, uint8_t reg, uint64_t ready)
{
    auto *slot = ps2_vu_detail::allocateScheduledEntry(vu.m_viWritePipeline, vu.m_activeViWrites, ready);
    if (!slot)
        return;
    *slot = {};
    slot->valid = true;
    slot->readyCycle = ready;
    slot->sequence = ++vu.m_nextWriteSequence;
    slot->reg = reg;
    slot->value = vu.m_state.vi[reg];
    vu.m_viLatestWrite[reg] = slot->sequence;
    vu.m_viReady[reg] = ready;
}

void Access::pendFlags(VU1Interpreter &vu, uint64_t issue, uint32_t mac, uint32_t status,
                       uint32_t sticky, uint32_t clip, uint8_t writes)
{
    const uint64_t ready = issue + VU1Interpreter::kFmacLatency;
    auto *slot = ps2_vu_detail::allocateScheduledEntry(vu.m_flagPipeline, vu.m_activeFlags, ready);
    if (!slot)
        return;
    *slot = {};
    slot->valid = true;
    slot->issueCycle = issue;
    slot->readyCycle = ready;
    slot->mac = mac;
    slot->status = status;
    slot->extraSticky = sticky;
    slot->clip = clip;
    slot->writesMac = (writes & 1u) != 0u;
    slot->writesStatus = (writes & 2u) != 0u;
    slot->writesSticky = (writes & 4u) != 0u;
    slot->writesClip = (writes & 8u) != 0u;
}

void Access::finish(VU1Interpreter &vu, uint64_t cycle, uint32_t workingClip, uint8_t backupReg,
                    int32_t backupValue, uint64_t pairs)
{
    vu.m_cycle = cycle;
    vu.m_state.cycles = cycle;
    vu.m_workingClip = workingClip;
    vu.m_viBranchBackupValid = backupReg != 0u;
    vu.m_viBranchBackupReg = backupReg;
    vu.m_viBranchBackupValue = backupValue;
    vu.m_compiledPairsExecuted += pairs;
}

Run::Run(VU1Interpreter &vu)
    : m_vu(vu), m_state(Access::state(vu)), m_data(Access::data(vu)),
      m_base(Access::cycle(vu)), m_generation(Access::codeGeneration(vu)),
      m_pcMask(Access::unit(vu) == Unit::VU1 ? 0x3FFFu : 0x0FFFu),
      m_dataMask(Access::unit(vu) == Unit::VU1 ? 0x3FF0u : 0x0FF0u),
      m_kickActive(Access::xgkickActive(vu)),
      m_kickFinishCycle(computeKickFinishCycle())
{
    // Drained on entry, so every ready cycle is now.
    m_backupValue = Access::branchBackup(vu, m_backupReg);
    m_workingClip = Access::workingClip(vu);
}

Run::PendingFlags *Run::exactUpper(uint32_t upper, uint32_t cycle, PendingFlags *flagTail)
{
    if (g_gsFrontendTiming.load(std::memory_order_relaxed))
        g_vu1ExactUpperCalls.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t fs = (upper >> 11u) & 31u, ft = (upper >> 16u) & 31u;
    const UpperInputs inputs{m_state.vf[fs], m_state.vf[ft], m_state.acc, m_state.i, m_state.q};
    m_upper = {};
    ps2_vu_detail::upper::computeUpper(upper, inputs, m_upper);
    if (m_upper.hasFmac)
        *flagTail++ = {cycle, 3u, m_upper.mac, spreadStatus(m_upper.sticky)};
    return flagTail;
}

bool Run::progressKick(uint32_t cycle, uint32_t nextPc)
{
    // A GIF callback sees the PC and clock the interpreter would show here.
    m_state.pc = nextPc;
    m_state.cycles = m_base + cycle;
    Access::progressXgkick(m_vu);
    if (Access::xgkickActive(m_vu))
        return true;
    if (Access::codeGeneration(m_vu) != m_generation)
        m_stale = true;
    return false;
}

uint32_t Run::computeKickFinishCycle() const
{
    if (!Access::xgkickActive(m_vu))
        return std::numeric_limits<uint32_t>::max();
    const auto &xk = Access::xgkick(m_vu);
    if (xk.currentTagEnd == 0u)
    {
        const uint32_t need = (xk.cycleCredit >= 2u) ? 0u : (2u - xk.cycleCredit);
        return m_kickCycle + need;
    }
    const uint32_t remBytes = (xk.currentTagEnd > xk.copiedBytes) ? (xk.currentTagEnd - xk.copiedBytes) : 0u;
    const uint32_t remQwords = (remBytes + 15u) / 16u;
    const uint32_t totalCreditNeeded = remQwords * 2u;
    const uint32_t delta = (totalCreditNeeded > xk.cycleCredit) ? (totalCreditNeeded - xk.cycleCredit) : 0u;
    return m_kickCycle + delta;
}

Run::SyncResult Run::syncKick(uint32_t targetCycle, uint32_t pc)
{
    auto &xk = Access::xgkick(m_vu);
    const uint32_t dataSize = Access::dataSize(m_vu);
    if (!xk.active || !m_data || dataSize == 0u)
        return {std::numeric_limits<uint32_t>::max(), xk.active};

    const auto failReserved = [&](uint32_t code) {
        m_state.pc = pc;
        m_state.cycles = m_base + m_kickCycle;
        Access::setCycle(m_vu, m_base + m_kickCycle);
        Access::reportReserved(m_vu, false, code);
        xk.active = false;
        m_stale = true;
    };

    const uint32_t dataMask = (dataSize & (dataSize - 1u)) == 0u ? (dataSize - 1u) : 0u;
    while (xk.active && m_kickCycle < targetCycle)
    {
        const uint32_t availCycles = targetCycle - m_kickCycle;
        if (xk.currentTagEnd == 0u)
        {
            const uint32_t need = (xk.cycleCredit >= 2u) ? 0u : (2u - xk.cycleCredit);
            if (availCycles < need)
            {
                xk.cycleCredit += availCycles;
                m_kickCycle = targetCycle;
                break;
            }
            m_kickCycle += need;
            xk.cycleCredit = (xk.cycleCredit + need) - 2u;

            if (xk.copiedBytes > Access::kXgkickBufferSize - 16u)
            {
                failReserved(0xFFFFFFFBu);
                break;
            }

            const uint32_t qwordOffset = xk.copiedBytes;
            const uint32_t rawSource = xk.sourceAddress + qwordOffset;
            const uint32_t source = dataMask != 0u ? (rawSource & dataMask) : (rawSource % dataSize);
            const uint32_t firstBytes = std::min(16u, dataSize - source);
            std::memcpy(xk.packet.data() + qwordOffset, m_data + source, firstBytes);
            if (firstBytes < 16u)
                std::memcpy(xk.packet.data() + qwordOffset + firstBytes, m_data, 16u - firstBytes);
            xk.copiedBytes += 16u;

            uint64_t tagLo = 0u;
            std::memcpy(&tagLo, xk.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u)
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                failReserved(0xFFFFFFF8u);
                break;
            }

            if (tagBytes > Access::kXgkickBufferSize - qwordOffset)
            {
                failReserved(0xFFFFFFFBu);
                break;
            }
            xk.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            xk.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (xk.currentTagEop)
                xk.totalBytes = xk.currentTagEnd;
        }
        else
        {
            if (xk.copiedBytes < xk.currentTagEnd)
            {
                if (xk.copiedBytes > Access::kXgkickBufferSize - 16u)
                {
                    failReserved(0xFFFFFFFBu);
                    break;
                }
                const uint32_t totalCredit = xk.cycleCredit + availCycles;
                const uint32_t maxQwords = totalCredit / 2u;
                const uint32_t tagRemBytes = xk.currentTagEnd - xk.copiedBytes;
                const uint32_t tagQwords = (tagRemBytes + 15u) / 16u;
                const uint32_t maxSafeQwords = (Access::kXgkickBufferSize - xk.copiedBytes) / 16u;
                const uint32_t qwordsToCopy = std::min({maxQwords, tagQwords, maxSafeQwords});
                if (qwordsToCopy == 0u)
                {
                    if (maxSafeQwords == 0u && maxQwords > 0u)
                    {
                        const uint32_t need = (xk.cycleCredit >= 2u) ? 0u : (2u - xk.cycleCredit);
                        m_kickCycle += need;
                        xk.cycleCredit = (xk.cycleCredit + need) - 2u;
                        failReserved(0xFFFFFFFBu);
                        break;
                    }
                    xk.cycleCredit += availCycles;
                    m_kickCycle = targetCycle;
                    break;
                }

                const uint32_t neededCredit = qwordsToCopy * 2u;
                const uint32_t cyclesUsed = (neededCredit > xk.cycleCredit) ? (neededCredit - xk.cycleCredit) : 0u;
                m_kickCycle += cyclesUsed;
                xk.cycleCredit = (xk.cycleCredit + cyclesUsed) - neededCredit;

                uint32_t dstOff = xk.copiedBytes;
                const uint32_t rawSource = xk.sourceAddress + dstOff;
                uint32_t src = dataMask != 0u ? (rawSource & dataMask) : (rawSource % dataSize);
                uint32_t rem = qwordsToCopy * 16u;
                while (rem > 0u)
                {
                    const uint32_t chunk = std::min(rem, dataSize - src);
                    std::memcpy(xk.packet.data() + dstOff, m_data + src, chunk);
                    dstOff += chunk;
                    rem -= chunk;
                    src = 0u;
                }
                xk.copiedBytes += qwordsToCopy * 16u;
            }
        }

        if (xk.copiedBytes >= xk.currentTagEnd)
        {
            if (xk.currentTagEop)
            {
                m_state.pc = pc;
                m_state.cycles = m_base + m_kickCycle;
                Access::setCycle(m_vu, m_base + m_kickCycle);
                Access::finishXgkick(m_vu);
                if (Access::codeGeneration(m_vu) != m_generation)
                    m_stale = true;
                break;
            }
            xk.currentTagEnd = 0u;
            xk.currentTagEop = false;
        }
    }

    return {computeKickFinishCycle(), xk.active};
}

Run::Clock Run::finishKick(uint32_t cycle, uint32_t target, uint32_t kickFinishCycle, uint32_t pc)
{
    while (Access::xgkickActive(m_vu) && !m_stale)
    {
        if (kickFinishCycle != std::numeric_limits<uint32_t>::max() && cycle < kickFinishCycle)
            cycle = kickFinishCycle;
        else
            ++cycle;
        const SyncResult res = syncKick(cycle, pc);
        kickFinishCycle = res.finishCycle;
        if (!res.active)
            break;
    }
    if (!m_stale && cycle < target)
        cycle = target;
    return {cycle, kickFinishCycle, Access::xgkickActive(m_vu)};
}

Run::Clock Run::stall(uint32_t cycle, uint32_t target, uint32_t pc, bool untilIdle)
{
    bool kicking = true;
    while (cycle < target || (untilIdle && kicking))
    {
        ++cycle;
        if (kicking)
            kicking = progressKick(cycle, pc);
    }
    return {cycle, m_kickFinishCycle, kicking};
}

Run::PendingFlags *Run::commitFlags(PendingFlags *head, PendingFlags *tail, uint32_t upTo)
{
    // Results queue in issue order, so the due ones come first and only the
    // last few cycles' can still be waiting.
    PendingFlags *end = tail;
    while (end != head && end[-1].issue + 4u > upTo)
        --end;
    if (end == head)
        return head;

    // Usually every one is an FMAC result: the last sets MAC and the current
    // status bits, and all of them add to the sticky bits. That loop vectorizes.
    uint32_t conditions = 0u, other = 0u;
    for (const PendingFlags *entry = head; entry != end; ++entry)
    {
        conditions |= entry->value | entry->sticky;
        other |= entry->writes ^ 3u;
    }
    if (other == 0u)
    {
        const uint32_t now = statusOf(end[-1].value);
        m_state.mac = end[-1].value;
        m_state.status = (m_state.status & 0xFF0u) | now | ((now | statusOf(conditions)) << 6u);
        return end;
    }

    // MAC and CLIP keep the last result; the sticky bits collect every FMAC
    // result until an FSSET, so status is folded once per run of those.
    uint32_t mac = m_state.mac, status = m_state.status, clip = m_state.clip;
    uint32_t current = 0u;
    conditions = 0u;
    bool pending = false;
    const auto fold = [&] {
        const uint32_t now = statusOf(current);
        status = (status & 0xFF0u) | now | ((now | statusOf(conditions)) << 6u);
        conditions = 0u;
        pending = false;
    };
    for (; head != end; ++head)
    {
        const PendingFlags &entry = *head;
        if ((entry.writes & 1u) != 0u)
            mac = entry.value;
        if ((entry.writes & 2u) != 0u)
        {
            current = entry.value;
            conditions |= entry.value | entry.sticky;
            pending = true;
        }
        if ((entry.writes & 4u) != 0u)
        {
            if (pending)
                fold();
            status = (status & 0x03Fu) | (entry.value & 0xFC0u);
            --m_fssetQueued;
        }
        if ((entry.writes & 8u) != 0u)
            clip = entry.value;
    }
    if (pending)
        fold();
    m_state.mac = mac;
    m_state.status = status;
    m_state.clip = clip;
    return head;
}

Run::FlagRange Run::makeRoom(PendingFlags *head, PendingFlags *tail, uint32_t cycle)
{
    // Only results from the last four cycles can still be pending.
    head = commitFlags(head, tail, cycle);
    const std::ptrdiff_t pending = tail - head;
    std::memmove(m_flags.data(), head, static_cast<size_t>(pending) * sizeof(PendingFlags));
    return {m_flags.data(), m_flags.data() + pending};
}

void Run::cancelSameCycle(PendingFlags *head, PendingFlags *tail, uint32_t cycle, uint32_t writes)
{
    // A later FSSET or FCSET in the same pair overrides that pair's result.
    for (; head != tail; ++head)
        if (head->issue == cycle)
            head->writes &= ~writes;
}

Run::PendingFlags *Run::commitQ(PendingFlags *head, PendingFlags *tail, uint32_t cycle)
{
    // Q and its D/I bits land after any flag result due in the same cycle.
    // FMAC results touch other status bits, so only an FSSET, which rewrites
    // the sticky D and I bits, has to be committed first.
    auto &fdiv = Access::fdiv(m_vu);
    if (!fdiv.valid || relative(fdiv.readyCycle) > cycle)
        return head;
    if (m_fssetQueued != 0u)
        head = commitFlags(head, tail, relative(fdiv.readyCycle));
    m_state.q = fdiv.value;
    const uint32_t currentDi = fdiv.statusDi & 0x30u;
    m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6u);
    fdiv = {};
    return head;
}

void Run::commitP(uint32_t cycle)
{
    // Oldest first. A slot freed early takes the next result, so after three
    // EFU operations in a row slot order is no longer issue order.
    auto &efu = Access::efu(m_vu);
    const bool swap = efu[0].valid && efu[1].valid && efu[1].readyCycle < efu[0].readyCycle;
    for (auto *entry : {&efu[swap ? 1 : 0], &efu[swap ? 0 : 1]})
        if (entry->valid && relative(entry->readyCycle) <= cycle)
        {
            m_state.p = entry->value;
            *entry = {};
        }
}

void Run::handBack()
{
    if (m_kickActive && m_cycle > m_kickCycle)
    {
        const SyncResult res = syncKick(m_cycle, m_state.pc);
        m_kickActive = res.active;
        m_kickFinishCycle = res.finishCycle;
    }
    m_flagHead = commitQ(m_flagHead, m_flagTail, m_cycle);
    commitP(m_cycle);
    m_flagHead = commitFlags(m_flagHead, m_flagTail, m_cycle);
    for (const PendingFlags *pending = m_flagHead; pending != m_flagTail; ++pending)
    {
        // Back into the interpreter's form: status bits and product conditions folded.
        const PendingFlags &entry = *pending;
        const bool fmac = (entry.writes & 3u) != 0u;
        const uint32_t status = fmac ? statusOf(entry.value) : (entry.writes & 4u) != 0u ? entry.value : 0u;
        Access::pendFlags(m_vu, m_base + entry.issue, fmac ? entry.value : 0u, status,
                          fmac ? statusOf(entry.sticky) : 0u, (entry.writes & 8u) != 0u ? entry.value : 0u,
                          static_cast<uint8_t>(entry.writes));
    }
    for (uint8_t reg = 1u; reg < 32u; ++reg)
    {
        // Lanes written by one pair share a result cycle and an entry.
        uint8_t done = 0u;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            const uint32_t ready = m_vfReady[reg][component];
            if (ready <= m_cycle || (done & lane(component)) != 0u)
                continue;
            uint8_t lanes = 0u;
            for (uint32_t other = component; other < 4u; ++other)
                if (m_vfReady[reg][other] == ready)
                    lanes |= lane(other);
            done |= lanes;
            Access::pendVf(m_vu, reg, lanes, m_base + ready);
        }
    }
    for (uint8_t reg = 1u; reg < 16u; ++reg)
        if (m_viReady[reg] > m_cycle)
            Access::pendVi(m_vu, reg, m_base + m_viReady[reg]);
    Access::finish(m_vu, m_base + m_cycle, m_workingClip, static_cast<uint8_t>(m_backupReg), m_backupValue,
                   m_pairs);
}

uint32_t Run::leave(uint32_t pc)
{
    m_state.pc = pc;
    handBack();
    m_finished = true;
    return pc;
}

uint32_t Run::leaveStale()
{
    // A branch or E bit issued by the last pair still takes effect after its delay slot.
    m_state.pc = m_stalePc;
    m_state.branchPending = m_staleBranch;
    if (m_staleBranch)
        m_state.branchTarget = m_staleTarget;
    m_state.branchDelay = 0u;
    m_state.ebit = m_staleEnding;
    handBack();
    m_finished = true;
    return m_stalePc;
}

uint32_t Run::end(uint32_t pc)
{
    if (m_kickActive && m_cycle > m_kickCycle)
    {
        const SyncResult res = syncKick(m_cycle, pc);
        m_kickActive = res.active;
        m_kickFinishCycle = res.finishCycle;
    }
    if (!Access::xgkickActive(m_vu) && !Access::fdiv(m_vu).valid &&
        !Access::efu(m_vu)[0].valid && !Access::efu(m_vu)[1].valid)
    {
        uint32_t finalCycle = m_cycle;
        if (m_flagHead != m_flagTail)
        {
            const uint32_t flagReady = m_flagTail[-1].issue + 4u;
            if (flagReady > finalCycle)
                finalCycle = flagReady;
        }
#if defined(__AVX2__)
        __m256i maxVec = _mm256_set1_epi32(static_cast<int32_t>(finalCycle));
        const __m256i *vfPtr = reinterpret_cast<const __m256i *>(m_vfReady.data());
        for (size_t chunk = 0u; chunk < 16u; ++chunk)
            maxVec = _mm256_max_epu32(maxVec, _mm256_loadu_si256(vfPtr + chunk));
        const __m256i *viPtr = reinterpret_cast<const __m256i *>(m_viReady.data());
        maxVec = _mm256_max_epu32(maxVec, _mm256_loadu_si256(viPtr));
        maxVec = _mm256_max_epu32(maxVec, _mm256_loadu_si256(viPtr + 1));
        const __m128i lo = _mm256_castsi256_si128(maxVec);
        const __m128i hi = _mm256_extracti128_si256(maxVec, 1);
        __m128i m128 = _mm_max_epu32(lo, hi);
        m128 = _mm_max_epu32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(2, 3, 0, 1)));
        m128 = _mm_max_epu32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(1, 0, 3, 2)));
        finalCycle = static_cast<uint32_t>(_mm_cvtsi128_si32(m128));
#else
        for (uint8_t reg = 1u; reg < 32u; ++reg)
        {
            const auto &lanes = m_vfReady[reg];
            for (uint32_t component = 0u; component < 4u; ++component)
            {
                if (lanes[component] > finalCycle)
                    finalCycle = lanes[component];
            }
        }
        for (uint8_t reg = 1u; reg < 16u; ++reg)
        {
            if (m_viReady[reg] > finalCycle)
                finalCycle = m_viReady[reg];
        }
#endif
        m_flagHead = commitFlags(m_flagHead, m_flagTail, finalCycle);
        m_state.pc = pc;
        Access::finish(m_vu, m_base + finalCycle, m_workingClip, 0u, 0, m_pairs);
        m_finished = m_ended = true;
        return pc;
    }
    m_state.pc = pc;
    handBack();
    m_finished = m_ended = true;
    return pc;
}

bool run(VU1Interpreter &vu, const uint8_t *code, uint32_t codeSize, uint64_t budgetEnd, Routine routine)
{
    Run program(vu);
    for (;;)
    {
        const uint32_t pc = routine(program, budgetEnd);
        if (program.finished())
            return program.ended();
        routine = find(code, codeSize, pc, program.generation());
        if (!routine)
        {
            if (Access::unit(vu) == Unit::VU1)
                recordMissing(code, codeSize, pc, program.generation());
            program.leave(pc);
            return false;
        }
    }
}
}
