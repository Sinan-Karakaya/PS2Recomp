#include "MiniTest.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "runtime/ee_scheduler.h"
#include "Kernel/Stubs/CD.h"
#include "Kernel/Stubs/Helpers/CdDrive.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

using namespace ps2_syscalls;
using ps2_stubs::CdDrive;

namespace
{
    // Every wait in this file is bounded by this timeout, so a broken wake-up
    // fails a test instead of hanging the suite.
    constexpr auto kTimeout = std::chrono::seconds(5);

    constexpr uint32_t kCdDst = 0x50000u;
    constexpr uint32_t kCdDstOther = 0x52000u;
    constexpr uint32_t kCdLbn = 2u;
    constexpr uint32_t kCdSyncLbn = 1u;
    constexpr uint32_t kCdSectors = 1u;
    constexpr uint32_t kCdSectorBytes = 2048u;
    constexpr uint32_t kCdImageSectors = 8u;
    constexpr uint64_t kCdReadOffsetBytes = uint64_t{kCdLbn} * kCdSectorBytes;
    constexpr uint8_t kCdSentinel = 0xA5u;

    constexpr uint32_t K_CD_MAIN = 0x310000u;
    constexpr uint32_t K_CD_A = 0x310100u;
    constexpr uint32_t K_CD_A_RESUME = 0x310104u;
    constexpr uint32_t K_CD_B = 0x310200u;
    constexpr uint32_t K_HOST_MAIN = 0x311000u;

    // Byte the fake disc holds at absolute index `index`.
    uint8_t cdTestByte(uint64_t index)
    {
        // The (index >> 8) term breaks the 256-byte period, so no two sectors,
        // and no two 256-byte-aligned windows of the image, are equal.
        return static_cast<uint8_t>(index * 13u + (index >> 8) * 101u + 5u);
    }

    bool bytesMatchPattern(const uint8_t *bytes, uint64_t offset, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (bytes[i] != cdTestByte(offset + i))
            {
                return false;
            }
        }
        return true;
    }

    bool bytesAre(const uint8_t *bytes, size_t count, uint8_t value)
    {
        return std::all_of(bytes, bytes + count, [value](uint8_t b) { return b == value; });
    }

    int32_t cdReturnS32(const R5900Context *ctx)
    {
        return static_cast<int32_t>(getRegU32(ctx, 2));
    }

    // Holds a host read until the test opens it. Opening twice is harmless.
    class CdReadGate
    {
    public:
        void open()
        {
            if (!m_opened.exchange(true))
            {
                m_promise.set_value();
            }
        }

        // True once the gate opens; false if the timeout passes first.
        bool waitOpen() const
        {
            return m_future.wait_for(kTimeout) == std::future_status::ready;
        }

    private:
        std::promise<void> m_promise;
        std::shared_future<void> m_future = m_promise.get_future().share();
        std::atomic<bool> m_opened{false};
    };

    // Test stand-in for the EE completion queue. Tasks queued by the drive
    // worker run only when the test calls runNext(), on the test thread.
    class HostTaskQueue
    {
    public:
        CdDrive::Post post()
        {
            return [this](std::function<void()> task)
            {
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_tasks.push_back(std::move(task));
                }
                m_cv.notify_all();
            };
        }

        bool waitForTask()
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            return m_cv.wait_for(lock, kTimeout, [this] { return !m_tasks.empty(); });
        }

        // Number of posted tasks that have not run yet.
        size_t pending()
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            return m_tasks.size();
        }

        // Waits for the next posted task and runs it here. False on timeout.
        bool runNext()
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                if (!m_cv.wait_for(lock, kTimeout, [this] { return !m_tasks.empty(); }))
                {
                    return false;
                }
                task = std::move(m_tasks.front());
                m_tasks.pop_front();
            }
            task();
            return true;
        }

    private:
        std::mutex m_mutex;
        std::condition_variable m_cv;
        std::deque<std::function<void()>> m_tasks;
    };

    // Joins a thread when the scope ends, including when an exception leaves it.
    class JoinGuard
    {
    public:
        explicit JoinGuard(std::thread &thread) : m_thread(thread) {}

        ~JoinGuard()
        {
            if (m_thread.joinable())
            {
                m_thread.join();
            }
        }

        JoinGuard(const JoinGuard &) = delete;
        JoinGuard &operator=(const JoinGuard &) = delete;

    private:
        std::thread &m_thread;
    };

    // Read that fills the buffer with cdTestByte(index), optionally held by a gate.
    CdDrive::Read patternRead(CdReadGate *gate = nullptr)
    {
        return [gate](uint8_t *dst, size_t byteCount) -> int32_t
        {
            if (gate != nullptr && !gate->waitOpen())
            {
                return -1;
            }
            for (size_t i = 0; i < byteCount; ++i)
            {
                dst[i] = cdTestByte(i);
            }
            return 0;
        };
    }

    // Host reader for the runtime tests. Holds the read until the gate opens,
    // then returns `result` or the offset-derived pattern when result is 0.
    ps2_stubs::CdHostReader makeGatedReader(CdReadGate &gate, int32_t result)
    {
        return [&gate, result](const std::filesystem::path &, uint64_t offset, uint8_t *dst, size_t bytes) -> int32_t
        {
            if (!gate.waitOpen())
            {
                return -1;
            }
            if (result != 0)
            {
                return result;
            }
            for (size_t i = 0; i < bytes; ++i)
            {
                dst[i] = cdTestByte(offset + i);
            }
            return 0;
        };
    }

    struct CdTempDir
    {
        std::filesystem::path path;

        CdTempDir()
        {
            static std::atomic<uint32_t> counter{0};
            const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path()
                 / ("ps2recomp-cd-" + std::to_string(now) + "-" + std::to_string(counter.fetch_add(1)));
            std::filesystem::create_directories(path);
        }

        ~CdTempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    void writeCdImage(const std::filesystem::path &imagePath)
    {
        std::vector<uint8_t> image(static_cast<size_t>(kCdImageSectors) * kCdSectorBytes);
        for (size_t i = 0; i < image.size(); ++i)
        {
            image[i] = cdTestByte(i);
        }
        std::ofstream out(imagePath, std::ios::binary);
        out.write(reinterpret_cast<const char *>(image.data()), static_cast<std::streamsize>(image.size()));
    }

    // Runs last in a CdAsyncEnv: frees a blocked read, removes the test reader
    // and waits for the drive before the runtime is destroyed.
    class CdHostGuard
    {
    public:
        explicit CdHostGuard(CdReadGate &gate) : m_gate(gate) {}

        ~CdHostGuard()
        {
            m_gate.open();
            ps2_stubs::setCdHostReaderForTests(ps2_stubs::CdHostReader{});
            ps2_stubs::cdDriveQuiesce();
        }

        CdHostGuard(const CdHostGuard &) = delete;
        CdHostGuard &operator=(const CdHostGuard &) = delete;

    private:
        CdReadGate &m_gate;
    };

    struct CdAsyncEnv
    {
        CdTempDir dir;
        std::vector<uint8_t> rdram;
        R5900Context ctx{};
        CdReadGate gate;
        PS2Runtime runtime;
        CdHostGuard guard;

        CdAsyncEnv() : rdram(PS2_RAM_SIZE, 0), guard(gate)
        {
            const std::filesystem::path imagePath = dir.path / "disc.iso";
            writeCdImage(imagePath);

            PS2Runtime::IoPaths ioPaths;
            ioPaths.elfDirectory = dir.path;
            ioPaths.hostRoot = dir.path;
            ioPaths.cdRoot = dir.path;
            ioPaths.mcRoot = dir.path;
            ioPaths.cdImage = imagePath;
            PS2Runtime::setIoPaths(ioPaths);
        }
    };

    // Stops a run() that never returns, so the test fails instead of hanging.
    class RunWatchdog
    {
    public:
        explicit RunWatchdog(PS2Runtime &runtime)
            : m_thread([this, &runtime]
                       {
                           std::unique_lock<std::mutex> lock(m_mutex);
                           if (!m_cv.wait_for(lock, kTimeout, [this] { return m_finished; }))
                           {
                               m_timedOut = true;
                               runtime.requestStop();
                           }
                       })
        {
        }

        ~RunWatchdog()
        {
            finish();
        }

        RunWatchdog(const RunWatchdog &) = delete;
        RunWatchdog &operator=(const RunWatchdog &) = delete;

        // Returns true if the watchdog had to stop the run.
        bool finish()
        {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_finished = true;
            }
            m_cv.notify_all();
            if (m_thread.joinable())
            {
                m_thread.join();
            }
            return m_timedOut;
        }

    private:
        std::mutex m_mutex;
        std::condition_variable m_cv;
        bool m_finished = false;
        bool m_timedOut = false;
        std::thread m_thread;
    };

    // Shared between the guest functions of one scenario. Guest code runs on
    // the executor thread, so the test reads it only after run() returns.
    // Per-scenario choices for runCdWaiterScenario. The defaults are the
    // gated-seam scenario with a prober that reads the same sector.
    struct CdScenarioOptions
    {
        bool useSeam = true;     // false: leaves g_cdHostReader empty -> readHostRangeInto
        bool withProber = true;  // false: no thread B (requires useSeam == false, nothing opens the gate otherwise)
        uint32_t lbn = kCdLbn;
        uint32_t sectors = kCdSectors;
        uint32_t dst = kCdDst; // guest address; may be a KSEG alias
    };

    struct CdWaiterProbe
    {
        int threadA = 0;
        CdReadGate *gate = nullptr;
        bool breakRead = false;
        bool timedOut = false;

        // The read that thread A issues.
        uint32_t readLbn = kCdLbn;
        uint32_t readSectors = kCdSectors;
        uint32_t readDst = kCdDst;

        // Waiter (thread A, high priority).
        int32_t readReturn = -99;
        bool resumed = false;
        int32_t resumeReturn = -99;
        bool resumeDestPattern = false;
        bool resumeDestZero = false;
        bool resumeDestSentinel = false;
        bool guardBeforeIntact = false;
        bool guardAfterIntact = false;
        uint32_t streamAfter = 0;
        int32_t pollAfterWake = -99;
        int32_t errorAfterWake = -99;

        // Prober (thread B, low priority), runs while A is parked.
        bool proberRan = false;
        EeThreadStatus waiterStatus = EeThreadStatus::Dormant;
        EeWaitReason waiterReason = EeWaitReason::None;
        int32_t pollWhileBusy = -99;
        int32_t readWhileBusy = -99;
        bool busyReadChangedState = false;
        bool destSentinelWhileBusy = false;
        int32_t syncSWhileBusy = -99;
        int32_t breakReturn = -99;

    };

    CdWaiterProbe gCdProbe;

    struct HostProbe
    {
        std::thread::id guestThread;
        std::thread::id taskThread;
        int taskRuns = 0;
    };

    HostProbe gHostProbe;
    std::thread gHostPoster;

    void cdMainExit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        ExitThread(rdram, ctx, runtime);
    }

    // High-priority waiter: starts a read, then parks in sceCdSync(0).
    void cdWaiterA(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        SET_GPR_U32(ctx, 4, gCdProbe.readLbn);
        SET_GPR_U32(ctx, 5, gCdProbe.readSectors);
        SET_GPR_U32(ctx, 6, gCdProbe.readDst);
        ps2_stubs::sceCdRead(rdram, ctx, runtime);
        gCdProbe.readReturn = cdReturnS32(ctx);

        SET_GPR_U32(ctx, 4, 0u);
        // The game's wrapper sets pc to its return address before the stub.
        ctx->pc = K_CD_A_RESUME;
        ps2_stubs::sceCdSync(rdram, ctx, runtime);
    }

    // Runs when A wakes: the read has completed and the drive is idle.
    void cdWaiterAResume(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        gCdProbe.resumed = true;
        gCdProbe.resumeReturn = cdReturnS32(ctx);
        const size_t bytes = size_t{gCdProbe.readSectors} * kCdSectorBytes;
        const uint64_t off = uint64_t{gCdProbe.readLbn} * kCdSectorBytes;
        const uint32_t dstOffset = gCdProbe.readDst & PS2_RAM_MASK;
        const uint8_t *dst = rdram + dstOffset;
        gCdProbe.resumeDestPattern = bytesMatchPattern(dst, off, bytes);
        gCdProbe.resumeDestZero = bytesAre(dst, bytes, 0u);
        gCdProbe.resumeDestSentinel = bytesAre(dst, bytes, kCdSentinel);
        // The 64 bytes on each side of the destination must be untouched.
        gCdProbe.guardBeforeIntact = bytesAre(dst - 64, 64, kCdSentinel);
        gCdProbe.guardAfterIntact = bytesAre(dst + bytes, 64, kCdSentinel);
        gCdProbe.streamAfter = ps2_stubs::getCdDebugSnapshot().streamingLbn;

        SET_GPR_U32(ctx, 4, 1u);
        ps2_stubs::sceCdSync(rdram, ctx, runtime);
        gCdProbe.pollAfterWake = cdReturnS32(ctx);

        ps2_stubs::sceCdGetError(rdram, ctx, runtime);
        gCdProbe.errorAfterWake = cdReturnS32(ctx);

        ctx->pc = 0u;
        runtime->requestStop();
    }

    // Low-priority prober: runs while A is parked and the gate is still closed.
    void cdProberB(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        gCdProbe.proberRan = true;
        const GuestThread *waiter = runtime->eeScheduler().thread(gCdProbe.threadA);
        gCdProbe.waiterStatus = waiter ? waiter->status : EeThreadStatus::Dormant;
        gCdProbe.waiterReason = waiter ? waiter->wait.reason : EeWaitReason::None;

        SET_GPR_U32(ctx, 4, 1u);
        ps2_stubs::sceCdSync(rdram, ctx, runtime);
        gCdProbe.pollWhileBusy = cdReturnS32(ctx);

        gCdProbe.destSentinelWhileBusy = bytesAre(rdram + kCdDst, kCdSectorBytes, kCdSentinel);

        // A refused read must not touch the stream position or the buffer.
        const uint32_t streamBefore = ps2_stubs::getCdDebugSnapshot().streamingLbn;
        SET_GPR_U32(ctx, 4, kCdLbn + 3u);
        SET_GPR_U32(ctx, 5, kCdSectors);
        SET_GPR_U32(ctx, 6, kCdDstOther);
        ps2_stubs::sceCdRead(rdram, ctx, runtime);
        gCdProbe.readWhileBusy = cdReturnS32(ctx);
        const uint32_t streamAfter = ps2_stubs::getCdDebugSnapshot().streamingLbn;
        gCdProbe.busyReadChangedState = streamAfter != streamBefore ||
                                        !bytesAre(rdram + kCdDstOther, kCdSectorBytes, kCdSentinel);

        SET_GPR_U32(ctx, 4, 0u);
        ps2_stubs::sceCdSyncS(rdram, ctx, runtime);
        gCdProbe.syncSWhileBusy = cdReturnS32(ctx);

        if (gCdProbe.breakRead)
        {
            ps2_stubs::sceCdBreak(rdram, ctx, runtime);
            gCdProbe.breakReturn = cdReturnS32(ctx);
        }

        gCdProbe.gate->open();
        ctx->pc = 0u;
    }

    // Main thread for B5: a read with the gate closed, then the thread ends the run.
    void cdStartReadAndStop(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        SET_GPR_U32(ctx, 4, kCdLbn);
        SET_GPR_U32(ctx, 5, kCdSectors);
        SET_GPR_U32(ctx, 6, kCdDst);
        ps2_stubs::sceCdRead(rdram, ctx, runtime);
        gCdProbe.readReturn = cdReturnS32(ctx);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    // Main thread for C: posts a host completion from another OS thread.
    void hostMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        gHostProbe.guestThread = std::this_thread::get_id();
        gHostPoster = std::thread([runtime]
                                  {
                                      runtime->eeScheduler().postHostCompletion([runtime]
                                                                                {
                                                                                    gHostProbe.taskThread = std::this_thread::get_id();
                                                                                    ++gHostProbe.taskRuns;
                                                                                    runtime->requestStop();
                                                                                });
                                  });
        ExitThread(rdram, ctx, runtime);
    }

    // Starts a waiter (A) and a prober (B) on the same scheduler, with B able to
    // run only once A has parked. Returns when run() ends.
    void runCdWaiterScenario(CdAsyncEnv &env, bool breakRead, int32_t readerResult,
                             const CdScenarioOptions &options = CdScenarioOptions{})
    {
        gCdProbe = CdWaiterProbe{};
        gCdProbe.gate = &env.gate;
        gCdProbe.breakRead = breakRead;
        gCdProbe.readLbn = options.lbn;
        gCdProbe.readSectors = options.sectors;
        gCdProbe.readDst = options.dst;

        // The destination plus 64 guard bytes on each side is sentinel-filled, so
        // a write outside the bytes read shows up. For up to two sectors this
        // window ends before kCdDstOther, so the two regions do not overlap.
        const uint32_t dstOffset = options.dst & PS2_RAM_MASK;
        const size_t dstBytes = size_t{options.sectors} * kCdSectorBytes;
        std::memset(env.rdram.data() + dstOffset - 64, kCdSentinel, dstBytes + 128);
        std::memset(env.rdram.data() + kCdDstOther, kCdSentinel, kCdSectorBytes);
        if (options.useSeam)
        {
            ps2_stubs::setCdHostReaderForTests(makeGatedReader(env.gate, readerResult));
        }
        else
        {
            // Empty seam: the async read goes through readHostRangeInto.
            ps2_stubs::setCdHostReaderForTests(ps2_stubs::CdHostReader{});
        }

        env.runtime.registerFunction(K_CD_MAIN, cdMainExit);
        env.runtime.registerFunction(K_CD_A, cdWaiterA);
        env.runtime.registerFunction(K_CD_A_RESUME, cdWaiterAResume);
        env.runtime.registerFunction(K_CD_B, cdProberB);

        EeScheduler &ee = env.runtime.eeScheduler();
        env.ctx.pc = K_CD_MAIN;
        ee.reset(env.rdram.data(), env.ctx);
        gCdProbe.threadA = ee.createThread(EeThreadCreateParams{0u, K_CD_A, 0x30000u, 0x800u, 0u, 5, 0u});
        const int threadB = options.withProber
                                ? ee.createThread(EeThreadCreateParams{0u, K_CD_B, 0x32000u, 0x800u, 0u, 10, 0u})
                                : -1;
        ee.startThread(gCdProbe.threadA, 0u, env.ctx, false);
        if (options.withProber)
        {
            ee.startThread(threadB, 0u, env.ctx, false);
        }

        RunWatchdog watchdog(env.runtime);
        ee.run();
        gCdProbe.timedOut = watchdog.finish();
    }
}

void register_ps2_cd_drive_tests()
{
    MiniTest::Case("CdDrive", [](TestCase &tc)
    {
        tc.Run("completion is delivered only when the EE thread runs the posted task", [](TestCase &t)
        {
            HostTaskQueue queue;
            CdDrive drive;
            int doneCalls = 0;
            int32_t doneError = 99;
            bool doneAborted = true;
            std::vector<uint8_t> doneData;

            const bool started = drive.start(64, patternRead(), queue.post(),
                [&](int32_t error, const uint8_t *data, size_t byteCount, bool aborted)
                {
                    ++doneCalls;
                    doneError = error;
                    doneAborted = aborted;
                    doneData.assign(data, data + byteCount);
                });
            t.IsTrue(started, "an idle drive accepts a command");
            t.IsTrue(drive.busy(), "the drive is busy while the command is in flight");
            t.IsTrue(queue.waitForTask(), "the worker posts the completion");
            t.Equals(doneCalls, 0, "Done must not run before the posted task executes");
            t.IsTrue(drive.busy(), "the drive stays busy while the completion waits in the queue");

            t.IsTrue(queue.runNext(), "the posted task runs on the EE thread");
            t.Equals(doneCalls, 1, "Done runs exactly once");
            t.Equals(doneError, 0, "a successful read completes with 0");
            t.IsFalse(doneAborted, "no abort was requested");
            t.IsTrue(doneData.size() == size_t{64} && bytesMatchPattern(doneData.data(), 0, 64),
                     "Done receives the bytes the Read produced");
            t.IsFalse(drive.busy(), "the drive is idle after Done");
        });

        tc.Run("a second start while busy is refused without side effects", [](TestCase &t)
        {
            CdReadGate gate;
            HostTaskQueue queue;
            CdDrive drive;
            int doneCalls = 0;
            bool refusedReadRan = false;
            const auto onDone = [&doneCalls](int32_t, const uint8_t *, size_t, bool) { ++doneCalls; };

            t.IsTrue(drive.start(64, patternRead(&gate), queue.post(), onDone), "the first command is accepted");
            const uint64_t serialBusy = drive.serial();
            const bool second = drive.start(64,
                [&refusedReadRan](uint8_t *, size_t) -> int32_t
                {
                    refusedReadRan = true;
                    return 0;
                },
                queue.post(), onDone);
            t.IsFalse(second, "a start while the drive is busy returns false");
            t.IsTrue(drive.serial() == serialBusy, "a refused start does not advance the command serial");

            gate.open();
            t.IsTrue(queue.runNext(), "the accepted command completes");
            t.Equals(doneCalls, 1, "only the accepted command reaches Done");
            t.IsFalse(refusedReadRan, "the refused Read never runs");
            t.IsFalse(drive.busy(), "the drive is idle after the accepted command");
        });

        tc.Run("an exception in Read completes with error -1 and a zeroed buffer", [](TestCase &t)
        {
            HostTaskQueue queue;
            CdDrive drive;
            int32_t doneError = 99;
            int doneCalls = 0;
            std::vector<uint8_t> doneData;

            t.IsTrue(drive.start(64,
                         [](uint8_t *dst, size_t byteCount) -> int32_t
                         {
                             std::memset(dst, 0x77, byteCount);
                             throw std::runtime_error("host read failed");
                         },
                         queue.post(),
                         [&](int32_t error, const uint8_t *data, size_t byteCount, bool)
                         {
                             ++doneCalls;
                             doneError = error;
                             doneData.assign(data, data + byteCount);
                         }),
                     "the command is accepted");
            t.IsTrue(queue.runNext(), "the completion is posted and runs");
            t.Equals(doneCalls, 1, "Done runs once");
            t.Equals(doneError, -1, "an exception in Read reports error -1");
            t.IsTrue(doneData.size() == size_t{64} && bytesAre(doneData.data(), doneData.size(), 0u),
                     "the buffer handed to Done is zeroed after an exception");
        });

        tc.Run("a negative Read result reaches Done unchanged", [](TestCase &t)
        {
            HostTaskQueue queue;
            CdDrive drive;
            int32_t doneError = 0;
            bool doneAborted = true;

            t.IsTrue(drive.start(16,
                         [](uint8_t *, size_t) -> int32_t { return -5; },
                         queue.post(),
                         [&](int32_t error, const uint8_t *, size_t, bool aborted)
                         {
                             doneError = error;
                             doneAborted = aborted;
                         }),
                     "the command is accepted");
            t.IsTrue(queue.runNext(), "the completion is posted and runs");
            t.Equals(doneError, -5, "Done receives the negative Read result");
            t.IsFalse(doneAborted, "a failed read is not reported as aborted");
            t.IsFalse(drive.busy(), "the drive is idle after a failed read");
        });

        tc.Run("abort marks the in-flight command as aborted in Done", [](TestCase &t)
        {
            CdReadGate gate;
            HostTaskQueue queue;
            CdDrive drive;
            int doneCalls = 0;
            bool doneAborted = false;

            t.IsTrue(drive.start(64, patternRead(&gate), queue.post(),
                                 [&](int32_t, const uint8_t *, size_t, bool aborted)
                                 {
                                     ++doneCalls;
                                     doneAborted = aborted;
                                 }),
                     "the command is accepted");
            drive.abort();
            t.IsTrue(drive.busy(), "abort does not free the drive before the read finishes");

            gate.open();
            t.IsTrue(queue.runNext(), "the completion is posted and runs");
            t.Equals(doneCalls, 1, "Done runs once");
            t.IsTrue(doneAborted, "Done sees the aborted flag");
            t.IsFalse(drive.busy(), "the drive is idle after the aborted command");
        });

        tc.Run("serial advances once per accepted command and never resets", [](TestCase &t)
        {
            HostTaskQueue queue;
            CdDrive drive;
            const auto onDone = [](int32_t, const uint8_t *, size_t, bool) {};

            t.IsTrue(drive.serial() == uint64_t{0}, "a new drive starts at serial 0");
            t.IsTrue(drive.start(8, patternRead(), queue.post(), onDone), "first command accepted");
            t.IsTrue(drive.serial() == uint64_t{1}, "the first accepted command is serial 1");
            t.IsFalse(drive.start(8, patternRead(), queue.post(), onDone), "second start refused while busy");
            t.IsTrue(drive.serial() == uint64_t{1}, "a refused start keeps the serial");
            t.IsTrue(queue.runNext(), "first command completes");

            t.IsTrue(drive.start(8, patternRead(), queue.post(), onDone), "second command accepted after completion");
            t.IsTrue(drive.serial() == uint64_t{2}, "the serial moves on, it is not reset by completion");
            t.IsTrue(queue.runNext(), "second command completes");
            t.IsTrue(drive.serial() == uint64_t{2}, "the serial is stable after completion");
        });

        tc.Run("quiesce blocks until the read finishes, drops its stale completion, and leaves the drive reusable", [](TestCase &t)
        {
            CdReadGate gate;
            HostTaskQueue queue;
            CdDrive drive;
            auto readerFinished = std::make_shared<std::atomic<bool>>(false);
            int firstDone = 0;
            int secondDone = 0;
            const auto onFirst = [&firstDone](int32_t, const uint8_t *, size_t, bool) { ++firstDone; };
            const auto onSecond = [&secondDone](int32_t, const uint8_t *, size_t, bool) { ++secondDone; };

            const CdDrive::Read gatedRead = patternRead(&gate);
            t.IsTrue(drive.start(64,
                         [readerFinished, gatedRead](uint8_t *dst, size_t byteCount) -> int32_t
                         {
                             const int32_t result = gatedRead(dst, byteCount);
                             readerFinished->store(true);
                             return result;
                         },
                         queue.post(), onFirst),
                     "the gated command is accepted");
            t.IsTrue(drive.busy(), "the drive is busy while the gated read is held");

            // quiesce() runs on its own thread. The test thread does not touch
            // the drive until it has returned.
            auto quiesced = std::make_shared<std::promise<void>>();
            std::future<void> quiescedFuture = quiesced->get_future();
            std::thread quiescer([&drive, quiesced]
                                 {
                                     drive.quiesce();
                                     quiesced->set_value();
                                 });

            const bool blockedWhileReading =
                quiescedFuture.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
            const bool readerHeld = !readerFinished->load();

            gate.open();
            const bool returned = quiescedFuture.wait_for(kTimeout) == std::future_status::ready;
            if (returned)
            {
                quiescer.join();
            }
            else
            {
                // Only reached when quiesce hangs; the test fails below.
                quiescer.detach();
            }
            t.IsTrue(blockedWhileReading, "quiesce does not return while the read is blocked");
            t.IsTrue(readerHeld, "the reader has not finished while the gate is closed");
            t.IsTrue(returned, "quiesce returns once the read is released");
            if (!returned)
            {
                return;
            }

            t.IsTrue(readerFinished->load(), "the read finished before quiesce returned");
            t.IsFalse(drive.busy(), "quiesce leaves the drive idle");
            // The read's completion was posted before quiesce returned and is still queued.
            t.Equals(queue.pending(), size_t{1}, "the stale completion is still queued when quiesce returns");

            t.IsTrue(drive.start(64, patternRead(), queue.post(), onSecond), "the drive accepts a command after quiesce");
            // The stale completion is queued ahead of the second command's.
            t.IsTrue(queue.runNext(), "the stale completion runs");
            t.Equals(firstDone, 0, "the quiesced command never reaches Done");
            t.Equals(secondDone, 0, "the second command is not completed by the stale task");
            t.IsTrue(drive.busy(), "the drive stays busy with the second command after the stale task");

            t.IsTrue(queue.runNext(), "the second command's completion is posted and runs");
            t.Equals(secondDone, 1, "the reused drive completes its new command");
            t.IsFalse(drive.busy(), "the drive is idle after the second command");
        });

        tc.Run("a completion that outlives quiesce is dropped when no new command was started", [](TestCase &t)
        {
            CdReadGate gate;
            HostTaskQueue queue;
            CdDrive drive;
            int doneCalls = 0;
            const auto onDone = [&doneCalls](int32_t, const uint8_t *, size_t, bool) { ++doneCalls; };

            t.IsTrue(drive.start(64, patternRead(&gate), queue.post(), onDone), "the gated command is accepted");

            // The gate opens on another thread while quiesce waits for the worker.
            std::thread opener([&gate] { gate.open(); });
            JoinGuard openerGuard(opener);
            drive.quiesce();
            t.IsFalse(drive.busy(), "quiesce leaves the drive idle");
            t.Equals(queue.pending(), size_t{1}, "the completion posted by the released read is still queued");

            bool threw = false;
            try
            {
                queue.runNext();
            }
            catch (...)
            {
                threw = true;
            }
            t.IsFalse(threw, "running the stale completion does not throw");
            t.Equals(doneCalls, 0, "a stale completion never reaches Done");
            t.IsFalse(drive.busy(), "the drive stays idle after the stale completion runs");
        });

        tc.Run("200 back-to-back commands complete with their own data", [](TestCase &t)
        {
            HostTaskQueue queue;
            CdDrive drive;
            int completed = 0;
            int bad = 0;
            uint8_t expectedFirst = 0;
            const auto onDone = [&](int32_t error, const uint8_t *data, size_t byteCount, bool aborted)
            {
                ++completed;
                if (error != 0 || aborted || byteCount != 16u || data[0] != expectedFirst)
                {
                    ++bad;
                }
            };

            for (uint32_t i = 0; i < 200u; ++i)
            {
                expectedFirst = static_cast<uint8_t>(i);
                const bool accepted = drive.start(16,
                    [i](uint8_t *dst, size_t byteCount) -> int32_t
                    {
                        for (size_t k = 0; k < byteCount; ++k)
                        {
                            dst[k] = static_cast<uint8_t>(i + k);
                        }
                        return 0;
                    },
                    queue.post(), onDone);
                if (!accepted || !queue.runNext())
                {
                    break;
                }
            }

            t.Equals(completed, 200, "every command reaches Done");
            t.Equals(bad, 0, "every command delivers its own bytes with error 0");
            t.IsFalse(drive.busy(), "the drive is idle after the last command");
            t.IsTrue(drive.serial() == uint64_t{200}, "the serial counts each accepted command");
        });
    });

    MiniTest::Case("PS2CdAsync", [](TestCase &tc)
    {
        tc.Run("sceCdRead returns at once, parks only the waiter, and completes with the data", [](TestCase &t)
        {
            CdAsyncEnv env;
            runCdWaiterScenario(env, false, 0);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.readReturn == 1, "sceCdRead returns 1 without blocking the fiber");
            t.IsTrue(gCdProbe.proberRan, "the lower-priority thread ran while the waiter was parked");
            t.IsTrue(gCdProbe.waiterStatus == EeThreadStatus::Waiting, "sceCdSync(0) parks the waiter");
            t.IsTrue(gCdProbe.waiterReason == EeWaitReason::External, "the waiter is parked on an external wait");
            t.IsTrue(gCdProbe.destSentinelWhileBusy, "the destination keeps its contents until the read completes");
            t.IsTrue(gCdProbe.pollWhileBusy == 1, "sceCdSync(1) reports busy while the read is in flight");
            t.IsTrue(gCdProbe.readWhileBusy == 0, "a second sceCdRead is refused while busy");
            t.IsFalse(gCdProbe.busyReadChangedState, "the refused read changes neither the stream position nor its buffer");

            t.IsTrue(gCdProbe.resumed, "the waiter resumes after the read completes");
            t.IsTrue(gCdProbe.resumeReturn == 0, "the woken sceCdSync returns v0 == 0");
            t.IsTrue(gCdProbe.resumeDestPattern, "the destination holds the bytes the reader produced");
            t.IsTrue(gCdProbe.errorAfterWake == 0, "sceCdGetError is 0 after a successful read");
            t.IsTrue(gCdProbe.pollAfterWake == 0, "sceCdSync(1) reports idle after completion");
        });

        tc.Run("sceCdBreak during a read keeps the destination and reports ERR_ABRT", [](TestCase &t)
        {
            CdAsyncEnv env;
            runCdWaiterScenario(env, true, 0);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.breakReturn == 1, "sceCdBreak returns 1");
            t.IsTrue(gCdProbe.resumed, "the waiter wakes when the aborted read completes");
            t.IsTrue(gCdProbe.resumeDestSentinel, "an aborted read does not copy into RDRAM");
            t.IsTrue(gCdProbe.errorAfterWake == 0x01, "sceCdGetError reports SCECdErABRT (0x01)");
        });

        tc.Run("a failed host read zeroes the destination and reports -1", [](TestCase &t)
        {
            CdAsyncEnv env;
            runCdWaiterScenario(env, false, -1);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.resumed, "the waiter wakes when the failed read completes");
            t.IsTrue(gCdProbe.resumeDestZero, "a failed read zeroes the destination");
            t.IsTrue(gCdProbe.errorAfterWake == -1, "sceCdGetError reports -1");
        });

        tc.Run("sceCdSyncS returns 0 while the drive is busy", [](TestCase &t)
        {
            CdAsyncEnv env;
            runCdWaiterScenario(env, false, 0);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.proberRan, "the prober ran while the drive was busy");
            t.IsTrue(gCdProbe.pollWhileBusy == 1, "the drive was busy when sceCdSyncS ran");
            t.IsTrue(gCdProbe.syncSWhileBusy == 0, "sceCdSyncS returns 0 even while busy");
        });

        tc.Run("async sceCdRead without the test seam reads two sectors and keeps its guard bytes", [](TestCase &t)
        {
            CdAsyncEnv env;
            CdScenarioOptions options;
            options.useSeam = false;
            options.withProber = false;
            options.lbn = 3u;
            options.sectors = 2u;
            options.dst = kCdDst;
            runCdWaiterScenario(env, false, 0, options);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.readReturn == 1, "sceCdRead returns 1 without blocking the fiber");
            t.IsTrue(gCdProbe.resumed, "the waiter resumes after the read completes");
            t.IsTrue(gCdProbe.resumeReturn == 0, "the woken sceCdSync returns v0 == 0");
            t.IsTrue(gCdProbe.resumeDestPattern, "both sectors land in the destination, from image offset 6144");
            t.IsTrue(gCdProbe.guardBeforeIntact, "the 64 bytes before the destination are untouched");
            t.IsTrue(gCdProbe.guardAfterIntact, "the 64 bytes after the destination are untouched");
            t.IsTrue(gCdProbe.errorAfterWake == 0, "sceCdGetError is 0 after a successful read");
            t.IsTrue(gCdProbe.pollAfterWake == 0, "sceCdSync(1) reports idle after completion");
            t.IsTrue(gCdProbe.streamAfter == 5u, "the stream position moves past both sectors");
        });

        tc.Run("async sceCdRead through a KSEG1 alias lands at the masked RDRAM offset", [](TestCase &t)
        {
            CdAsyncEnv env;
            CdScenarioOptions options;
            options.useSeam = false;
            options.withProber = false;
            options.lbn = kCdLbn;
            options.sectors = kCdSectors;
            options.dst = 0xA0000000u | kCdDst;
            runCdWaiterScenario(env, false, 0, options);

            t.IsFalse(gCdProbe.timedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.readReturn == 1, "sceCdRead returns 1 for a KSEG1 destination");
            t.IsTrue(gCdProbe.resumed, "the waiter resumes after the read completes");
            t.IsTrue(gCdProbe.resumeReturn == 0, "the woken sceCdSync returns v0 == 0");
            t.IsTrue(gCdProbe.resumeDestPattern, "the sector lands at rdram + (kCdDst & PS2_RAM_MASK)");
            t.IsTrue(gCdProbe.guardBeforeIntact, "the 64 bytes before the masked destination are untouched");
            t.IsTrue(gCdProbe.guardAfterIntact, "the 64 bytes after the masked destination are untouched");
            t.IsTrue(gCdProbe.errorAfterWake == 0, "sceCdGetError is 0 after a successful read");
            t.IsTrue(gCdProbe.pollAfterWake == 0, "sceCdSync(1) reports idle after completion");
            t.IsTrue(gCdProbe.streamAfter == kCdLbn + kCdSectors, "the stream position moves past the sector");
        });

        tc.Run("cdDriveQuiesce waits for an in-flight read, and the runtime is destroyed afterwards", [](TestCase &t)
        {
            auto env = std::make_unique<CdAsyncEnv>();
            // The wrapper records when the held read returns, so the test can
            // tell that quiesce waited for it.
            auto readerFinished = std::make_shared<std::atomic<bool>>(false);
            const ps2_stubs::CdHostReader gatedReader = makeGatedReader(env->gate, 0);
            ps2_stubs::setCdHostReaderForTests(
                [gatedReader, readerFinished](const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t bytes) -> int32_t
                {
                    const int32_t result = gatedReader(path, offset, dst, bytes);
                    readerFinished->store(true);
                    return result;
                });
            env->runtime.registerFunction(K_CD_MAIN, cdStartReadAndStop);
            gCdProbe = CdWaiterProbe{};

            EeScheduler &ee = env->runtime.eeScheduler();
            env->ctx.pc = K_CD_MAIN;
            ee.reset(env->rdram.data(), env->ctx);
            RunWatchdog watchdog(env->runtime);
            ee.run();
            const bool runTimedOut = watchdog.finish();
            t.IsFalse(runTimedOut, "the scheduler run finished without the watchdog");
            t.IsTrue(gCdProbe.readReturn == 1, "the read was accepted inside the fiber");

            // Quiesce starts while the read is still held: it must not return yet.
            auto quiesced = std::make_shared<std::promise<void>>();
            std::future<void> quiescedFuture = quiesced->get_future();
            std::thread quiescer([quiesced]
                                 {
                                     ps2_stubs::cdDriveQuiesce();
                                     quiesced->set_value();
                                 });
            const bool blockedWhileReading =
                quiescedFuture.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
            const bool readerHeld = !readerFinished->load();

            env->gate.open();
            const bool returned = quiescedFuture.wait_for(kTimeout) == std::future_status::ready;
            if (returned)
            {
                quiescer.join();
            }
            else
            {
                // Only reached when quiesce hangs; the test fails below.
                quiescer.detach();
            }
            t.IsTrue(blockedWhileReading, "cdDriveQuiesce does not return while the read is blocked");
            t.IsTrue(readerHeld, "the reader has not finished while the gate is closed");
            t.IsTrue(returned, "cdDriveQuiesce returns once the in-flight read is released");
            t.IsTrue(readerFinished->load(), "the read finished before cdDriveQuiesce returned");

            R5900Context probe{};
            ps2_stubs::sceCdSync(env->rdram.data(), &probe, nullptr);
            t.IsTrue(cdReturnS32(&probe) == 0, "the drive is idle after cdDriveQuiesce");

            // Destroying the runtime must not hang or fault after a quiesce.
            env.reset();
        });

        tc.Run("postHostCompletion runs its task on the executor thread, once", [](TestCase &t)
        {
            PS2Runtime runtime;
            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0);
            R5900Context ctx{};
            gHostProbe = HostProbe{};
            runtime.registerFunction(K_HOST_MAIN, hostMain);

            EeScheduler &ee = runtime.eeScheduler();
            ctx.pc = K_HOST_MAIN;
            ee.reset(rdram.data(), ctx);
            RunWatchdog watchdog(runtime);
            ee.run();
            const bool timedOut = watchdog.finish();
            if (gHostPoster.joinable())
            {
                gHostPoster.join();
            }

            t.IsFalse(timedOut, "the scheduler run finished without the watchdog");
            t.Equals(gHostProbe.taskRuns, 1, "the posted task runs exactly once");
            t.IsTrue(gHostProbe.taskThread == gHostProbe.guestThread,
                     "the posted task runs on the scheduler's executor thread");
        });

        tc.Run("sceCdRead stays synchronous outside a guest fiber even with a runtime", [](TestCase &t)
        {
            CdTempDir dir;
            const std::filesystem::path imagePath = dir.path / "disc.iso";
            writeCdImage(imagePath);
            PS2Runtime::IoPaths ioPaths;
            ioPaths.elfDirectory = dir.path;
            ioPaths.hostRoot = dir.path;
            ioPaths.cdRoot = dir.path;
            ioPaths.mcRoot = dir.path;
            ioPaths.cdImage = imagePath;
            PS2Runtime::setIoPaths(ioPaths);

            std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0);
            R5900Context ctx{};
            PS2Runtime runtime;
            SET_GPR_U32(&ctx, 4, kCdSyncLbn);
            SET_GPR_U32(&ctx, 5, kCdSectors);
            SET_GPR_U32(&ctx, 6, kCdDst);
            ps2_stubs::sceCdRead(rdram.data(), &ctx, &runtime);

            t.IsTrue(cdReturnS32(&ctx) == 1, "sceCdRead succeeds outside a fiber");
            t.IsTrue(bytesMatchPattern(rdram.data() + kCdDst, kCdSyncLbn * uint64_t{kCdSectorBytes}, kCdSectorBytes),
                     "the destination is filled when sceCdRead returns");

            SET_GPR_U32(&ctx, 4, 0u);
            ps2_stubs::sceCdSync(rdram.data(), &ctx, &runtime);
            t.IsTrue(cdReturnS32(&ctx) == 0, "sceCdSync(0) reports idle, since no read is in flight");
        });
    });
}
