#include "runtime/gs/gs_threaded_backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cfenv>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <variant>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

#include "ThreadNaming.h"

namespace
{
    inline int fastGetRound() noexcept
    {
#if defined(_M_X64) || defined(__x86_64__)
        static constexpr int kMxcsrToFenv[4] = {
            FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO
        };
        return kMxcsrToFenv[(_mm_getcsr() >> 13u) & 3u];
#else
        return std::fegetround();
#endif
    }

    inline bool sameDrawState(const GSDrawState &a, const GSDrawState &b) noexcept
    {
        const GSContext &ca = a.context;
        const GSContext &cb = b.context;
        return ca.frame.fbp == cb.frame.fbp &&
               ca.frame.fbw == cb.frame.fbw &&
               ca.frame.psm == cb.frame.psm &&
               ca.frame.fbmsk == cb.frame.fbmsk &&
               ca.scissor.x0 == cb.scissor.x0 &&
               ca.scissor.x1 == cb.scissor.x1 &&
               ca.scissor.y0 == cb.scissor.y0 &&
               ca.scissor.y1 == cb.scissor.y1 &&
               ca.tex0.tbp0 == cb.tex0.tbp0 &&
               ca.tex0.tbw == cb.tex0.tbw &&
               ca.tex0.psm == cb.tex0.psm &&
               ca.tex0.tw == cb.tex0.tw &&
               ca.tex0.th == cb.tex0.th &&
               ca.tex0.tcc == cb.tex0.tcc &&
               ca.tex0.tfx == cb.tex0.tfx &&
               ca.tex0.cbp == cb.tex0.cbp &&
               ca.tex0.cpsm == cb.tex0.cpsm &&
               ca.tex0.csm == cb.tex0.csm &&
               ca.tex0.csa == cb.tex0.csa &&
               ca.tex0.cld == cb.tex0.cld &&
               ca.xyoffset.ofx == cb.xyoffset.ofx &&
               ca.xyoffset.ofy == cb.xyoffset.ofy &&
               ca.zbuf.zbp == cb.zbuf.zbp &&
               ca.zbuf.psm == cb.zbuf.psm &&
               ca.zbuf.zmask == cb.zbuf.zmask &&
               ca.tex1 == cb.tex1 &&
               ca.miptbp1 == cb.miptbp1 &&
               ca.miptbp2 == cb.miptbp2 &&
               ca.clamp == cb.clamp &&
               ca.alpha == cb.alpha &&
               ca.test == cb.test &&
               ca.fba == cb.fba &&
               a.prim.type == b.prim.type &&
               a.prim.iip == b.prim.iip &&
               a.prim.tme == b.prim.tme &&
               a.prim.fge == b.prim.fge &&
               a.prim.abe == b.prim.abe &&
               a.prim.aa1 == b.prim.aa1 &&
               a.prim.fst == b.prim.fst &&
               a.prim.ctxt == b.prim.ctxt &&
               a.prim.fix == b.prim.fix &&
               a.texa.ta0 == b.texa.ta0 &&
               a.texa.aem == b.texa.aem &&
               a.texa.ta1 == b.texa.ta1 &&
               a.texclut.cbw == b.texclut.cbw &&
               a.texclut.cou == b.texclut.cou &&
               a.texclut.cov == b.texclut.cov &&
               a.pabe == b.pabe &&
               a.scanmsk == b.scanmsk &&
               a.dimx == b.dimx &&
               a.dthe == b.dthe &&
               a.colclamp == b.colclamp &&
               a.fogR == b.fogR &&
               a.fogG == b.fogG &&
               a.fogB == b.fogB &&
               a.textureWidth == b.textureWidth &&
               a.textureHeight == b.textureHeight &&
               a.linearFilter == b.linearFilter;
    }
}

struct GSThreadedBackend::Impl
{
    struct PresentationResult
    {
        std::mutex mutex;
        std::condition_variable ready;
        bool completed = false;
        GSPresentationTicket frame;
        std::exception_ptr error;
        void fail(std::exception_ptr failure)
        {
            std::lock_guard lock(mutex);
            if (completed) return;
            error = failure;
            completed = true;
            ready.notify_all();
        }
    };
    struct PresentationTicket final : GSPreparedPresentation
    {
        std::shared_ptr<const int> owner;
        std::shared_ptr<PresentationResult> result;
        PresentationTicket(std::shared_ptr<const int> owner, std::shared_ptr<PresentationResult> result)
            : owner(std::move(owner)), result(std::move(result)) {}
    };
    struct Prepare
    {
        GSPresentationRequest request;
        std::shared_ptr<PresentationResult> result;
    };
    enum class Op { Submit, Transfer, Upload, Flush, TextureFlush, Write, Prepare };
    using Pixel = std::array<uint32_t, 6>;
    struct CompactPrim
    {
        std::array<GSVertex, 3> vertices{};
        uint8_t vertexCount = 0u;
    };
    struct SubmitRun
    {
        uint32_t stateIndex = 0u;
        uint32_t primOffset = 0u;
        uint32_t primCount = 0u;
        uint32_t queuedBytes = 0u;
    };
    struct UploadSlice
    {
        uint32_t offset = 0u;
        uint32_t size = 0u;
    };
    struct Command
    {
        Op op;
        std::variant<std::monostate, SubmitRun, GSTransferCommand,
                     UploadSlice, Pixel, Prepare> data;
        int rounding = fastGetRound();
        size_t bytes() const
        {
            if (op == Op::Submit)
                return std::get<SubmitRun>(data).queuedBytes;
            return sizeof(Command) + (op == Op::Upload ? std::get<UploadSlice>(data).size : 0u);
        }
    };

    explicit Impl(std::unique_ptr<GSRasterBackend> target, size_t queueBytes)
        : backend(std::move(target)),
          capacity(std::max(queueBytes, sizeof(Command))),
          releaseThreshold(std::min(kReleaseBytes, std::max<size_t>(capacity / 4u, sizeof(Command))))
    {
        if (!backend)
            throw std::invalid_argument("GS worker requires a backend");
        worker = std::thread([this] { run(); });
    }

    ~Impl()
    {
        backend->CancelPreparedPresentations();
        {
            // Whatever is still staged runs before the worker stops.
            std::lock_guard submitLock(submission);
            try
            {
                publishStaged(false);
            }
            catch (...)
            {
            }
        }
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        work.notify_one();
        worker.join();
    }

    void enqueue(Command command, bool flush = false)
    {
        // A presenter may also submit. Holding this lock across a drain keeps
        // newer commands behind the synchronous operation, not merely its fence.
        std::lock_guard submitLock(submission);
        // A failed worker takes nothing more: report it now, as an unbatched
        // submit would, instead of at the next flush.
        if (failed.load(std::memory_order_acquire))
        {
            std::lock_guard lock(mutex);
            rethrow();
        }
        const size_t size = command.bytes();
        staged.push_back(std::move(command));
        stagedBytes += size;
        // Handed over in groups: per-command locking and wakeups cost more
        // than the copies. An idle worker gets them at once.
        if (flush || staged.size() >= kStageCommands ||
            stagedBytes >= std::min(kStageBytes, capacity) || idle.load(std::memory_order_acquire))
            publishStaged(flush);
    }

    void enqueueUpload(const uint8_t *data, uint32_t size)
    {
        std::lock_guard submitLock(submission);
        if (failed.load(std::memory_order_acquire))
        {
            std::lock_guard lock(mutex);
            rethrow();
        }
        const uint32_t offset = static_cast<uint32_t>(stagedUpload.size());
        if (size != 0u)
            stagedUpload.insert(stagedUpload.end(), data, data + size);
        Command cmd{Op::Upload, UploadSlice{offset, size}};
        const size_t cmdBytes = cmd.bytes();
        staged.push_back(std::move(cmd));
        stagedBytes += cmdBytes;
        if (staged.size() >= kStageCommands ||
            stagedBytes >= std::min(kStageBytes, capacity) || idle.load(std::memory_order_acquire))
            publishStaged(false);
    }

    void enqueueSubmit(const GSPrimitiveBatch &batch)
    {
        std::lock_guard submitLock(submission);
        if (failed.load(std::memory_order_acquire))
        {
            std::lock_guard lock(mutex);
            rethrow();
        }
        const int curRound = fastGetRound();
        const size_t maxStageBytes = std::min(kStageBytes, capacity);
        if (!staged.empty() && staged.back().op == Op::Submit &&
            staged.back().rounding == curRound &&
            stagedBytes + sizeof(CompactPrim) <= maxStageBytes)
        {
            auto &run = std::get<SubmitRun>(staged.back().data);
            if (sameDrawState(stagedStates[run.stateIndex], batch.state))
            {
                stagedPrims.push_back(CompactPrim{batch.vertices, batch.vertexCount});
                ++run.primCount;
                run.queuedBytes += static_cast<uint32_t>(sizeof(CompactPrim));
                stagedBytes += sizeof(CompactPrim);
                if (stagedBytes >= maxStageBytes || idle.load(std::memory_order_acquire))
                    publishStaged(false);
                return;
            }
        }
        const uint32_t stateIndex = static_cast<uint32_t>(stagedStates.size());
        const uint32_t primOffset = static_cast<uint32_t>(stagedPrims.size());
        stagedStates.push_back(batch.state);
        stagedPrims.push_back(CompactPrim{batch.vertices, batch.vertexCount});
        const uint32_t qb = static_cast<uint32_t>(
            sizeof(Command) + sizeof(GSDrawState) + sizeof(CompactPrim));
        staged.push_back(Command{Op::Submit, SubmitRun{stateIndex, primOffset, 1u, qb}, curRound});
        stagedBytes += qb;
        if (staged.size() >= kStageCommands || stagedBytes >= maxStageBytes ||
            idle.load(std::memory_order_acquire))
            publishStaged(false);
    }

    // Caller holds both `submission` and `mutex`.
    void appendStagedToPendingLocked()
    {
        if (pending.empty())
        {
            pending.swap(staged);
            pendingUpload.swap(stagedUpload);
            pendingStates.swap(stagedStates);
            pendingPrims.swap(stagedPrims);
            return;
        }
        const uint32_t uploadBase = static_cast<uint32_t>(pendingUpload.size());
        if (!stagedUpload.empty())
        {
            pendingUpload.insert(pendingUpload.end(), stagedUpload.begin(), stagedUpload.end());
            stagedUpload.clear();
        }
        const uint32_t stateBase = static_cast<uint32_t>(pendingStates.size());
        if (!stagedStates.empty())
        {
            pendingStates.insert(pendingStates.end(), stagedStates.begin(), stagedStates.end());
            stagedStates.clear();
        }
        const uint32_t primBase = static_cast<uint32_t>(pendingPrims.size());
        if (!stagedPrims.empty())
        {
            pendingPrims.insert(pendingPrims.end(), stagedPrims.begin(), stagedPrims.end());
            stagedPrims.clear();
        }
        pending.reserve(pending.size() + staged.size());
        for (auto &command : staged)
        {
            if (command.op == Op::Upload && uploadBase != 0u)
                std::get<UploadSlice>(command.data).offset += uploadBase;
            else if (command.op == Op::Submit && (stateBase != 0u || primBase != 0u))
            {
                auto &run = std::get<SubmitRun>(command.data);
                run.stateIndex += stateBase;
                run.primOffset += primBase;
            }
            pending.push_back(std::move(command));
        }
        staged.clear();
    }

    // The worker's side of publishStaged, when it is idle: nothing outstanding,
    // so no capacity to wait for. Caller holds `submission`, not `mutex`.
    void takeStaged()
    {
        if (staged.empty())
            return;
        std::lock_guard lock(mutex);
        appendStagedToPendingLocked();
        outstandingBytes += stagedBytes;
        stagedBytes = 0u;
    }

    // Caller holds `submission`.
    void publishStaged(bool flush)
    {
        if (staged.empty() && !flush)
            return;
        std::unique_lock lock(mutex);
        if (outstandingBytes != 0u && stagedBytes > capacity - std::min(capacity, outstandingBytes))
        {
            urgent = true;
            work.notify_one();
            ++waitingProducers;
            struct WaitGuard {
                size_t &count;
                ~WaitGuard() { --count; }
            } waitGuard{waitingProducers};
            progress.wait(lock, [&] {
                return error || outstandingBytes == 0u ||
                       stagedBytes <= capacity - std::min(capacity, outstandingBytes);
            });
        }
        rethrow();
        appendStagedToPendingLocked();
        outstandingBytes += stagedBytes;
        stagedBytes = 0u;
        urgent = urgent || flush;
        work.notify_one();
    }

    template <class F>
    auto observe(F &&fn)
    {
        std::lock_guard submitLock(submission);
        publishStaged(true);
        {
            std::unique_lock lock(mutex);
            urgent = true;
            work.notify_one();
            ++waitingProducers;
            struct WaitGuard {
                size_t &count;
                ~WaitGuard() { --count; }
            } waitGuard{waitingProducers};
            progress.wait(lock, [&] { return outstandingBytes == 0u || error; });
            rethrow();
        }
        return fn(*backend);
    }

    void rethrow() const
    {
        if (error)
            std::rethrow_exception(error);
    }

    void execute(const Command &command)
    {
        // XGKICK submits while the VU has selected rounding toward zero.
        if (rounding != command.rounding)
        {
            std::fesetround(command.rounding);
            rounding = command.rounding;
        }
        switch (command.op)
        {
        case Op::Submit: break;
        case Op::Transfer: backend->BeginTransfer(std::get<GSTransferCommand>(command.data)); break;
        case Op::Upload:
        {
            const auto &slice = std::get<UploadSlice>(command.data);
            const uint8_t *ptr = slice.size != 0u ? (batchUpload.data() + slice.offset) : nullptr;
            backend->UploadImage(ptr, slice.size);
            break;
        }
        case Op::Flush: backend->Flush(); break;
        case Op::TextureFlush: backend->TextureFlush(); break;
        case Op::Write:
        {
            const auto &p = std::get<Pixel>(command.data);
            backend->WriteVram(p[0], p[1], p[2], p[3], p[4], p[5]);
            break;
        }
        case Op::Prepare:
        {
            const auto &prepare = std::get<Prepare>(command.data);
            backend->Flush();
            backend->Sync(GSSyncReason::Presentation);
            auto frame = backend->PreparePresentation(prepare.request);
            if (!frame)
                throw std::runtime_error("GS presentation preparation returned no ticket");
            std::lock_guard lock(prepare.result->mutex);
            prepare.result->frame = std::move(frame);
            prepare.result->completed = true;
            prepare.result->ready.notify_all();
            break;
        }
        }
    }

    void run()
    {
        rounding = std::fegetround();
        ThreadNaming::SetCurrentThreadName("GSWorker");
        std::vector<Command> batch;
        std::vector<GSPrimitiveBatch> expanded(256u);
        std::vector<const GSPrimitiveBatch *> runPtrs(256u);
        for (;;)
        {
            size_t bytes = 0u;
            {
                std::unique_lock lock(mutex);
                while (!stopping && pending.empty())
                {
                    idle.store(true, std::memory_order_release);
                    if (work.wait_for(lock, std::chrono::milliseconds(2),
                                      [&] { return stopping || !pending.empty(); }))
                        break;
                    // A producer that saw this thread busy may have staged
                    // commands just before it went idle. Only try the lock: a
                    // drain holds it while it waits for this thread.
                    lock.unlock();
                    if (submission.try_lock())
                    {
                        takeStaged();
                        submission.unlock();
                    }
                    lock.lock();
                }
                idle.store(false, std::memory_order_release);
                if (pending.empty() && stopping)
                    return;
                // Batch small primitives without stranding a short final packet.
                work.wait_for(lock, std::chrono::microseconds(150), [&] {
                    return stopping || urgent || pending.size() >= 64u;
                });
                batch.swap(pending);
                batchUpload.swap(pendingUpload);
                batchStates.swap(pendingStates);
                batchPrims.swap(pendingPrims);
                urgent = false;
            }
            try
            {
                for (size_t index = 0u; index < batch.size(); ++index)
                {
                    const auto &command = batch[index];
                    // Expand delta-encoded runs under one state/rounding mode.
                    if (command.op == Op::Submit)
                    {
                        const auto &submitRun = std::get<SubmitRun>(command.data);
                        if (rounding != command.rounding)
                        {
                            std::fesetround(command.rounding);
                            rounding = command.rounding;
                        }
                        const GSDrawState &st = batchStates[submitRun.stateIndex];
                        uint32_t pos = submitRun.primOffset;
                        uint32_t rem = submitRun.primCount;
                        while (rem > 0u)
                        {
                            const uint32_t chunk = std::min<uint32_t>(rem, 256u);
                            for (uint32_t k = 0u; k < chunk; ++k)
                            {
                                expanded[k].vertices = batchPrims[pos + k].vertices;
                                expanded[k].vertexCount = batchPrims[pos + k].vertexCount;
                                expanded[k].state = st;
                                runPtrs[k] = &expanded[k];
                            }
                            if (submitRun.primCount == 1u)
                                backend->Submit(expanded[0]);
                            else
                                backend->SubmitMany(runPtrs.data(), chunk);
                            pos += chunk;
                            rem -= chunk;
                        }
                        bytes += command.bytes();
                        if (bytes >= releaseThreshold)
                        {
                            bool notify = false;
                            {
                                std::lock_guard lock(mutex);
                                outstandingBytes -= bytes;
                                notify = waitingProducers != 0u;
                            }
                            bytes = 0u;
                            if (notify)
                                progress.notify_all();
                        }
                        continue;
                    }
                    execute(command);
                    bytes += command.bytes();
                    // A batch can hold most of a frame. Returning its space as
                    // it drains keeps the producer going instead of stopping
                    // it for the whole batch and then leaving this thread idle.
                    if (bytes >= releaseThreshold)
                    {
                        bool notify = false;
                        {
                            std::lock_guard lock(mutex);
                            outstandingBytes -= bytes;
                            notify = waitingProducers != 0u;
                        }
                        bytes = 0u;
                        if (notify)
                            progress.notify_all();
                    }
                }
            }
            catch (...)
            {
                bool notify = false;
                {
                    std::lock_guard lock(mutex);
                    error = std::current_exception();
                    failed.store(true, std::memory_order_release);
                    for (const auto &command : batch)
                        if (command.op == Op::Prepare)
                            std::get<Prepare>(command.data).result->fail(error);
                    for (const auto &command : pending)
                        if (command.op == Op::Prepare)
                            std::get<Prepare>(command.data).result->fail(error);
                    pending.clear();
                    pendingUpload.clear();
                    pendingStates.clear();
                    pendingPrims.clear();
                    batchUpload.clear();
                    batchStates.clear();
                    batchPrims.clear();
                    outstandingBytes = 0u;
                    notify = waitingProducers != 0u;
                }
                if (notify)
                    progress.notify_all();
                return;
            }
            batch.clear();
            batchUpload.clear();
            batchStates.clear();
            batchPrims.clear();
            bool notify = false;
            {
                std::lock_guard lock(mutex);
                outstandingBytes -= bytes;
                notify = waitingProducers != 0u;
            }
            if (notify)
                progress.notify_all();
        }
    }

    static constexpr size_t kReleaseBytes = 512u * 1024u;

    std::unique_ptr<GSRasterBackend> backend;
    const std::shared_ptr<const int> identity = std::make_shared<const int>(0);
    const size_t capacity;
    const size_t releaseThreshold;
    std::mutex submission, mutex;
    std::condition_variable work, progress;
    std::vector<Command> pending;
    std::vector<Command> staged;  // guarded by `submission`
    std::vector<uint8_t> stagedUpload; // guarded by `submission`
    std::vector<uint8_t> pendingUpload; // guarded by `mutex`
    std::vector<uint8_t> batchUpload; // worker-only
    std::vector<GSDrawState> stagedStates, pendingStates, batchStates;
    std::vector<CompactPrim> stagedPrims, pendingPrims, batchPrims;
    size_t stagedBytes = 0u;
    size_t waitingProducers = 0u; // guarded by `mutex`
    std::atomic<bool> idle{false}; // the worker is waiting for commands
    std::atomic<bool> failed{false}; // set with `error`, read without `mutex`
    static constexpr size_t kStageCommands = 256u;
    static constexpr size_t kStageBytes = 512u * 1024u;
    size_t outstandingBytes = 0u;
    bool urgent = false, stopping = false;
    std::exception_ptr error;
    int rounding = FE_TONEAREST;
    std::thread worker;
};

GSThreadedBackend::GSThreadedBackend(std::unique_ptr<GSRasterBackend> backend, size_t queueBytes)
    : m_impl(std::make_unique<Impl>(std::move(backend), queueBytes)) {}
GSThreadedBackend::~GSThreadedBackend() = default;

void GSThreadedBackend::Initialize(uint8_t *vram, uint32_t size)
{
    m_impl->observe([&](auto &b) { b.Initialize(vram, size); });
}
void GSThreadedBackend::Reset() { m_impl->observe([](auto &b) { b.Reset(); }); }
void GSThreadedBackend::Submit(const GSPrimitiveBatch &batch)
{
    m_impl->enqueueSubmit(batch);
}
void GSThreadedBackend::BeginTransfer(const GSTransferCommand &command)
{
    m_impl->enqueue({Impl::Op::Transfer, command});
}
void GSThreadedBackend::UploadImage(const uint8_t *data, uint32_t size)
{
    if (size != 0u && !data)
        throw std::invalid_argument("GS upload data is null");
    m_impl->enqueueUpload(data, size);
}
void GSThreadedBackend::Flush() { m_impl->enqueue({Impl::Op::Flush, {}}, true); }
void GSThreadedBackend::TextureFlush() { m_impl->enqueue({Impl::Op::TextureFlush, {}}); }
void GSThreadedBackend::Sync(GSSyncReason reason)
{
    m_impl->observe([&](auto &b) { b.Sync(reason); });
}
PresentationFrame GSThreadedBackend::Present(const GSPresentationRequest &request)
{
    if (SupportsPreparedPresentation())
        return DisplayPreparedPresentation(PreparePresentation(request));
    return m_impl->observe([&](auto &b) { return b.Present(request); });
}
bool GSThreadedBackend::SupportsPreparedPresentation() const
{
    return m_impl->backend->SupportsPreparedPresentation();
}
GSPresentationTicket GSThreadedBackend::PreparePresentation(const GSPresentationRequest &request)
{
    if (!SupportsPreparedPresentation()) return {};
    auto result = std::make_shared<Impl::PresentationResult>();
    auto ticket = std::make_shared<Impl::PresentationTicket>(m_impl->identity, result);
    ticket->sourceVsyncTick = request.vsyncTick;
    m_impl->enqueue({Impl::Op::Prepare, Impl::Prepare{request, std::move(result)}}, true);
    return ticket;
}
PresentationFrame GSThreadedBackend::DisplayPreparedPresentation(const GSPresentationTicket &ticket)
{
    const auto *prepared = dynamic_cast<const Impl::PresentationTicket *>(ticket.get());
    if (!prepared || prepared->owner != m_impl->identity)
        throw std::invalid_argument("GS presentation ticket belongs to another backend");
    GSPresentationTicket frame;
    {
        std::unique_lock lock(prepared->result->mutex);
        prepared->result->ready.wait(lock, [&] { return prepared->result->completed; });
        if (prepared->result->error) std::rethrow_exception(prepared->result->error);
        frame = prepared->result->frame;
    }
    return m_impl->backend->DisplayPreparedPresentation(frame);
}
void GSThreadedBackend::CancelPreparedPresentations() noexcept
{
    m_impl->backend->CancelPreparedPresentations();
}
bool GSThreadedBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    return m_impl->observe([&](auto &b) { return b.ClearFramebuffer(context, rgba); });
}
uint32_t GSThreadedBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t size)
{
    return m_impl->observe([&](auto &b) { return b.ConsumeLocalToHostBytes(dst, size); });
}
uint32_t GSThreadedBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    return m_impl->observe([&](auto &b) { return b.ReadVram(psm, base, bw, x, y); });
}
void GSThreadedBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    m_impl->enqueue({Impl::Op::Write, Impl::Pixel{psm, base, bw, x, y, value}});
}
void GSThreadedBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    m_impl->observe([&](auto &b) { b.SnapshotVram(out); });
}
GSTransferSnapshot GSThreadedBackend::GetTransferSnapshot() const
{
    return m_impl->observe([](auto &b) { return b.GetTransferSnapshot(); });
}
