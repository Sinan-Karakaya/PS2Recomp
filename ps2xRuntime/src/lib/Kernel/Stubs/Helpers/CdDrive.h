#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ps2_stubs
{
    // Host drive for asynchronous CD reads. Like the real drive, it runs one
    // command at a time; the command itself runs on a worker thread.
    //
    // Thread rules:
    // - busy(), serial(), start(), abort(), quiesce(), the destructor and the
    //   Done callback all belong to the EE thread.
    // - Read runs on the worker. It may only write the buffer it receives. It
    //   must not touch RDRAM, the scheduler or any CD global.
    // - Post is called by the worker. It must be thread-safe, must not throw,
    //   and must run the task on the EE thread. Its mutex (like the scheduler's
    //   postHostCompletion) is what makes the worker's writes to the staging
    //   buffer visible to the EE thread inside Done.
    // - The EE thread must not write to the staging buffer, and Done must not
    //   call start() before it has finished reading the data pointer, because
    //   the next job may resize the staging buffer.
    class CdDrive
    {
    public:
        // Runs on the worker. Returns 0 on success, negative on error.
        using Read = std::function<int32_t(uint8_t *dst, size_t byteCount)>;
        // Schedules a task on the EE thread. Must not throw.
        using Post = std::function<void(std::function<void()>)>;
        // Runs on the EE thread. data is valid only during the call. aborted is
        // true if abort() was called while the command was in flight.
        using Done = std::function<void(int32_t error, const uint8_t *data, size_t byteCount, bool aborted)>;

        CdDrive() = default;
        CdDrive(const CdDrive &) = delete;
        CdDrive &operator=(const CdDrive &) = delete;
        CdDrive(CdDrive &&) = delete;
        CdDrive &operator=(CdDrive &&) = delete;
        ~CdDrive();

        bool busy() const noexcept;
        uint64_t serial() const noexcept;
        bool start(size_t byteCount, Read read, Post post, Done done);
        void abort() noexcept;
        void quiesce();

    private:
        struct Job
        {
            Read read;
            Post post;
            size_t byteCount = 0;
            uint64_t serial = 0;
        };

        void workerLoop();
        void complete(uint64_t serial, int32_t error);

        // Mailbox between the EE thread and the worker: accessed only under m_mutex.
        std::mutex m_mutex;
        std::condition_variable m_cv;
        Job m_job;
        bool m_hasJob = false;
        bool m_stop = false;
        std::thread m_worker;

        // EE-thread state: no lock, accessed only on the EE thread.
        Done m_done;
        size_t m_byteCount = 0;
        bool m_busy = false;
        bool m_aborted = false;
        uint64_t m_serial = 0;

        // Written by the worker while a job is in flight; read by the EE thread in complete().
        std::vector<uint8_t> m_staging;
    };
}
