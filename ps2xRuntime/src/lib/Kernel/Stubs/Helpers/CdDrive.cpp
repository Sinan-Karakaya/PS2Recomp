#include "CdDrive.h"

#include <algorithm>
#include <utility>

namespace ps2_stubs
{
    CdDrive::~CdDrive()
    {
        quiesce();
    }

    bool CdDrive::busy() const noexcept
    {
        return m_busy;
    }

    uint64_t CdDrive::serial() const noexcept
    {
        return m_serial;
    }

    bool CdDrive::start(size_t byteCount, Read read, Post post, Done done)
    {
        // Only one command at a time, like the hardware. m_busy belongs to the
        // EE thread, so it is checked without the mailbox lock.
        if (m_busy)
        {
            return false;
        }

        m_busy = true;
        ++m_serial;
        m_aborted = false;
        m_done = std::move(done);
        m_byteCount = byteCount;

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_job = Job{std::move(read), std::move(post), byteCount, m_serial};
            m_hasJob = true;
        }

        // The worker is started lazily, so an unused drive owns no thread.
        if (!m_worker.joinable())
        {
            m_worker = std::thread([this] { workerLoop(); });
        }
        m_cv.notify_one();
        return true;
    }

    void CdDrive::abort() noexcept
    {
        // The read is blocking I/O and cannot be cancelled, so the drive stays
        // busy until the worker finishes. Only the copy to RDRAM is skipped;
        // the Done callback decides that from the aborted flag.
        if (m_busy)
        {
            m_aborted = true;
        }
    }

    void CdDrive::quiesce()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_cv.notify_all();

        // join() waits for an accepted job, including its post() call. The
        // completion it posts may still be queued; complete() drops it because
        // m_busy is false, or because m_serial has moved on after a new start().
        if (m_worker.joinable())
        {
            m_worker.join();
        }

        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = false;
        m_hasJob = false;
        m_busy = false;
        m_aborted = false;
        m_done = nullptr;
    }

    void CdDrive::workerLoop()
    {
        for (;;)
        {
            Job job;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cv.wait(lock, [this] { return m_stop || m_hasJob; });
                if (!m_hasJob)
                {
                    // Stop was requested and no accepted job is left.
                    return;
                }
                job = std::move(m_job);
                m_hasJob = false;
            }

            // The worker owns m_staging while a job is in flight. The EE thread
            // reads it only inside complete(), after post() hands the job back.
            m_staging.resize(job.byteCount);
            int32_t error = 0;
            try
            {
                error = job.read(m_staging.data(), job.byteCount);
            }
            catch (...)
            {
                error = -1;
                std::fill(m_staging.begin(), m_staging.end(), static_cast<uint8_t>(0));
            }

            // Post outside the mailbox lock: it takes its own lock on the EE side.
            const uint64_t serial = job.serial;
            job.post([this, serial, error] { complete(serial, error); });
        }
    }

    void CdDrive::complete(uint64_t serial, int32_t error)
    {
        // Runs on the EE thread through post(). Drops completions for a command
        // that was quiesced or replaced.
        if (!m_busy || serial != m_serial)
        {
            return;
        }

        // Free the drive before calling Done, so Done and anything it wakes
        // see it idle.
        Done done = std::move(m_done);
        m_done = nullptr;
        const bool aborted = m_aborted;
        m_busy = false;
        m_aborted = false;
        done(error, m_staging.data(), m_byteCount, aborted);
    }
}
