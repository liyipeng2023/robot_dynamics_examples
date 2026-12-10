/**
 * topo_controller.cpp (v7 — Pure Remote RDL Dynamics Engine: RNEA / CRBA / ABA)
 * Cross-Platform (Windows / macOS / Linux / Raspberry Pi) C++17 RDL Dynamics Server.
 *
 * Architecture:
 *   - Local MuJoCo handles ALL physical modeling (including optional coupler compliance)
 *     and closed-loop control, then streams pure state snapshots (q, qd, qdd, tau, gravity)
 *     and topology metadata to this remote C++ RDL server.
 *   - This server reconstructs the nominal rigid-body kinematic graph off-RT (Shadow Graph
 *     double-buffer swap) and runs ONLY the three core Featherstone dynamics algorithms
 *     inside the 1 kHz zero-allocation RT loop with individual microsecond profiling:
 *       1. RNEA (Inverse Dynamics)      : tau_rnea = M(q)*qdd + C(q,qd)*qd + g(q) + D*qd
 *       2. CRBA (Composite Rigid Body)  : M(q) (active_dof x active_dof)
 *       3. ABA  (Articulated-Body Algo) : qdd_aba = M(q)^{-1} * (tau - D*qd - C(q,qd)*qd - g(q))
 *   - Supports Revolute (1-DOF) AND Spherical SO(3) Ball (3-DOF) joints across all 3 scenes:
 *       - Scene 0 (SCENE_UR_SERIAL)     : 0 -> 1 -> ... -> 6 DOF
 *       - Scene 1 (SCENE_DUAL_BRANCH)   : 0 -> 1 -> ... -> 8 DOF
 *       - Scene 2 (SCENE_X_QUAD_BRANCH) : 0 -> 3 (Spherical Ball Base) -> 4 -> ... -> 11 DOF
 *
 * Quick Standalone Build:
 *   Linux  : g++ -std=c++17 -O3 -Wall -Wextra -pthread topo_controller.cpp -o rdl_topo_controller -lrt
 *   macOS  : clang++ -std=c++17 -O3 -Wall -Wextra -pthread topo_controller.cpp -o rdl_topo_controller
 *   Windows: cl /std:c++17 /O2 /EHsc topo_controller.cpp ws2_32.lib winmm.lib
 */

#include "topo_protocol.hpp"

// ============================================================================
// Platform Abstraction Headers (Windows / macOS / Linux)
// ============================================================================
#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <windows.h>
    #include <mmsystem.h>
    #ifdef _MSC_VER
        #pragma comment(lib, "ws2_32.lib")
        #pragma comment(lib, "winmm.lib")
    #endif
#else
    #include <arpa/inet.h>
    #include <fcntl.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <poll.h>
    #include <pthread.h>
    #include <sys/mman.h>
    #include <sys/socket.h>
    #include <unistd.h>
    #if defined(__linux__)
        #include <sched.h>
        #include <ctime>
    #elif defined(__APPLE__)
        #include <mach/mach.h>
        #include <mach/mach_time.h>
        #include <mach/thread_policy.h>
    #endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <string>
#include <thread>

#define USE_REAL_RDL 
#ifdef USE_REAL_RDL
#include <graph.h>
#include <robot_dynamics.h>
#if defined(__has_include)
    #if __has_include(<Eigen/Core>)
        #include <Eigen/Core>
        #define RDL_HAS_EIGEN_CORE 1
    #endif
#endif
#endif

// ============================================================================
// 1. Thread-Local Heap Allocation Auditor (Proves Zero-Allocation in RT Loop)
// ============================================================================
namespace {
thread_local bool g_in_rt_critical_section = false;
std::atomic<uint32_t> g_rt_heap_alloc_count{0};
constexpr double kPi = 3.14159265358979323846;
} // namespace

void* operator new(std::size_t sz) {
    if (g_in_rt_critical_section) {
        g_rt_heap_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

// ============================================================================
// 2. Cross-Platform OSAL Helpers (Clock, RT Priority, Sockets)
// ============================================================================
namespace osal {

using SteadyClock = std::chrono::steady_clock;

inline double elapsedUs(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline void sleepUs(int us) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
}

class PlatformEnv {
public:
    explicit PlatformEnv(bool enable_rt) : enable_rt_(enable_rt) {
#if defined(_WIN32)
        WSADATA wsa{};
        wsa_ok_ = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
        if (!wsa_ok_) {
            std::cerr << "[OSAL] WSAStartup failed!\n";
        }
        if (timeBeginPeriod(1) == TIMERR_NOERROR) {
            timer_1ms_ = true;
        }
#elif defined(__linux__)
        if (enable_rt_) {
            if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
                std::cerr << "[RT Warning] mlockall failed (" << std::strerror(errno)
                          << "). Run with sudo or CAP_IPC_LOCK for hard real-time.\n";
            } else {
                mlocked_ = true;
            }
        }
#else
        (void)enable_rt_;
#endif
    }

    ~PlatformEnv() {
#if defined(_WIN32)
        if (timer_1ms_) timeEndPeriod(1);
        if (wsa_ok_) WSACleanup();
#elif defined(__linux__)
        if (mlocked_) ::munlockall();
#endif
    }

    bool ok() const {
#if defined(_WIN32)
        return wsa_ok_;
#else
        return true;
#endif
    }

private:
    bool enable_rt_ = false;
#if defined(_WIN32)
    bool wsa_ok_ = false;
    bool timer_1ms_ = false;
#elif defined(__linux__)
    bool mlocked_ = false;
#endif
};

inline void configureRtThread(int cpu_idx) {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_idx, &cpuset);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
        std::cerr << "[RT Warning] Failed to pin RT thread to CPU " << cpu_idx << "\n";
    }
    sched_param sp{};
    sp.sched_priority = 90;
    if (::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp) != 0) {
        std::cerr << "[RT Warning] Failed to set SCHED_FIFO prio 90 ("
                  << std::strerror(errno) << "). Running under standard scheduler.\n";
    } else {
        std::cout << "[RT/Linux] Hard RT 1 kHz thread locked on CPU " << cpu_idx
                  << " (SCHED_FIFO prio 90)\n";
    }
#elif defined(__APPLE__)
    (void)cpu_idx;
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    const double ns_to_abs = static_cast<double>(tb.denom) / static_cast<double>(tb.numer);

    thread_time_constraint_policy_data_t policy{};
    policy.period      = static_cast<uint32_t>(1000000.0 * ns_to_abs);
    policy.computation = static_cast<uint32_t>(200000.0  * ns_to_abs);
    policy.constraint  = static_cast<uint32_t>(500000.0  * ns_to_abs);
    policy.preemptible = 1;

    kern_return_t kr = thread_policy_set(
        pthread_mach_thread_np(pthread_self()),
        THREAD_TIME_CONSTRAINT_POLICY,
        reinterpret_cast<thread_policy_t>(&policy),
        THREAD_TIME_CONSTRAINT_POLICY_COUNT
    );
    if (kr == KERN_SUCCESS) {
        std::cout << "[RT/macOS] Enabled Mach THREAD_TIME_CONSTRAINT_POLICY (1 kHz)\n";
    } else {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::cout << "[RT/macOS] Enabled QOS_CLASS_USER_INTERACTIVE fallback\n";
    }
#elif defined(_WIN32)
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL)) {
        std::cout << "[RT/Windows] Enabled THREAD_PRIORITY_TIME_CRITICAL\n";
    } else {
        std::cerr << "[RT/Windows] Failed to elevate thread priority\n";
    }
    if (cpu_idx >= 0 && cpu_idx < 64) {
        DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << cpu_idx);
        SetThreadAffinityMask(GetCurrentThread(), mask);
    }
#endif
}

class PeriodicTimer1kHz {
public:
    PeriodicTimer1kHz() { reset(); }

    void reset() {
#if defined(__linux__)
        clock_gettime(CLOCK_MONOTONIC, &next_ts_);
#else
        next_tp_ = SteadyClock::now();
#endif
    }

    double waitNextTickUs() {
#if defined(__linux__)
        next_ts_.tv_nsec += 1000000L;
        if (next_ts_.tv_nsec >= 1000000000L) {
            next_ts_.tv_nsec -= 1000000000L;
            next_ts_.tv_sec += 1;
        }
        ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_ts_, nullptr);
        timespec wake_ts{};
        clock_gettime(CLOCK_MONOTONIC, &wake_ts);
        return std::abs((wake_ts.tv_sec - next_ts_.tv_sec) * 1e6 +
                        (wake_ts.tv_nsec - next_ts_.tv_nsec) * 1e-3);
#else
        next_tp_ += std::chrono::microseconds(1000);
        auto now = SteadyClock::now();
        if (now > next_tp_ + std::chrono::milliseconds(20)) {
            // Re-anchor cleanly if OS suspended the process so we never spin in a catch-up storm
            next_tp_ = now;
        }
        if (now < next_tp_) {
            auto coarse_target = next_tp_ - std::chrono::microseconds(180);
            if (now < coarse_target) {
                std::this_thread::sleep_until(coarse_target);
            }
            while (SteadyClock::now() < next_tp_) {
                std::this_thread::yield();
            }
        }
        return std::abs(elapsedUs(next_tp_, SteadyClock::now()));
#endif
    }

private:
#if defined(__linux__)
    timespec next_ts_{};
#else
    SteadyClock::time_point next_tp_{};
#endif
};

#if defined(_WIN32)
    using SocketHandle = SOCKET;
    static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
    using SockLen = int;
#else
    using SocketHandle = int;
    static constexpr SocketHandle kInvalidSocket = -1;
    using SockLen = socklen_t;
#endif

inline void closeSocket(SocketHandle s) {
    if (s == kInvalidSocket) return;
#if defined(_WIN32)
    ::closesocket(s);
#else
    ::close(s);
#endif
}

inline bool setNonBlocking(SocketHandle s, bool non_blocking) {
#if defined(_WIN32)
    u_long mode = non_blocking ? 1UL : 0UL;
    return ::ioctlsocket(s, FIONBIO, &mode) == 0;
#else
    int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    if (non_blocking) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return ::fcntl(s, F_SETFL, flags) == 0;
#endif
}

inline void disableSigPipe(SocketHandle s) {
#if defined(__APPLE__)
    int one = 1;
    ::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)s;
#endif
}

inline bool lastErrorWouldBlock() {
#if defined(_WIN32)
    int e = WSAGetLastError();
    return (e == WSAEWOULDBLOCK || e == WSAEINTR);
#else
    return (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
#endif
}

inline int pollReadable(SocketHandle s, int timeout_ms) {
#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = POLLRDNORM;
    int r = ::WSAPoll(&pfd, 1, timeout_ms);
    if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return -2;
    return r;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    int r = ::poll(&pfd, 1, timeout_ms);
    if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return -2;
    return r;
#endif
}

inline int sendFlags() {
#if defined(__linux__)
    return MSG_NOSIGNAL;
#else
    return 0;
#endif
}

} // namespace osal

// ============================================================================
// 3. Fixed-Size Stack-Only Featherstone Spatial Algebra (RNEA + CRBA + ABA)
// ============================================================================
namespace rdl_rt {

struct Vec3 {
    double d[3]{0.0, 0.0, 0.0};
    double& operator[](int i) { return d[i]; }
    double operator[](int i) const { return d[i]; }
};

struct Mat3 {
    double d[3][3]{};
    static Mat3 identity() {
        Mat3 m;
        m.d[0][0] = m.d[1][1] = m.d[2][2] = 1.0;
        return m;
    }
    static Mat3 diag(double a, double b, double c) {
        Mat3 m;
        m.d[0][0] = a; m.d[1][1] = b; m.d[2][2] = c;
        return m;
    }
    static Mat3 skew(const Vec3& v) {
        Mat3 m;
        m.d[0][1] = -v[2]; m.d[0][2] =  v[1];
        m.d[1][0] =  v[2]; m.d[1][2] = -v[0];
        m.d[2][0] = -v[1]; m.d[2][1] =  v[0];
        return m;
    }
    static Mat3 rotAxis(int axis, double angle) {
        double c = std::cos(angle);
        double s = std::sin(angle);
        Mat3 m = identity();
        if (axis == 0) {
            m.d[1][1] = c; m.d[1][2] = -s;
            m.d[2][1] = s; m.d[2][2] =  c;
        } else if (axis == 1) {
            m.d[0][0] =  c; m.d[0][2] = s;
            m.d[2][0] = -s; m.d[2][2] = c;
        } else {
            m.d[0][0] = c; m.d[0][1] = -s;
            m.d[1][0] = s; m.d[1][1] =  c;
        }
        return m;
    }
    static Mat3 fromQuat(const double q[4]) {
        double w = q[0], x = q[1], y = q[2], z = q[3];
        double n2 = w * w + x * x + y * y + z * z;
        if (n2 < 1e-12) return identity();
        double inv_n = 1.0 / std::sqrt(n2);
        w *= inv_n; x *= inv_n; y *= inv_n; z *= inv_n;
        Mat3 m;
        m.d[0][0] = 1.0 - 2.0 * (y * y + z * z);
        m.d[0][1] = 2.0 * (x * y - w * z);
        m.d[0][2] = 2.0 * (x * z + w * y);
        m.d[1][0] = 2.0 * (x * y + w * z);
        m.d[1][1] = 1.0 - 2.0 * (x * x + z * z);
        m.d[1][2] = 2.0 * (y * z - w * x);
        m.d[2][0] = 2.0 * (x * z - w * y);
        m.d[2][1] = 2.0 * (y * z + w * x);
        m.d[2][2] = 1.0 - 2.0 * (x * x + y * y);
        return m;
    }
    Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.d[i][j] = d[j][i];
        return r;
    }
    // Exact closed-form 3x3 inverse for SPD articulated inertia block D_i (zero allocation)
    Mat3 inverse3x3() const {
        double c00 =  (d[1][1] * d[2][2] - d[1][2] * d[2][1]);
        double c01 = -(d[1][0] * d[2][2] - d[1][2] * d[2][0]);
        double c02 =  (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
        double c10 = -(d[0][1] * d[2][2] - d[0][2] * d[2][1]);
        double c11 =  (d[0][0] * d[2][2] - d[0][2] * d[2][0]);
        double c12 = -(d[0][0] * d[2][1] - d[0][1] * d[2][0]);
        double c20 =  (d[0][1] * d[1][2] - d[0][2] * d[1][1]);
        double c21 = -(d[0][0] * d[1][2] - d[0][2] * d[1][0]);
        double c22 =  (d[0][0] * d[1][1] - d[0][1] * d[1][0]);
        double det = d[0][0] * c00 + d[0][1] * c01 + d[0][2] * c02;
        if (std::abs(det) < 1e-18) return identity();
        double inv_det = 1.0 / det;
        Mat3 r;
        r.d[0][0] = c00 * inv_det; r.d[0][1] = c10 * inv_det; r.d[0][2] = c20 * inv_det;
        r.d[1][0] = c01 * inv_det; r.d[1][1] = c11 * inv_det; r.d[1][2] = c21 * inv_det;
        r.d[2][0] = c02 * inv_det; r.d[2][1] = c12 * inv_det; r.d[2][2] = c22 * inv_det;
        return r;
    }
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) {
    return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}};
}

inline Vec3 mat3MulVec(const Mat3& A, const Vec3& v) {
    Vec3 r;
    for (int i = 0; i < 3; ++i)
        r[i] = A.d[i][0] * v[0] + A.d[i][1] * v[1] + A.d[i][2] * v[2];
    return r;
}

inline Mat3 mat3Mul(const Mat3& A, const Mat3& B) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.d[i][j] = A.d[i][0] * B.d[0][j] + A.d[i][1] * B.d[1][j] + A.d[i][2] * B.d[2][j];
    return r;
}

struct Vec6 {
    double d[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double& operator[](int i) { return d[i]; }
    double operator[](int i) const { return d[i]; }
};

struct Mat6 {
    double d[6][6]{};
};

inline Vec6 operator+(const Vec6& a, const Vec6& b) {
    Vec6 r;
    for (int i = 0; i < 6; ++i) r[i] = a[i] + b[i];
    return r;
}

inline Vec6 mat6MulVec(const Mat6& A, const Vec6& v) {
    Vec6 r;
    for (int i = 0; i < 6; ++i) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) s += A.d[i][j] * v[j];
        r[i] = s;
    }
    return r;
}

inline Vec6 mat6TransMulVec(const Mat6& A, const Vec6& v) {
    Vec6 r;
    for (int i = 0; i < 6; ++i) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) s += A.d[j][i] * v[j];
        r[i] = s;
    }
    return r;
}

inline Mat6 mat6Add(const Mat6& A, const Mat6& B) {
    Mat6 r;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            r.d[i][j] = A.d[i][j] + B.d[i][j];
    return r;
}

inline Mat6 spatialInertiaTransform(const Mat6& X, const Mat6& I) {
    Mat6 IX;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += I.d[i][k] * X.d[k][j];
            IX.d[i][j] = s;
        }
    Mat6 r;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += X.d[k][i] * IX.d[k][j];
            r.d[i][j] = s;
        }
    return r;
}

inline Mat6 spatialTransform(const Mat3& R, const Vec3& p) {
    Mat3 Rt = R.transpose();
    Mat3 p_hat = Mat3::skew(p);
    Mat3 neg_Rt_p = mat3Mul(Rt, p_hat);
    Mat6 X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            X.d[i][j]         =  Rt.d[i][j];
            X.d[i + 3][j]     = -neg_Rt_p.d[i][j];
            X.d[i + 3][j + 3] =  Rt.d[i][j];
        }
    }
    return X;
}

inline Mat6 spatialInertia(double m, const Vec3& com, const Mat3& I_com) {
    Mat3 c_hat = Mat3::skew(com);
    Mat3 c_hat_t = c_hat.transpose();
    Mat3 c_cc = mat3Mul(c_hat, c_hat_t);
    Mat6 I_sp;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            I_sp.d[i][j]         = I_com.d[i][j] + m * c_cc.d[i][j];
            I_sp.d[i][j + 3]     = m * c_hat.d[i][j];
            I_sp.d[i + 3][j]     = m * c_hat_t.d[i][j];
            I_sp.d[i + 3][j + 3] = (i == j) ? m : 0.0;
        }
    }
    return I_sp;
}

inline Vec6 spatialCrossMotion(const Vec6& v, const Vec6& u) {
    Vec6 r;
    r[0] = v[1] * u[2] - v[2] * u[1];
    r[1] = v[2] * u[0] - v[0] * u[2];
    r[2] = v[0] * u[1] - v[1] * u[0];
    r[3] = (v[4] * u[2] - v[5] * u[1]) + (v[1] * u[5] - v[2] * u[4]);
    r[4] = (v[5] * u[0] - v[3] * u[2]) + (v[2] * u[3] - v[0] * u[5]);
    r[5] = (v[3] * u[1] - v[4] * u[0]) + (v[0] * u[4] - v[1] * u[3]);
    return r;
}

inline Vec6 spatialCrossForce(const Vec6& v, const Vec6& f) {
    Vec6 r;
    r[0] = (v[1] * f[2] - v[2] * f[1]) + (v[4] * f[5] - v[5] * f[4]);
    r[1] = (v[2] * f[0] - v[0] * f[2]) + (v[5] * f[3] - v[3] * f[5]);
    r[2] = (v[0] * f[1] - v[1] * f[0]) + (v[3] * f[4] - v[4] * f[3]);
    r[3] = v[1] * f[5] - v[2] * f[4];
    r[4] = v[2] * f[3] - v[0] * f[5];
    r[5] = v[0] * f[4] - v[1] * f[3];
    return r;
}

inline Mat6 spherePayloadInertia(double mass, double radius = 0.055) {
    double i_sph = 0.4 * mass * radius * radius;
    return spatialInertia(mass, {{0.0, 0.0, 0.0}}, Mat3::diag(i_sph, i_sph, i_sph));
}

inline Mat6 collarInertia() {
    return spatialInertia(0.25, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0008, 0.0008, 0.0008));
}

enum class JointType : uint8_t {
    REVOLUTE  = 0, // nq = 1, nv = 1 (single axis 0/1/2)
    SPHERICAL = 1, // nq = 4 (unit quat [w,x,y,z]), nv = 3 (local body-frame omega [wx,wy,wz])
};

struct DynamicNode {
    int       mod_idx = 0;
    int       q_idx = 0;
    int       v_idx = 0;
    int       act_v_idx = 0;
    int       parent_idx = -1;
    JointType type = JointType::REVOLUTE;
    int       axis = 1;
    Vec3      offset_pos{};
    Mat3      fixed_rot = Mat3::identity();
    Mat6      I_sp{};
    double    armature = 0.02;
    double    damping = 0.0;

    int nv() const { return (type == JointType::SPHERICAL) ? 3 : 1; }
    int nq() const { return (type == JointType::SPHERICAL) ? 4 : 1; }
};

#ifdef USE_REAL_RDL
// Canonical +Z axis alignment matrix R_a such that R_a * e_z = physical joint axis:
//   +X axis -> R_y(+pi/2), +Y axis -> R_x(-pi/2), +Z / SPHERICAL -> I_3.
// Guarantees R_a * R_z(q) * R_a^T == R_axis(q) with zero coordinate distortion.
inline Mat3 canonicalAxisRot(JointType type, int axis) {
    if (type == JointType::SPHERICAL || axis == 2) {
        return Mat3::identity();
    }
    if (axis == 0) {
        Mat3 R{};
        R.d[0][0] =  0.0; R.d[0][1] = 0.0; R.d[0][2] = 1.0;
        R.d[1][0] =  0.0; R.d[1][1] = 1.0; R.d[1][2] = 0.0;
        R.d[2][0] = -1.0; R.d[2][1] = 0.0; R.d[2][2] = 0.0;
        return R;
    }
    Mat3 R{};
    R.d[0][0] = 1.0; R.d[0][1] =  0.0; R.d[0][2] = 0.0;
    R.d[1][0] = 0.0; R.d[1][1] =  0.0; R.d[1][2] = 1.0;
    R.d[2][0] = 0.0; R.d[2][1] = -1.0; R.d[2][2] = 0.0;
    return R;
}

// Packs a 3x3 rotation R and 3x1 translation p into a 16-element column-major 4x4 matrix
// matching Eigen::Matrix4d::data() expected by RDL::RobotDynamics::set_fixed_transformation().
inline void packColMajorTransform(const Mat3& R, const Vec3& p, double T_col[16]) {
    std::memset(T_col, 0, 16 * sizeof(double));
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            T_col[col * 4 + row] = R.d[row][col];
        }
    }
    T_col[12] = p[0];
    T_col[13] = p[1];
    T_col[14] = p[2];
    T_col[15] = 1.0;
}
#endif

struct RdlModelSlot {
    uint32_t scene_id = SCENE_UR_SERIAL;
    uint32_t epoch = 0;
    uint32_t flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t applied_module_mask = 0x000u;
    int num_nodes = 0;
    int active_dof = 0;
    double rebuild_us = 0.0;
    DynamicNode nodes[kMaxNv]{};

#ifdef USE_REAL_RDL
    RDL::Graph*         rdl_graph_ptr        = nullptr;
    RDL::RobotDynamics* rdl_dyn_ptr          = nullptr;
    bool                use_real_rdl_active  = false;
    bool                built_space_0g       = false;
    mutable bool        rt_zero_grav_applied = false;
#endif

    RdlModelSlot() = default;
    RdlModelSlot(const RdlModelSlot&) = delete;
    RdlModelSlot& operator=(const RdlModelSlot&) = delete;

    ~RdlModelSlot() {
#ifdef USE_REAL_RDL
        releaseRealRdl();
#endif
    }

#ifdef USE_REAL_RDL
    void releaseRealRdl() {
        // Destroy RobotDynamics first, then its underlying Graph
        if (rdl_dyn_ptr != nullptr) {
            RDL::deleteRobotDynamics(rdl_dyn_ptr);
            rdl_dyn_ptr = nullptr;
        }
        if (rdl_graph_ptr != nullptr) {
            RDL::deleteGraph(rdl_graph_ptr);
            rdl_graph_ptr = nullptr;
        }
        use_real_rdl_active = false;
        built_space_0g = false;
        rt_zero_grav_applied = false;
    }

    // Builds the real RDL::Graph + RDL::RobotDynamics model strictly off the RT thread:
    //   createGraph -> add_edge -> createRobotDynamics -> set_fixed_transformation
    //   -> set_joint_type -> set_dyn_param -> build_model -> set_spatial_gravitational_acc
    void buildRealRdlFromNodes(bool is_space_0g) {
        releaseRealRdl();
        if (num_nodes <= 0 || active_dof <= 0) return;

        bool has_spherical = false;
        for (int i = 0; i < num_nodes; ++i) {
            if (nodes[i].type == JointType::SPHERICAL) {
                has_spherical = true;
                break;
            }
        }
#ifndef RDL_ENABLE_SPHERICAL_API
        // If RDL SDK does not expose RDL::JointType::SPHERICAL, Scene 2 falls back cleanly
        // to the built-in SO(3) Featherstone engine while Scene 0 & Scene 1 run on Real RDL.
        if (has_spherical) {
            use_real_rdl_active = false;
            return;
        }
#endif

        // 1. Construct topology graph: link 0 = fixed world base, links 1..num_nodes = active bodies
        const int total_links = num_nodes + 1;
        rdl_graph_ptr = RDL::createGraph(total_links);
        for (int i = 0; i < num_nodes; ++i) {
            const int rdl_parent = (nodes[i].parent_idx < 0) ? 0 : (nodes[i].parent_idx + 1);
            const int rdl_child  = i + 1;
            rdl_graph_ptr->add_edge(rdl_parent, rdl_child);
        }

        // 2. Create RobotDynamics bound to the topology graph
        rdl_dyn_ptr = RDL::createRobotDynamics(rdl_graph_ptr);

        // Precompute canonical +Z alignment rotation R_a for every active link
        Mat3 R_align[kMaxNv];
        for (int i = 0; i < num_nodes; ++i) {
            R_align[i] = canonicalAxisRot(nodes[i].type, nodes[i].axis);
        }

        // 3. Configure fixed transform, joint type, and COM inertial parameters for each link 1..N
        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            const int rdl_id = i + 1;

            // (a) Fixed parent-to-child transform in canonical +Z joint frames:
            //     R_can = R_a(parent)^T * R_fix * R_a(child),  p_can = R_a(parent)^T * p_off
            const Mat3 R_p_t = (nd.parent_idx < 0) ? Mat3::identity() : R_align[nd.parent_idx].transpose();
            const Mat3 R_c   = R_align[i];
            const Mat3 R_can = mat3Mul(mat3Mul(R_p_t, nd.fixed_rot), R_c);
            const Vec3 p_can = mat3MulVec(R_p_t, nd.offset_pos);

            double T_col[16];
            packColMajorTransform(R_can, p_can, T_col);
            rdl_dyn_ptr->set_fixed_transformation(rdl_id, T_col, 16);

            // (b) Joint type (exact API from test_6DOF_dynamics.cpp / test_dual_floating_robots.cpp)
#ifdef RDL_ENABLE_SPHERICAL_API
            if (nd.type == JointType::SPHERICAL) {
                rdl_dyn_ptr->set_joint_type(rdl_id, RDL::JointType::SPHERICAL, 0);
            } else {
                rdl_dyn_ptr->set_joint_type(rdl_id, RDL::JointType::REVOLUTE, 0);
            }
#else
            rdl_dyn_ptr->set_joint_type(rdl_id, RDL::JointType::REVOLUTE, 0);
#endif

            // (c) Extract (mass, com, I_com) from fused spatial inertia I_sp (supports locked joints & 5kg payload)
            const double mass = nd.I_sp.d[3][3];
            Vec3 com{{0.0, 0.0, 0.0}};
            Mat3 I_com{};
            if (mass > 1e-12) {
                // Upper-right 3x3 block of I_sp is m * skew(com)
                com[0] = nd.I_sp.d[2][4] / mass;
                com[1] = nd.I_sp.d[0][5] / mass;
                com[2] = nd.I_sp.d[1][3] / mass;
                const double c2 = com[0] * com[0] + com[1] * com[1] + com[2] * com[2];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double shift = mass * (((r == c) ? c2 : 0.0) - com[r] * com[c]);
                        I_com.d[r][c] = nd.I_sp.d[r][c] - shift;
                    }
                }
                // Symmetrize to remove floating-point rounding asymmetry
                for (int r = 0; r < 3; ++r) {
                    for (int c = r + 1; c < 3; ++c) {
                        const double avg = 0.5 * (I_com.d[r][c] + I_com.d[c][r]);
                        I_com.d[r][c] = avg;
                        I_com.d[c][r] = avg;
                    }
                }
            }

            // Transform COM and COM-centered inertia tensor into canonical +Z link frame
            const Mat3 R_c_t   = R_c.transpose();
            const Vec3 com_can = mat3MulVec(R_c_t, com);
            const Mat3 Ic_can  = mat3Mul(mat3Mul(R_c_t, I_com), R_c);

            // RDL::DynamicParam(Ixx, Ixy, Ixz, Iyy, Iyz, Izz, mass, xc, yc, zc)
            RDL::DynamicParam dp(
                Ic_can.d[0][0], Ic_can.d[0][1], Ic_can.d[0][2],
                Ic_can.d[1][1], Ic_can.d[1][2], Ic_can.d[2][2],
                mass,
                com_can[0], com_can[1], com_can[2]
            );
            rdl_dyn_ptr->set_dyn_param(rdl_id, dp);
        }

        // 4. Finalize RDL internal kinematic/dynamic structures
        rdl_dyn_ptr->build_model();

        // 5. Configure gravity after build_model():
        //    Ground mode (-9.81 m/s^2 on Z) uses RDL's native default;
        //    Space 0g mode calls set_spatial_gravitational_acc(zero_acc, 6) exactly as in test_dual_floating_robots.cpp.
        built_space_0g = is_space_0g;
        rt_zero_grav_applied = is_space_0g;
        if (is_space_0g) {
            double zero_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            rdl_dyn_ptr->set_spatial_gravitational_acc(zero_acc, 6);
        }

        use_real_rdl_active = true;
    }

    inline void syncZeroGravityIfNeeded(const double grav[3]) const {
        if (!rdl_dyn_ptr) return;
        const bool is_zero = (std::abs(grav[0]) + std::abs(grav[1]) + std::abs(grav[2])) < 1e-6;
        if (is_zero && !rt_zero_grav_applied) {
            double zero_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            rdl_dyn_ptr->set_spatial_gravitational_acc(zero_acc, 6);
            rt_zero_grav_applied = true;
        }
    }

    // Zero-allocation stack packing of active generalized states (q, qd, qdd/tau)
    inline void packActiveState(const double q_full[kMaxNq],
                                const double qd_full[kMaxNv],
                                const double vec3_full[kMaxNv],
                                double q_act[kMaxNq],
                                double qd_act[kMaxNv],
                                double vec3_act[kMaxNv],
                                int& nq_act_out) const {
        int q_cur = 0;
        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            const int av = nd.act_v_idx;
            if (nd.type == JointType::SPHERICAL) {
                // MuJoCo quaternion is [w, x, y, z]; RDL (Eigen::Quaterniond) uses [x, y, z, w]
                q_act[q_cur + 0] = q_full[nd.q_idx + 1];
                q_act[q_cur + 1] = q_full[nd.q_idx + 2];
                q_act[q_cur + 2] = q_full[nd.q_idx + 3];
                q_act[q_cur + 3] = q_full[nd.q_idx + 0];
                for (int k = 0; k < 3; ++k) {
                    qd_act[av + k]   = qd_full[nd.v_idx + k];
                    vec3_act[av + k] = vec3_full[nd.v_idx + k];
                }
                q_cur += 4;
            } else {
                q_act[q_cur++] = q_full[nd.q_idx];
                qd_act[av]     = qd_full[nd.v_idx];
                vec3_act[av]   = vec3_full[nd.v_idx];
            }
        }
        nq_act_out = q_cur;
    }
#endif

    void reconstructFromTopology(uint32_t new_scene_id,
                                 uint32_t new_epoch,
                                 uint32_t new_flags,
                                 uint32_t effective_mask,
                                 double locked_joint_angle,
                                 double payload_mass) {
        auto t0 = osal::SteadyClock::now();

        scene_id = new_scene_id;
        epoch = new_epoch;
        flags = new_flags;
        num_nodes = 0;
        active_dof = 0;

        const bool reconfig_on = (new_flags & TOPO_FLAG_RECONFIG_ENABLED) != 0;
        const bool lock_fault  = reconfig_on && ((new_flags & TOPO_FLAG_LOCK_FAULT_JOINT) != 0);
        const bool has_payload = reconfig_on && ((new_flags & TOPO_FLAG_PAYLOAD_ATTACHED) != 0) && (payload_mass > 1e-6);

        if (new_scene_id == SCENE_DUAL_BRANCH) {
            buildDualBranchScene(effective_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        } else if (new_scene_id == SCENE_X_QUAD_BRANCH) {
            buildXQuadBranchScene(effective_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        } else {
            buildUrSerialScene(effective_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        }

        int v_cursor = 0;
        uint32_t mod_mask = 0;
        for (int i = 0; i < num_nodes; ++i) {
            nodes[i].act_v_idx = v_cursor;
            v_cursor += nodes[i].nv();
            mod_mask |= (1u << nodes[i].mod_idx);
        }
        active_dof = v_cursor;
        applied_module_mask = mod_mask;

#ifdef USE_REAL_RDL
        const bool is_space_0g = (new_flags & TOPO_FLAG_SPACE_0G_MODE) != 0;
        buildRealRdlFromNodes(is_space_0g);
#endif

        rebuild_us = osal::elapsedUs(t0, osal::SteadyClock::now());
    }

    // ------------------------------------------------------------------------
    // 1. RNEA: Inverse Dynamics  tau = M(q)*qdd + C(q,qd)*qd + g(q) + D*qd
    //    Writes directly into physical velocity slots tau_phys_out[0..kMaxNv-1]
    // ------------------------------------------------------------------------
    void rnea(const double q_full[kMaxNq],
              const double qd_full[kMaxNv],
              const double qdd_full[kMaxNv],
              const double grav[3],
              double tau_phys_out[kMaxNv]) const {
        std::memset(tau_phys_out, 0, kMaxNv * sizeof(double));
        if (num_nodes <= 0 || active_dof <= 0) return;

#ifdef USE_REAL_RDL
        if (use_real_rdl_active && rdl_dyn_ptr != nullptr) {
            double q_act[kMaxNq]{};
            double qd_act[kMaxNv]{};
            double qdd_act[kMaxNv]{};
            double tau_act[kMaxNv]{};
            int nq_act = 0;
            packActiveState(q_full, qd_full, qdd_full, q_act, qd_act, qdd_act, nq_act);
            syncZeroGravityIfNeeded(grav);

            // Exact RDL RNEA call sequence (matches test_6DOF_dynamics.cpp & test_6dof_arm_performance.cpp)
            rdl_dyn_ptr->forward_kinematics(q_act, static_cast<size_t>(nq_act));
            rdl_dyn_ptr->forward_iterations(qd_act, qdd_act, static_cast<size_t>(active_dof));
            rdl_dyn_ptr->backward_iterations(tau_act, static_cast<size_t>(active_dof));

            for (int i = 0; i < num_nodes; ++i) {
                const DynamicNode& nd = nodes[i];
                for (int k = 0; k < nd.nv(); ++k) {
                    const int av = nd.act_v_idx + k;
                    tau_phys_out[nd.v_idx + k] =
                        tau_act[av] + nd.armature * qdd_act[av] + nd.damping * qd_act[av];
                }
            }
            return;
        }
#endif

        Vec6 v[kMaxNv]{};
        Vec6 a[kMaxNv]{};
        Vec6 f[kMaxNv]{};
        Mat6 Xup[kMaxNv]{};

        const Vec6 a_grav = {{0.0, 0.0, 0.0, -grav[0], -grav[1], -grav[2]}};

        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            Mat3 R_j = (nd.type == JointType::SPHERICAL)
                           ? Mat3::fromQuat(q_full + nd.q_idx)
                           : Mat3::rotAxis(nd.axis, q_full[nd.q_idx]);
            Mat3 R = mat3Mul(nd.fixed_rot, R_j);
            Xup[i] = spatialTransform(R, nd.offset_pos);

            Vec6 vJ{};
            Vec6 aJ{};
            if (nd.type == JointType::SPHERICAL) {
                vJ[0] = qd_full[nd.v_idx + 0];
                vJ[1] = qd_full[nd.v_idx + 1];
                vJ[2] = qd_full[nd.v_idx + 2];
                aJ[0] = qdd_full[nd.v_idx + 0];
                aJ[1] = qdd_full[nd.v_idx + 1];
                aJ[2] = qdd_full[nd.v_idx + 2];
            } else {
                vJ[nd.axis] = qd_full[nd.v_idx];
                aJ[nd.axis] = qdd_full[nd.v_idx];
            }

            if (nd.parent_idx < 0) {
                v[i] = vJ;
                a[i] = mat6MulVec(Xup[i], a_grav) + aJ;
            } else {
                v[i] = mat6MulVec(Xup[i], v[nd.parent_idx]) + vJ;
                a[i] = mat6MulVec(Xup[i], a[nd.parent_idx]) + spatialCrossMotion(v[i], vJ) + aJ;
            }

            Vec6 Iv = mat6MulVec(nd.I_sp, v[i]);
            f[i] = mat6MulVec(nd.I_sp, a[i]) + spatialCrossForce(v[i], Iv);
        }

        for (int i = num_nodes - 1; i >= 0; --i) {
            const DynamicNode& nd = nodes[i];
            if (nd.type == JointType::SPHERICAL) {
                for (int k = 0; k < 3; ++k) {
                    const int pv = nd.v_idx + k;
                    tau_phys_out[pv] = f[i][k] + nd.armature * qdd_full[pv] + nd.damping * qd_full[pv];
                }
            } else {
                const int pv = nd.v_idx;
                tau_phys_out[pv] = f[i][nd.axis] + nd.armature * qdd_full[pv] + nd.damping * qd_full[pv];
            }
            if (nd.parent_idx >= 0) {
                f[nd.parent_idx] = f[nd.parent_idx] + mat6TransMulVec(Xup[i], f[i]);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. CRBA: Composite Rigid-Body Algorithm -> Mass Matrix M(q) (active_dof x active_dof)
    // ------------------------------------------------------------------------
    void crba(const double q_full[kMaxNq], double M_padded[kMaxNv * kMaxNv]) const {
        std::memset(M_padded, 0, kMaxNv * kMaxNv * sizeof(double));
        if (num_nodes <= 0 || active_dof <= 0) return;

#ifdef USE_REAL_RDL
        if (use_real_rdl_active && rdl_dyn_ptr != nullptr) {
            double q_act[kMaxNq]{};
            double dummy_v[kMaxNv]{};
            double M_act[kMaxNv * kMaxNv]{};
            int nq_act = 0;
            packActiveState(q_full, dummy_v, dummy_v, q_act, dummy_v, dummy_v, nq_act);

            // Exact pure-M(q) RDL CRBA overload (matches test_dual_floating_robots.cpp L176 & L318)
            rdl_dyn_ptr->forward_kinematics(q_act, static_cast<size_t>(nq_act));
            rdl_dyn_ptr->forward_dynamics_crba(M_act, static_cast<size_t>(active_dof));

            const int n = active_dof;
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ++c) {
                    // RDL writes column-major Eigen buffer: M(r, c) = M_act[c * n + r]
                    M_padded[r * kMaxNv + c] = M_act[c * n + r];
                }
            }
            for (int i = 0; i < num_nodes; ++i) {
                const DynamicNode& nd = nodes[i];
                for (int k = 0; k < nd.nv(); ++k) {
                    const int d = nd.act_v_idx + k;
                    M_padded[d * kMaxNv + d] += nd.armature;
                }
            }
            return;
        }
#endif

        Mat6 Xup[kMaxNv]{};
        Mat6 IC[kMaxNv]{};

        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            Mat3 R_j = (nd.type == JointType::SPHERICAL)
                           ? Mat3::fromQuat(q_full + nd.q_idx)
                           : Mat3::rotAxis(nd.axis, q_full[nd.q_idx]);
            Mat3 R = mat3Mul(nd.fixed_rot, R_j);
            Xup[i] = spatialTransform(R, nd.offset_pos);
            IC[i] = nd.I_sp;
        }

        for (int i = num_nodes - 1; i >= 0; --i) {
            int p = nodes[i].parent_idx;
            if (p >= 0) {
                IC[p] = mat6Add(IC[p], spatialInertiaTransform(Xup[i], IC[i]));
            }
        }

        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& ndi = nodes[i];
            const int nvi = ndi.nv();
            const int vi0 = ndi.act_v_idx;

            Vec6 F[3]{};
            if (ndi.type == JointType::SPHERICAL) {
                for (int c = 0; c < 3; ++c) {
                    for (int r = 0; r < 6; ++r) F[c][r] = IC[i].d[r][c];
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        double val = F[c][r] + ((r == c) ? ndi.armature : 0.0);
                        M_padded[(vi0 + r) * kMaxNv + (vi0 + c)] = val;
                    }
                }
            } else {
                for (int r = 0; r < 6; ++r) F[0][r] = IC[i].d[r][ndi.axis];
                M_padded[vi0 * kMaxNv + vi0] = F[0][ndi.axis] + ndi.armature;
            }

            int j = i;
            while (nodes[j].parent_idx >= 0) {
                for (int c = 0; c < nvi; ++c) {
                    F[c] = mat6TransMulVec(Xup[j], F[c]);
                }
                j = nodes[j].parent_idx;
                const DynamicNode& ndj = nodes[j];
                const int vj0 = ndj.act_v_idx;

                if (ndj.type == JointType::SPHERICAL) {
                    for (int ci = 0; ci < nvi; ++ci) {
                        for (int cj = 0; cj < 3; ++cj) {
                            double val = F[ci][cj];
                            M_padded[(vi0 + ci) * kMaxNv + (vj0 + cj)] = val;
                            M_padded[(vj0 + cj) * kMaxNv + (vi0 + ci)] = val;
                        }
                    }
                } else {
                    for (int ci = 0; ci < nvi; ++ci) {
                        double val = F[ci][ndj.axis];
                        M_padded[(vi0 + ci) * kMaxNv + vj0] = val;
                        M_padded[vj0 * kMaxNv + (vi0 + ci)] = val;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. ABA: O(n) Articulated-Body Algorithm (Forward Dynamics)
    //    Computes qdd = M(q)^{-1} * (tau - D*qd - C(q,qd)*qd - g(q))
    //    Supports both 1-DOF Revolute AND 3-DOF Spherical SO(3) Ball joints + armature.
    //    Writes directly into physical velocity slots qdd_phys_out[0..kMaxNv-1].
    // ------------------------------------------------------------------------
    void aba(const double q_full[kMaxNq],
             const double qd_full[kMaxNv],
             const double tau_full[kMaxNv],
             const double grav[3],
             double qdd_phys_out[kMaxNv],
             const double qdd_ref_full[kMaxNv] = nullptr) const {
        std::memset(qdd_phys_out, 0, kMaxNv * sizeof(double));
        if (num_nodes <= 0 || active_dof <= 0) return;

#ifdef USE_REAL_RDL
        if (use_real_rdl_active && rdl_dyn_ptr != nullptr) {
            double q_act[kMaxNq]{};
            double qd_act[kMaxNv]{};
            double tau_in_act[kMaxNv]{};
            double tau_eff[kMaxNv]{};
            double qdd_act[kMaxNv]{};
            int nq_act = 0;
            packActiveState(q_full, qd_full, tau_full, q_act, qd_act, tau_in_act, nq_act);
            syncZeroGravityIfNeeded(grav);

            // Convert motor-side MuJoCo torque to link-side rigid-body torque for RDL ABA:
            //   MuJoCo satisfies: (M_rigid + diag(armature)) * qdd + C*qd + g + D*qd = tau_in
            //   RDL ABA solves  :  M_rigid * qdd_aba + C*qd + g = tau_link
            //   => tau_link = tau_in - D*qd - armature*qdd
            // (Exact inverse counterpart of +armature*qdd in rnea() and +armature in crba())
            for (int i = 0; i < num_nodes; ++i) {
                const DynamicNode& nd = nodes[i];
                for (int k = 0; k < nd.nv(); ++k) {
                    const int av = nd.act_v_idx + k;
                    const double qdd_i = (qdd_ref_full != nullptr) ? qdd_ref_full[nd.v_idx + k] : 0.0;
                    tau_eff[av] = tau_in_act[av] - nd.damping * qd_act[av] - nd.armature * qdd_i;
                }
            }

            // Exact RDL ABA call sequence (matches test_6DOF_dynamics.cpp & test_6dof_arm_performance.cpp)
            rdl_dyn_ptr->forward_kinematics(q_act, static_cast<size_t>(nq_act));
            rdl_dyn_ptr->forward_dynamics_aba(
                qd_act, tau_eff, qdd_act, static_cast<size_t>(active_dof), false);

            for (int i = 0; i < num_nodes; ++i) {
                const DynamicNode& nd = nodes[i];
                for (int k = 0; k < nd.nv(); ++k) {
                    qdd_phys_out[nd.v_idx + k] = qdd_act[nd.act_v_idx + k];
                }
            }
            return;
        }
#endif
        (void)qdd_ref_full;

        Mat6 Xup[kMaxNv]{};
        Vec6 v[kMaxNv]{};
        Vec6 c[kMaxNv]{};
        Mat6 IA[kMaxNv]{};
        Vec6 pA[kMaxNv]{};

        // Per-node articulated projections U_i = IA_i * S_i (up to 3 columns), D_i^{-1}, and u_i
        Vec6 U[kMaxNv][3]{};
        Mat3 Dinv3[kMaxNv]{};
        double Dinv1[kMaxNv]{};
        double u_vec[kMaxNv][3]{};

        // Pass 1: Outward kinematics & bias forces
        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            Mat3 R_j = (nd.type == JointType::SPHERICAL)
                           ? Mat3::fromQuat(q_full + nd.q_idx)
                           : Mat3::rotAxis(nd.axis, q_full[nd.q_idx]);
            Mat3 R = mat3Mul(nd.fixed_rot, R_j);
            Xup[i] = spatialTransform(R, nd.offset_pos);

            Vec6 vJ{};
            if (nd.type == JointType::SPHERICAL) {
                vJ[0] = qd_full[nd.v_idx + 0];
                vJ[1] = qd_full[nd.v_idx + 1];
                vJ[2] = qd_full[nd.v_idx + 2];
            } else {
                vJ[nd.axis] = qd_full[nd.v_idx];
            }

            if (nd.parent_idx < 0) {
                v[i] = vJ;
                c[i] = Vec6{};
            } else {
                v[i] = mat6MulVec(Xup[i], v[nd.parent_idx]) + vJ;
                c[i] = spatialCrossMotion(v[i], vJ);
            }

            IA[i] = nd.I_sp;
            Vec6 Iv = mat6MulVec(nd.I_sp, v[i]);
            pA[i] = spatialCrossForce(v[i], Iv);
        }

        // Pass 2: Inward articulated-body inertia & bias force accumulation
        for (int i = num_nodes - 1; i >= 0; --i) {
            const DynamicNode& nd = nodes[i];
            Mat6 Ia = IA[i];
            Vec6 pa = pA[i];

            if (nd.type == JointType::SPHERICAL) {
                Mat3 D{};
                for (int col = 0; col < 3; ++col) {
                    for (int r = 0; r < 6; ++r) {
                        U[i][col][r] = IA[i].d[r][col];
                    }
                    for (int r = 0; r < 3; ++r) {
                        D.d[r][col] = U[i][col][r] + ((r == col) ? nd.armature : 0.0);
                    }
                    const int pv = nd.v_idx + col;
                    const double tau_eff = tau_full[pv] - nd.damping * qd_full[pv];
                    u_vec[i][col] = tau_eff - pA[i][col];
                }
                Dinv3[i] = D.inverse3x3();

                if (nd.parent_idx >= 0) {
                    // U_Dinv = U * D^{-1} (6x3)
                    double UD[6][3]{};
                    for (int r = 0; r < 6; ++r) {
                        for (int col = 0; col < 3; ++col) {
                            UD[r][col] = U[i][0][r] * Dinv3[i].d[0][col]
                                       + U[i][1][r] * Dinv3[i].d[1][col]
                                       + U[i][2][r] * Dinv3[i].d[2][col];
                        }
                    }
                    for (int r = 0; r < 6; ++r) {
                        for (int col = 0; col < 6; ++col) {
                            double sub = UD[r][0] * U[i][0][col]
                                       + UD[r][1] * U[i][1][col]
                                       + UD[r][2] * U[i][2][col];
                            Ia.d[r][col] -= sub;
                        }
                    }
                    Vec6 Ia_c = mat6MulVec(Ia, c[i]);
                    for (int r = 0; r < 6; ++r) {
                        pa[r] = pA[i][r] + Ia_c[r]
                              + UD[r][0] * u_vec[i][0]
                              + UD[r][1] * u_vec[i][1]
                              + UD[r][2] * u_vec[i][2];
                    }
                    int p = nd.parent_idx;
                    IA[p] = mat6Add(IA[p], spatialInertiaTransform(Xup[i], Ia));
                    pA[p] = pA[p] + mat6TransMulVec(Xup[i], pa);
                }
            } else {
                const int ax = nd.axis;
                for (int r = 0; r < 6; ++r) {
                    U[i][0][r] = IA[i].d[r][ax];
                }
                const double D = U[i][0][ax] + nd.armature;
                Dinv1[i] = (std::abs(D) > 1e-18) ? (1.0 / D) : 0.0;
                const int pv = nd.v_idx;
                const double tau_eff = tau_full[pv] - nd.damping * qd_full[pv];
                u_vec[i][0] = tau_eff - pA[i][ax];

                if (nd.parent_idx >= 0) {
                    for (int r = 0; r < 6; ++r) {
                        const double ud = U[i][0][r] * Dinv1[i];
                        for (int col = 0; col < 6; ++col) {
                            Ia.d[r][col] -= ud * U[i][0][col];
                        }
                    }
                    Vec6 Ia_c = mat6MulVec(Ia, c[i]);
                    const double scale_u = Dinv1[i] * u_vec[i][0];
                    for (int r = 0; r < 6; ++r) {
                        pa[r] = pA[i][r] + Ia_c[r] + U[i][0][r] * scale_u;
                    }
                    int p = nd.parent_idx;
                    IA[p] = mat6Add(IA[p], spatialInertiaTransform(Xup[i], Ia));
                    pA[p] = pA[p] + mat6TransMulVec(Xup[i], pa);
                }
            }
        }

        // Pass 3: Outward acceleration recursion
        Vec6 a[kMaxNv]{};
        const Vec6 a_grav = {{0.0, 0.0, 0.0, -grav[0], -grav[1], -grav[2]}};

        for (int i = 0; i < num_nodes; ++i) {
            const DynamicNode& nd = nodes[i];
            Vec6 a_prime = (nd.parent_idx < 0)
                               ? (mat6MulVec(Xup[i], a_grav) + c[i])
                               : (mat6MulVec(Xup[i], a[nd.parent_idx]) + c[i]);

            if (nd.type == JointType::SPHERICAL) {
                Vec3 rhs{};
                for (int col = 0; col < 3; ++col) {
                    double u_dot_a = 0.0;
                    for (int r = 0; r < 6; ++r) u_dot_a += U[i][col][r] * a_prime[r];
                    rhs[col] = u_vec[i][col] - u_dot_a;
                }
                Vec3 qdd_i = mat3MulVec(Dinv3[i], rhs);
                a[i] = a_prime;
                for (int k = 0; k < 3; ++k) {
                    qdd_phys_out[nd.v_idx + k] = qdd_i[k];
                    a[i][k] += qdd_i[k];
                }
            } else {
                double u_dot_a = 0.0;
                for (int r = 0; r < 6; ++r) u_dot_a += U[i][0][r] * a_prime[r];
                const double qdd_i = Dinv1[i] * (u_vec[i][0] - u_dot_a);
                qdd_phys_out[nd.v_idx] = qdd_i;
                a[i] = a_prime;
                a[i][nd.axis] += qdd_i;
            }
        }
    }

private:
    void addRevolute(int mod_idx, int q_idx, int v_idx, int parent_idx, int axis,
                     const Vec3& offset_pos, const Mat3& fixed_rot, const Mat6& I_sp,
                     double armature, double damping) {
        DynamicNode nd{};
        nd.mod_idx = mod_idx;
        nd.q_idx = q_idx;
        nd.v_idx = v_idx;
        nd.parent_idx = parent_idx;
        nd.type = JointType::REVOLUTE;
        nd.axis = axis;
        nd.offset_pos = offset_pos;
        nd.fixed_rot = fixed_rot;
        nd.I_sp = I_sp;
        nd.armature = armature;
        nd.damping = damping;
        nodes[num_nodes++] = nd;
    }

    void addSpherical(int mod_idx, int q_idx, int v_idx, int parent_idx,
                      const Vec3& offset_pos, const Mat3& fixed_rot, const Mat6& I_sp,
                      double armature, double damping) {
        DynamicNode nd{};
        nd.mod_idx = mod_idx;
        nd.q_idx = q_idx;
        nd.v_idx = v_idx;
        nd.parent_idx = parent_idx;
        nd.type = JointType::SPHERICAL;
        nd.axis = 0;
        nd.offset_pos = offset_pos;
        nd.fixed_rot = fixed_rot;
        nd.I_sp = I_sp;
        nd.armature = armature;
        nd.damping = damping;
        nodes[num_nodes++] = nd;
    }

    // ---------------- Scene 0: UR-Style 6-DOF Arm (0 -> 1 -> ... -> 6 DOF) ----------------
    void buildUrSerialScene(uint32_t mask, bool lock_j2, bool has_payload,
                            double locked_j2_angle, double payload_mass) {
        const bool has_j0 = (mask & (1u << 0)) != 0;
        const bool has_j1 = has_j0 && ((mask & (1u << 1)) != 0);
        const bool has_j2 = has_j1 && ((mask & (1u << 2)) != 0);
        const bool has_j3 = has_j2 && ((mask & (1u << 3)) != 0);
        const bool has_j4 = has_j3 && ((mask & (1u << 4)) != 0);
        const bool has_j5 = has_j4 && ((mask & (1u << 5)) != 0);

        if (!has_j0) return;

        const Mat6 Icol = collarInertia();
        const Mat6 I1 = spatialInertia(3.5, {{0.0,  0.0,    0.0}},  Mat3::diag(0.018, 0.018, 0.022));
        const Mat6 I2 = spatialInertia(4.2, {{0.20, 0.0,    0.0}},  Mat3::diag(0.015, 0.065, 0.065));
        const Mat6 I3 = spatialInertia(2.8, {{0.17, 0.0,    0.0}},  Mat3::diag(0.010, 0.035, 0.035));
        const Mat6 I4 = spatialInertia(1.2, {{0.0,  0.048,  0.0}},  Mat3::diag(0.004, 0.003, 0.004));
        const Mat6 I5 = spatialInertia(1.0, {{0.0,  0.0,   -0.048}}, Mat3::diag(0.003, 0.003, 0.002));
        const Mat6 I6 = spatialInertia(0.7, {{0.0,  0.045,  0.0}},  Mat3::diag(0.002, 0.002, 0.002));

        Mat6 I1_eff = I1;
        if (has_j1) I1_eff = mat6Add(I1_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, 0.13, 0.0}}), Icol));
        int j0_idx = num_nodes;
        addRevolute(0, 0, 0, -1, 2, {{0.0, 0.0, 0.16}}, Mat3::identity(), I1_eff, 0.030, 0.15);
        if (!has_j1) return;

        Mat6 I3_eff = I3;
        if (has_j3) I3_eff = mat6Add(I3_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.34, 0.10, 0.0}}), Icol));
        if (has_payload && has_j2 && !has_j5) {
            I3_eff = mat6Add(I3_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.34, 0.10, 0.0}}), spherePayloadInertia(payload_mass)));
        }

        const bool eff_lock_j2 = lock_j2 && has_j2;
        Mat6 I2_eff = I2;
        if (has_j2) I2_eff = mat6Add(I2_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.40, -0.11, 0.0}}), Icol));
        if (eff_lock_j2) {
            Mat3 R23 = Mat3::rotAxis(1, locked_j2_angle);
            I2_eff = mat6Add(I2_eff, spatialInertiaTransform(spatialTransform(R23, {{0.40, -0.11, 0.0}}), I3_eff));
        }
        int j1_idx = num_nodes;
        addRevolute(1, 1, 1, j0_idx, 1, {{0.0, 0.13, 0.0}}, Mat3::identity(), I2_eff, 0.035, 0.15);
        if (!has_j2) return;

        int parent_for_j3 = j1_idx;
        Vec3 offset_for_j3 = {{0.34, 0.10, 0.0}};
        Mat3 rot_for_j3 = Mat3::identity();
        if (!eff_lock_j2) {
            parent_for_j3 = num_nodes;
            addRevolute(2, 2, 2, j1_idx, 1, {{0.40, -0.11, 0.0}}, Mat3::identity(), I3_eff, 0.025, 0.12);
        } else {
            Mat3 R23 = Mat3::rotAxis(1, locked_j2_angle);
            offset_for_j3 = Vec3{{0.40, -0.11, 0.0}} + mat3MulVec(R23, Vec3{{0.34, 0.10, 0.0}});
            rot_for_j3 = R23;
        }
        if (!has_j3) return;

        Mat6 I4_eff = I4;
        if (has_j4) I4_eff = mat6Add(I4_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, 0.095, 0.0}}), Icol));
        int j3_idx = num_nodes;
        addRevolute(3, 3, 3, parent_for_j3, 1, offset_for_j3, rot_for_j3, I4_eff, 0.020, 0.08);
        if (!has_j4) return;

        Mat6 I5_eff = I5;
        if (has_j5) I5_eff = mat6Add(I5_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, 0.0, -0.095}}), Icol));
        int j4_idx = num_nodes;
        addRevolute(4, 4, 4, j3_idx, 2, {{0.0, 0.095, 0.0}}, Mat3::identity(), I5_eff, 0.015, 0.06);
        if (!has_j5) return;

        Mat6 I6_eff = I6;
        if (has_payload) {
            I6_eff = mat6Add(I6_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, 0.095, 0.0}}), spherePayloadInertia(payload_mass)));
        }
        addRevolute(5, 5, 5, j4_idx, 1, {{0.0, 0.0, -0.095}}, Mat3::identity(), I6_eff, 0.012, 0.05);
    }

    // ---------------- Scene 1: Dual-Branch Y-Tree (0 -> 1 -> ... -> 8 DOF) ----------------
    void buildDualBranchScene(uint32_t mask, bool lock_l_elbow, bool has_payload,
                              double locked_angle, double payload_mass) {
        const bool has_j0 = (mask & (1u << 0)) != 0;
        const bool has_j1 = has_j0 && ((mask & (1u << 1)) != 0);
        const bool has_j2 = has_j1 && ((mask & (1u << 2)) != 0);
        const bool has_j3 = has_j2 && ((mask & (1u << 3)) != 0);
        const bool has_j4 = has_j3 && ((mask & (1u << 4)) != 0);
        const bool has_j5 = has_j1 && ((mask & (1u << 5)) != 0);
        const bool has_j6 = has_j5 && ((mask & (1u << 6)) != 0);
        const bool has_j7 = has_j6 && ((mask & (1u << 7)) != 0);

        if (!has_j0) return;

        const Mat6 Icol  = collarInertia();
        const Mat6 It0   = spatialInertia(4.0, {{0.0,  0.0,  0.0}},  Mat3::diag(0.030, 0.030, 0.035));
        const Mat6 It1   = spatialInertia(5.5, {{0.0,  0.0,  0.16}}, Mat3::diag(0.080, 0.050, 0.060));
        const Mat6 Il_sh = spatialInertia(1.5, {{0.0,  0.03, 0.0}},  Mat3::diag(0.005, 0.005, 0.005));
        const Mat6 Il_up = spatialInertia(2.0, {{0.13, 0.0,  0.0}},  Mat3::diag(0.006, 0.018, 0.018));
        const Mat6 Il_fo = spatialInertia(1.4, {{0.12, 0.0,  0.0}},  Mat3::diag(0.004, 0.012, 0.012));
        const Mat6 Ir_sh = spatialInertia(1.5, {{0.0, -0.03, 0.0}},  Mat3::diag(0.005, 0.005, 0.005));
        const Mat6 Ir_up = spatialInertia(2.0, {{0.13, 0.0,  0.0}},  Mat3::diag(0.006, 0.018, 0.018));
        const Mat6 Ir_fo = spatialInertia(1.4, {{0.12, 0.0,  0.0}},  Mat3::diag(0.004, 0.012, 0.012));

        Mat6 It0_eff = has_j1 ? mat6Add(It0, Icol) : It0;
        int j0_idx = num_nodes;
        addRevolute(0, 0, 0, -1, 2, {{0.0, 0.0, 0.38}}, Mat3::identity(), It0_eff, 0.040, 0.20);
        if (!has_j1) return;

        Mat6 It1_eff = It1;
        if (has_j2) It1_eff = mat6Add(It1_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0,  0.22, 0.24}}), Icol));
        if (has_j5) It1_eff = mat6Add(It1_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, -0.22, 0.24}}), Icol));
        int torso_idx = num_nodes;
        addRevolute(1, 1, 1, j0_idx, 1, {{0.0, 0.0, 0.0}}, Mat3::identity(), It1_eff, 0.045, 0.22);

        if (has_j2) {
            Mat6 Il_sh_eff = has_j3 ? mat6Add(Il_sh, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, 0.06, 0.0}}), Icol)) : Il_sh;
            int l_sh_idx = num_nodes;
            addRevolute(2, 2, 2, torso_idx, 1, {{0.0, 0.22, 0.24}}, Mat3::identity(), Il_sh_eff, 0.020, 0.10);
            if (has_j3) {
                Mat6 Il_fo_eff = Il_fo;
                if (has_payload && has_j4 && !has_j7) {
                    Il_fo_eff = mat6Add(Il_fo_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), spherePayloadInertia(payload_mass)));
                }
                const bool eff_lock = lock_l_elbow && has_j4;
                Mat6 Il_up_eff = has_j4 ? mat6Add(Il_up, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.26, 0.0, 0.0}}), Icol)) : Il_up;
                if (eff_lock) {
                    Il_up_eff = mat6Add(Il_up_eff, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(1, locked_angle), {{0.26, 0.0, 0.0}}), Il_fo_eff));
                }
                int l_up_idx = num_nodes;
                addRevolute(3, 3, 3, l_sh_idx, 0, {{0.0, 0.06, 0.0}}, Mat3::identity(), Il_up_eff, 0.020, 0.10);
                if (has_j4 && !eff_lock) {
                    addRevolute(4, 4, 4, l_up_idx, 1, {{0.26, 0.0, 0.0}}, Mat3::identity(), Il_fo_eff, 0.015, 0.08);
                }
            }
        }

        if (has_j5) {
            Mat6 Ir_sh_eff = has_j6 ? mat6Add(Ir_sh, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.0, -0.06, 0.0}}), Icol)) : Ir_sh;
            int r_sh_idx = num_nodes;
            addRevolute(5, 5, 5, torso_idx, 1, {{0.0, -0.22, 0.24}}, Mat3::identity(), Ir_sh_eff, 0.020, 0.10);
            if (has_j6) {
                Mat6 Ir_up_eff = has_j7 ? mat6Add(Ir_up, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.26, 0.0, 0.0}}), Icol)) : Ir_up;
                int r_up_idx = num_nodes;
                addRevolute(6, 6, 6, r_sh_idx, 0, {{0.0, -0.06, 0.0}}, Mat3::identity(), Ir_up_eff, 0.020, 0.10);
                if (has_j7) {
                    Mat6 Ir_fo_eff = Ir_fo;
                    if (has_payload) {
                        Ir_fo_eff = mat6Add(Ir_fo_eff, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), spherePayloadInertia(payload_mass)));
                    }
                    addRevolute(7, 7, 7, r_up_idx, 1, {{0.26, 0.0, 0.0}}, Mat3::identity(), Ir_fo_eff, 0.015, 0.08);
                }
            }
        }
    }

    // ---------------- Scene 2: X-Shape Spherical Base (0 -> 3 -> 4 -> ... -> 11 DOF) ----------------
    void buildXQuadBranchScene(uint32_t mask, bool lock_armA_elbow, bool has_payload,
                               double locked_angle, double payload_mass) {
        const bool has_ball = (mask & (1u << 0)) != 0;
        const bool has_a1   = has_ball && ((mask & (1u << 1)) != 0);
        const bool has_a2   = has_a1   && ((mask & (1u << 2)) != 0);
        const bool has_b1   = has_ball && ((mask & (1u << 3)) != 0);
        const bool has_b2   = has_b1   && ((mask & (1u << 4)) != 0);
        const bool has_c1   = has_ball && ((mask & (1u << 5)) != 0);
        const bool has_c2   = has_c1   && ((mask & (1u << 6)) != 0);
        const bool has_d1   = has_ball && ((mask & (1u << 7)) != 0);
        const bool has_d2   = has_d1   && ((mask & (1u << 8)) != 0);

        if (!has_ball) return;

        const Mat6 Icol   = collarInertia();
        const Mat6 Ih_hub = spatialInertia(5.5, {{0.0,  0.0, 0.0}}, Mat3::diag(0.055, 0.055, 0.080));
        const Mat6 Iup    = spatialInertia(1.8, {{0.12, 0.0, 0.0}}, Mat3::diag(0.005, 0.014, 0.014));
        const Mat6 Ifo    = spatialInertia(1.2, {{0.11, 0.0, 0.0}}, Mat3::diag(0.003, 0.009, 0.009));

        constexpr double kRHub = 0.14;
        const double ang_a =  0.25 * kPi;
        const double ang_b = -0.75 * kPi;
        const double ang_c = -0.25 * kPi;
        const double ang_d =  0.75 * kPi;

        auto branchPos = [&](double rad) -> Vec3 {
            return {{kRHub * std::cos(rad), kRHub * std::sin(rad), 0.0}};
        };

        Mat6 Ih_eff = Ih_hub;
        if (has_a1) Ih_eff = mat6Add(Ih_eff, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(2, ang_a), branchPos(ang_a)), Icol));
        if (has_b1) Ih_eff = mat6Add(Ih_eff, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(2, ang_b), branchPos(ang_b)), Icol));
        if (has_c1) Ih_eff = mat6Add(Ih_eff, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(2, ang_c), branchPos(ang_c)), Icol));
        if (has_d1) Ih_eff = mat6Add(Ih_eff, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(2, ang_d), branchPos(ang_d)), Icol));

        int hub_idx = num_nodes;
        addSpherical(0, 0, 0, -1, {{0.0, 0.0, 0.42}}, Mat3::identity(), Ih_eff, 0.045, 0.22);

        if (has_a1) {
            Mat6 Ia_fo = Ifo;
            if (has_payload && has_a2 && !has_c2) {
                Ia_fo = mat6Add(Ia_fo, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.22, 0.0, 0.0}}), spherePayloadInertia(payload_mass)));
            }
            const bool eff_lock = lock_armA_elbow && has_a2;
            Mat6 Ia_up = has_a2 ? mat6Add(Iup, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), Icol)) : Iup;
            if (eff_lock) {
                Ia_up = mat6Add(Ia_up, spatialInertiaTransform(spatialTransform(Mat3::rotAxis(1, locked_angle), {{0.24, 0.0, 0.0}}), Ia_fo));
            }
            int a1_idx = num_nodes;
            addRevolute(1, 4, 3, hub_idx, 1, branchPos(ang_a), Mat3::rotAxis(2, ang_a), Ia_up, 0.020, 0.10);
            if (has_a2 && !eff_lock) {
                addRevolute(2, 5, 4, a1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ia_fo, 0.015, 0.08);
            }
        }

        if (has_b1) {
            Mat6 Ib_up = has_b2 ? mat6Add(Iup, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), Icol)) : Iup;
            int b1_idx = num_nodes;
            addRevolute(3, 6, 5, hub_idx, 1, branchPos(ang_b), Mat3::rotAxis(2, ang_b), Ib_up, 0.020, 0.10);
            if (has_b2) {
                addRevolute(4, 7, 6, b1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ifo, 0.015, 0.08);
            }
        }

        if (has_c1) {
            Mat6 Ic_up = has_c2 ? mat6Add(Iup, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), Icol)) : Iup;
            int c1_idx = num_nodes;
            addRevolute(5, 8, 7, hub_idx, 1, branchPos(ang_c), Mat3::rotAxis(2, ang_c), Ic_up, 0.020, 0.10);
            if (has_c2) {
                Mat6 Ic_fo = Ifo;
                if (has_payload) {
                    Ic_fo = mat6Add(Ic_fo, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.22, 0.0, 0.0}}), spherePayloadInertia(payload_mass)));
                }
                addRevolute(6, 9, 8, c1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ic_fo, 0.015, 0.08);
            }
        }

        if (has_d1) {
            Mat6 Id_up = has_d2 ? mat6Add(Iup, spatialInertiaTransform(spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}}), Icol)) : Iup;
            int d1_idx = num_nodes;
            addRevolute(7, 10, 9, hub_idx, 1, branchPos(ang_d), Mat3::rotAxis(2, ang_d), Id_up, 0.020, 0.10);
            if (has_d2) {
                addRevolute(8, 11, 10, d1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ifo, 0.015, 0.08);
            }
        }
    }
};

} // namespace rdl_rt

// ============================================================================
// 4. Cross-Platform TCP Framing & Signal Helpers
// ============================================================================
namespace {

volatile std::sig_atomic_t g_running = 1;
void sigHandler(int) { g_running = 0; }

bool recvExactTcp(osal::SocketHandle fd, void* buf, size_t len, int idle_timeout_ms, bool& peer_closed) {
    peer_closed = false;
    char* ptr = static_cast<char*>(buf);
    size_t got = 0;
    auto frame_start = osal::SteadyClock::now();

    while (got < len && g_running) {
        // When idle (got == 0), return cleanly on idle_timeout_ms so server can check g_running.
        // Once mid-frame (got > 0), NEVER discard partial bytes: keep waiting up to 1000 ms for
        // the remaining TCP segments; if a mid-frame stall exceeds 1000 ms, close the broken stream.
        const int poll_ms = (got == 0) ? idle_timeout_ms : 100;
        int r = osal::pollReadable(fd, poll_ms);
        if (r == 0) {
            if (got == 0) return false;
            if (osal::elapsedUs(frame_start, osal::SteadyClock::now()) > 1000000.0) {
                peer_closed = true;
                return false;
            }
            continue;
        }
        if (r < 0) {
            if (r == -2) peer_closed = true;
            return false;
        }
        int n = static_cast<int>(::recv(fd, ptr + got, static_cast<int>(len - got), 0));
        if (n == 0) {
            peer_closed = true;
            return false;
        }
        if (n < 0) {
            if (osal::lastErrorWouldBlock()) continue;
            peer_closed = true;
            return false;
        }
        if (got == 0) {
            frame_start = osal::SteadyClock::now();
        }
        got += static_cast<size_t>(n);
    }
    return got == len;
}

bool sendAllTcp(osal::SocketHandle fd, const void* buf, size_t len) {
    const char* ptr = static_cast<const char*>(buf);
    size_t sent = 0;
    const int flags = osal::sendFlags();
    while (sent < len && g_running) {
        int n = static_cast<int>(::send(fd, ptr + sent, static_cast<int>(len - sent), flags));
        if (n <= 0) {
            if (n < 0 && osal::lastErrorWouldBlock()) {
                osal::sleepUs(100);
                continue;
            }
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return sent == len;
}

} // namespace

// ============================================================================
// 5. Dual-Thread Remote RDL Pure Dynamics Engine (RNEA / CRBA / ABA)
// ============================================================================
class RdlDynamicsServerApp {
public:
    RdlDynamicsServerApp(std::string transport, uint16_t port, bool enable_rt, int rt_cpu)
        : transport_(std::move(transport)),
          port_(port),
          enable_rt_(enable_rt),
          rt_cpu_(rt_cpu) {
        slots_[0].reconstructFromTopology(SCENE_UR_SERIAL, 0, TOPO_FLAG_RECONFIG_ENABLED, 0x000u, 0.0, 0.0);
        slots_[1].reconstructFromTopology(SCENE_UR_SERIAL, 0, TOPO_FLAG_RECONFIG_ENABLED, 0x000u, 0.0, 0.0);
    }

    int run() {
        osal::PlatformEnv env(enable_rt_);
        if (!env.ok()) return -1;

        std::thread rt_thread(&RdlDynamicsServerApp::rtDynamicsLoop, this);
        netLoop();

        g_running = 0;
        if (rt_thread.joinable()) rt_thread.join();
        return 0;
    }

private:
    struct StampedRequest {
        uint64_t req_gen = 0;
        SimToRdlPacket pkt{};
    };

    void rtDynamicsLoop() {
        if (enable_rt_) {
            osal::configureRtThread(rt_cpu_);
        }

        osal::PeriodicTimer1kHz timer;
        StampedRequest req{};
        RdlToSimPacket rdl_out{};

        double rnea_sum_us = 0.0, rnea_wcet_us = 0.0;
        double crba_sum_us = 0.0, crba_wcet_us = 0.0;
        double aba_sum_us  = 0.0, aba_wcet_us  = 0.0;
        uint64_t algo_samples = 0;
        uint64_t tick_samples = 0;
        double jitter_max_us = 0.0;
        uint32_t drop_count = 0;
        uint32_t stats_scene = SCENE_UR_SERIAL;
        int stats_dof = -1;

        g_in_rt_critical_section = true;

        while (g_running) {
            double jitter_us = timer.waitNextTickUs();
            ++tick_samples;
            if (tick_samples > 20) {
                if (jitter_us > jitter_max_us) jitter_max_us = jitter_us;
                if (jitter_us > 1000.0) ++drop_count;
            }

            // Read StampedRequest FIRST, then acquire-check pending_slot_.
            // Because netLoop publishes pending_slot_ BEFORE rx_buf_.write(req), this ordering
            // guarantees by the C++17 memory model that any request triggering a rebuild is ALWAYS
            // evaluated against its matching newly built shadow graph (zero stale scene mismatch).
            rx_buf_.read(req);

            int pend = pending_slot_.load(std::memory_order_acquire);
            if (pend >= 0) {
                active_slot_.store(pend, std::memory_order_release);
                pending_slot_.store(-1, std::memory_order_release);
            }
            const rdl_rt::RdlModelSlot& model = slots_[active_slot_.load(std::memory_order_relaxed)];
            const SimToRdlPacket& sim_in = req.pkt;

            // Reset per-algorithm avg/WCET statistics whenever scene or active DOF changes
            if (model.scene_id != stats_scene || model.active_dof != stats_dof) {
                stats_scene = model.scene_id;
                stats_dof = model.active_dof;
                rnea_sum_us = rnea_wcet_us = 0.0;
                crba_sum_us = crba_wcet_us = 0.0;
                aba_sum_us  = aba_wcet_us  = 0.0;
                algo_samples = 0;
            }

            // Adaptive high-resolution microsecond profiling:
            //   1..4 DOF -> 32 reps (~3 ns effective resolution on 10 MHz QPC)
            //   5..8 DOF -> 16 reps (~6 ns effective resolution)
            //   9..11 DOF -> 8 reps (~12.5 ns effective resolution)
            // Keeps total RT loop well below 1 kHz budget even on Raspberry Pi while eliminating 0.0 us quantization.
            volatile double bench_sink = 0.0;
            const int reps = (model.active_dof <= 0) ? 1
                           : (model.active_dof <= 4 ? 32 : (model.active_dof <= 8 ? 16 : 8));

            // 1. Run RNEA (Inverse Dynamics)
            auto t0 = osal::SteadyClock::now();
            for (int rep = 0; rep < reps; ++rep) {
                model.rnea(sim_in.q, sim_in.qd, sim_in.qdd, sim_in.gravity, rdl_out.tau_rnea);
                bench_sink = bench_sink + rdl_out.tau_rnea[0];
            }
            auto t1 = osal::SteadyClock::now();

            // 2. Run CRBA (Mass Matrix)
            for (int rep = 0; rep < reps; ++rep) {
                model.crba(sim_in.q, rdl_out.M_flat);
                bench_sink = bench_sink + rdl_out.M_flat[0];
            }
            auto t2 = osal::SteadyClock::now();

            // 3. Run ABA (Forward Dynamics)
            for (int rep = 0; rep < reps; ++rep) {
                model.aba(sim_in.q, sim_in.qd, sim_in.tau, sim_in.gravity, rdl_out.qdd_aba, sim_in.qdd);
                bench_sink = bench_sink + rdl_out.qdd_aba[0];
            }
            auto t3 = osal::SteadyClock::now();
            (void)bench_sink;

            const double inv_reps   = 1.0 / static_cast<double>(reps);
            const double t_rnea_us  = osal::elapsedUs(t0, t1) * inv_reps;
            const double t_crba_us  = osal::elapsedUs(t1, t2) * inv_reps;
            const double t_aba_us   = osal::elapsedUs(t2, t3) * inv_reps;
            const double t_total_us = t_rnea_us + t_crba_us + t_aba_us;

            ++algo_samples;
            rnea_sum_us += t_rnea_us;
            crba_sum_us += t_crba_us;
            aba_sum_us  += t_aba_us;
            if (algo_samples > 5) {
                if (t_rnea_us > rnea_wcet_us) rnea_wcet_us = t_rnea_us;
                if (t_crba_us > crba_wcet_us) crba_wcet_us = t_crba_us;
                if (t_aba_us  > aba_wcet_us)  aba_wcet_us  = t_aba_us;
            }

            rdl_out.magic               = MAGIC_RDL_TO_SIM;
            rdl_out.ack_seq             = sim_in.seq;
            rdl_out.applied_scene_id    = model.scene_id;
            rdl_out.active_dof          = static_cast<uint32_t>(model.active_dof);
            rdl_out.applied_epoch       = model.epoch;
            rdl_out.applied_flags       = model.flags;
            rdl_out.applied_module_mask = model.applied_module_mask;
            rdl_out.rt_drop_count       = drop_count;
            rdl_out.rt_heap_allocs      = g_rt_heap_alloc_count.load(std::memory_order_relaxed);

            rdl_out.t_rnea_us           = t_rnea_us;
            rdl_out.t_rnea_avg_us       = rnea_sum_us / static_cast<double>(algo_samples);
            rdl_out.t_rnea_wcet_us      = rnea_wcet_us;
            rdl_out.t_crba_us           = t_crba_us;
            rdl_out.t_crba_avg_us       = crba_sum_us / static_cast<double>(algo_samples);
            rdl_out.t_crba_wcet_us      = crba_wcet_us;
            rdl_out.t_aba_us            = t_aba_us;
            rdl_out.t_aba_avg_us        = aba_sum_us / static_cast<double>(algo_samples);
            rdl_out.t_aba_wcet_us       = aba_wcet_us;
            rdl_out.t_total_us          = t_total_us;
            rdl_out.t_rebuild_us        = model.rebuild_us;
            rdl_out.t_rt_jitter_us      = jitter_us;
            rdl_out.t_rt_jitter_max_us  = jitter_max_us;

            tx_buf_.write(rdl_out);
            completed_req_gen_.store(req.req_gen, std::memory_order_release);
        }

        g_in_rt_critical_section = false;
    }

    void maybeRebuildShadowGraph(const SimToRdlPacket& pkt) {
        if (!force_rebuild_ &&
            pkt.scene_id == last_built_scene_ &&
            pkt.topology_epoch == last_built_epoch_ &&
            pkt.topology_flags == last_built_flags_ &&
            pkt.installed_module_mask == last_built_mask_ &&
            std::abs(pkt.locked_joint_angle - last_built_lock_angle_) < 1e-12 &&
            std::abs(pkt.payload_mass - last_built_payload_mass_) < 1e-12) {
            return;
        }

        const bool reconfig_on = (pkt.topology_flags & TOPO_FLAG_RECONFIG_ENABLED) != 0;
        if (force_rebuild_ || pkt.scene_id != last_built_scene_) {
            frozen_mask_ = pkt.installed_module_mask;
        }
        uint32_t eff_mask = reconfig_on ? pkt.installed_module_mask : frozen_mask_;
        if (reconfig_on) {
            frozen_mask_ = pkt.installed_module_mask;
        }

        while (pending_slot_.load(std::memory_order_acquire) != -1 && g_running) {
            osal::sleepUs(100);
        }
        int shadow_idx = 1 - active_slot_.load(std::memory_order_acquire);
        slots_[shadow_idx].reconstructFromTopology(
            pkt.scene_id,
            pkt.topology_epoch,
            pkt.topology_flags,
            eff_mask,
            pkt.locked_joint_angle,
            pkt.payload_mass
        );
        last_built_scene_        = pkt.scene_id;
        last_built_epoch_        = pkt.topology_epoch;
        last_built_flags_        = pkt.topology_flags;
        last_built_mask_         = pkt.installed_module_mask;
        last_built_lock_angle_   = pkt.locked_joint_angle;
        last_built_payload_mass_ = pkt.payload_mass;
        force_rebuild_           = false;
        pending_slot_.store(shadow_idx, std::memory_order_release);

        static const char* kSceneNames[3] = {"UR-6DOF", "DualBranch-Y", "X-BallBase-11DOF"};
        const char* sname = (pkt.scene_id < 3) ? kSceneNames[pkt.scene_id] : "Unknown";
#ifdef USE_REAL_RDL
        const char* backend = slots_[shadow_idx].use_real_rdl_active ? "Real-RDL" : "Builtin-SO3";
#else
        const char* backend = "Builtin";
#endif
        std::cout << "[ShadowGraph][" << backend << "] Scene=" << sname
                  << " | epoch=" << pkt.topology_epoch
                  << " | mask=0x" << std::hex << eff_mask
                  << " | active_dof=" << std::dec << slots_[shadow_idx].active_dof
                  << " | rebuild=" << slots_[shadow_idx].rebuild_us << " us\n";
    }

    void pushAndFetchResponse(const SimToRdlPacket& pkt, RdlToSimPacket& out_pkt) {
        maybeRebuildShadowGraph(pkt);

        const uint64_t my_gen = ++req_gen_counter_;
        StampedRequest req{};
        req.req_gen = my_gen;
        req.pkt = pkt;
        rx_buf_.write(req);

        // OS-independent wall-clock wait up to 250 ms for RT thread to complete THIS exact generation
        const auto t_wait0 = osal::SteadyClock::now();
        int spins = 0;
        while (g_running) {
            if (completed_req_gen_.load(std::memory_order_acquire) >= my_gen &&
                pending_slot_.load(std::memory_order_acquire) == -1) {
                break;
            }
            if (osal::elapsedUs(t_wait0, osal::SteadyClock::now()) > 250000.0) {
                break;
            }
            if (spins < 16) {
                ++spins;
                std::this_thread::yield();
            } else {
                osal::sleepUs(100);
            }
        }
        tx_buf_.read(out_pkt);
    }

    void netLoop() {
        if (transport_ == "tcp") runTcpServer();
        else runUdpServer();
    }

    void runUdpServer() {
        osal::SocketHandle fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd == osal::kInvalidSocket) {
            std::cerr << "[UDP] socket() failed\n";
            return;
        }
        int reuse = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
        int rcvbuf = 2 * 1024 * 1024;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&rcvbuf), sizeof(rcvbuf));
        osal::setNonBlocking(fd, true);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(port_);
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::cerr << "[UDP] bind() failed on port " << port_ << "\n";
            osal::closeSocket(fd);
            return;
        }

        std::cout << "[RDL Dynamics Server] Listening on UDP *:" << port_
                  << " (Pure RNEA / CRBA / ABA Engine). Press Ctrl+C to quit.\n";

        SimToRdlPacket rx_pkt{};
        RdlToSimPacket tx_pkt{};
        sockaddr_in peer{};
        osal::SockLen peer_len = sizeof(peer);

        while (g_running) {
            int r = osal::pollReadable(fd, 50);
            if (r <= 0) continue;

            int got = -1;
            while (true) {
                SimToRdlPacket tmp{};
                sockaddr_in tmp_peer{};
                osal::SockLen tmp_len = sizeof(tmp_peer);
                int n = static_cast<int>(::recvfrom(
                    fd, reinterpret_cast<char*>(&tmp), static_cast<int>(sizeof(tmp)), 0,
                    reinterpret_cast<sockaddr*>(&tmp_peer), &tmp_len
                ));
                if (n == static_cast<int>(sizeof(SimToRdlPacket)) && tmp.magic == MAGIC_SIM_TO_RDL) {
                    rx_pkt = tmp;
                    peer = tmp_peer;
                    peer_len = tmp_len;
                    got = n;
                } else {
                    break;
                }
            }

            if (got == static_cast<int>(sizeof(SimToRdlPacket))) {
                pushAndFetchResponse(rx_pkt, tx_pkt);
                ::sendto(fd, reinterpret_cast<const char*>(&tx_pkt), static_cast<int>(sizeof(tx_pkt)), 0,
                         reinterpret_cast<sockaddr*>(&peer), peer_len);
            }
        }
        osal::closeSocket(fd);
    }

    void runTcpServer() {
        osal::SocketHandle lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd == osal::kInvalidSocket) {
            std::cerr << "[TCP] socket() failed\n";
            return;
        }
        int reuse = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(port_);
        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(lfd, 4) != 0) {
            std::cerr << "[TCP] bind/listen failed on port " << port_ << "\n";
            osal::closeSocket(lfd);
            return;
        }

        std::cout << "[RDL Dynamics Server] Listening on TCP *:" << port_
                  << " (Pure RNEA / CRBA / ABA Engine, TCP_NODELAY). Press Ctrl+C to quit.\n";

        while (g_running) {
            if (osal::pollReadable(lfd, 100) <= 0) continue;

            sockaddr_in cli_addr{};
            osal::SockLen cli_len = sizeof(cli_addr);
            osal::SocketHandle cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cfd == osal::kInvalidSocket) continue;

            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            osal::disableSigPipe(cfd);
            osal::setNonBlocking(cfd, true);

            force_rebuild_ = true;
            char ip_str[INET_ADDRSTRLEN]{};
            ::inet_ntop(AF_INET, &cli_addr.sin_addr, ip_str, sizeof(ip_str));
            std::cout << "[TCP] MuJoCo client connected from " << ip_str << ":" << ntohs(cli_addr.sin_port) << "\n";

            SimToRdlPacket rx_pkt{};
            RdlToSimPacket tx_pkt{};
            while (g_running) {
                bool peer_closed = false;
                if (!recvExactTcp(cfd, &rx_pkt, sizeof(rx_pkt), 200, peer_closed)) {
                    if (peer_closed) break;
                    continue;
                }
                if (rx_pkt.magic != MAGIC_SIM_TO_RDL) {
                    std::cerr << "[TCP] Protocol magic mismatch, resetting client.\n";
                    break;
                }
                pushAndFetchResponse(rx_pkt, tx_pkt);
                if (!sendAllTcp(cfd, &tx_pkt, sizeof(tx_pkt))) {
                    break;
                }
            }
            osal::closeSocket(cfd);
            std::cout << "[TCP] MuJoCo client disconnected.\n";
        }
        osal::closeSocket(lfd);
    }

    std::string transport_;
    uint16_t port_;
    bool enable_rt_;
    int rt_cpu_;

    rdl_rt::RdlModelSlot slots_[2]{};
    std::atomic<int> active_slot_{0};
    std::atomic<int> pending_slot_{-1};
    uint32_t last_built_scene_ = SCENE_UR_SERIAL;
    uint32_t last_built_epoch_ = 0;
    uint32_t last_built_flags_ = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t last_built_mask_  = 0x000u;
    uint32_t frozen_mask_      = 0x000u;
    double   last_built_lock_angle_   = 0.0;
    double   last_built_payload_mass_ = 0.0;
    bool     force_rebuild_           = true;

    TripleBuffer<StampedRequest> rx_buf_;
    TripleBuffer<RdlToSimPacket> tx_buf_;
    uint64_t req_gen_counter_ = 0;
    std::atomic<uint64_t> completed_req_gen_{0};
};

int main(int argc, char** argv) {
#if defined(USE_REAL_RDL) && defined(RDL_HAS_EIGEN_CORE)
    Eigen::setNbThreads(1);
#endif
    std::signal(SIGINT, sigHandler);
    std::signal(SIGTERM, sigHandler);

    std::string transport = "udp";
    uint16_t port = 5600;
    bool enable_rt = false;
    int rt_cpu = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--transport" || arg == "-t") && i + 1 < argc) {
            transport = argv[++i];
        } else if ((arg == "--port" || arg == "-p") && i + 1 < argc) {
            port = static_cast<uint16_t>(std::stoi(argv[++i]));
        } else if (arg == "--rt") {
            enable_rt = true;
        } else if (arg == "--cpu" && i + 1 < argc) {
            rt_cpu = std::stoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--transport udp|tcp] [--port 5600] [--rt] [--cpu 1]\n";
            return 0;
        }
    }

    RdlDynamicsServerApp app(transport, port, enable_rt, rt_cpu);
    return app.run();
}
