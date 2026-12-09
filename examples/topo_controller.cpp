/**
 * rdl_topo_controller.cpp
 * Cross-Platform (Windows / macOS / Linux / Raspberry Pi) C++17 RDL Controller
 * supporting Joint-by-Joint Incremental Assembly & Real-Time Dynamics Reconstruction.
 *
 * Every single joint installation updates `installed_joint_mask` and triggers an instant
 * off-RT Shadow Graph reconstruction + wait-free atomic slot swap into the 1 kHz RT loop:
 *   - Scene 0 (SCENE_UR_SERIAL)    : 3 -> 4 (J4) -> 5 (J5) -> 6 (J6) DOF
 *   - Scene 1 (SCENE_DUAL_BRANCH)  : 5 -> 6 (R1) -> 7 (R2) -> 8 (R3) DOF
 *   - Scene 2 (SCENE_X_QUAD_BRANCH): 6 -> 7 (C1) -> 8 (C2) -> 9 (D1) -> 10 (D2) DOF
 *
 * Quick Standalone Build:
 *   Linux  : g++ -std=c++17 -O3 -Wall -Wextra -pthread rdl_topo_controller.cpp -o rdl_topo_controller -lrt
 *   macOS  : clang++ -std=c++17 -O3 -Wall -Wextra -pthread rdl_topo_controller.cpp -o rdl_topo_controller
 *   Windows: cl /std:c++17 /O2 /EHsc rdl_topo_controller.cpp ws2_32.lib winmm.lib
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

#ifdef USE_REAL_RDL
#include <graph.h>
#include <robot_dynamics.h>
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
// 3. Fixed-Size Stack-Only Featherstone Spatial Algebra (Zero Heap Allocation)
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
    Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.d[i][j] = d[j][i];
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

struct DynamicNode {
    int  phys_idx = 0;                 // Physical joint index (0..9)
    int  parent_idx = -1;              // Index in active tree (-1 = root)
    int  axis = 1;                     // 0: X, 1: Y, 2: Z
    Vec3 offset_pos{};                 // Fixed translation from parent frame
    Mat3 fixed_rot = Mat3::identity(); // Fixed rotation before joint rotation
    Mat6 I_sp{};                       // Precomputed 6x6 spatial inertia in node frame
    double armature = 0.02;
    double damping = 0.0;
    double kp = 260.0;
    double kd = 28.0;
};

struct RdlModelSlot {
    uint32_t scene_id = SCENE_UR_SERIAL;
    uint32_t epoch = 0;
    uint32_t flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t applied_joint_mask = kBaseMaskUrSerial;
    int active_dof = 3;
    double rebuild_us = 0.0;
    DynamicNode nodes[kMaxPhysicalJoints]{};

#ifdef USE_REAL_RDL
    RDL::RobotDynamics* rdl_dyn_ptr = nullptr;
#endif

    // ========================================================================
    // Joint-by-Joint Incremental Topological Graph Reconstruction (Shadow Slot)
    // ========================================================================
    void reconstructFromTopology(uint32_t new_scene_id,
                                 uint32_t new_epoch,
                                 uint32_t new_flags,
                                 uint32_t installed_mask,
                                 double locked_joint_angle,
                                 double payload_mass) {
        auto t0 = osal::SteadyClock::now();

        scene_id = new_scene_id;
        epoch = new_epoch;
        flags = new_flags;

        const bool reconfig_on = (new_flags & TOPO_FLAG_RECONFIG_ENABLED) != 0;
        const bool lock_fault  = reconfig_on && ((new_flags & TOPO_FLAG_LOCK_FAULT_JOINT) != 0);
        const bool has_payload = reconfig_on && ((new_flags & TOPO_FLAG_PAYLOAD_ATTACHED) != 0) && (payload_mass > 1e-6);

        if (new_scene_id == SCENE_DUAL_BRANCH) {
            uint32_t eff_mask = reconfig_on ? (installed_mask | kBaseMaskDualBranch) : kBaseMaskDualBranch;
            buildDualBranchScene(eff_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        } else if (new_scene_id == SCENE_X_QUAD_BRANCH) {
            uint32_t eff_mask = reconfig_on ? (installed_mask | kBaseMaskXQuadBranch) : kBaseMaskXQuadBranch;
            buildXQuadBranchScene(eff_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        } else {
            uint32_t eff_mask = reconfig_on ? (installed_mask | kBaseMaskUrSerial) : kBaseMaskUrSerial;
            buildUrSerialScene(eff_mask, lock_fault, has_payload, locked_joint_angle, payload_mass);
        }

        // Compute exact bitmask of currently modeled active DOFs
        uint32_t active_mask = 0;
        for (int i = 0; i < active_dof; ++i) {
            active_mask |= (1u << nodes[i].phys_idx);
        }
        applied_joint_mask = active_mask;

        rebuild_us = osal::elapsedUs(t0, osal::SteadyClock::now());
    }

    // Zero-allocation General Branched-Tree RNEA (Inverse Dynamics)
    void rnea(const double* q_act, const double* qd_act, const double* qdd_act,
              const double grav[3], double* tau_out) const {
        Vec6 v[kMaxPhysicalJoints]{};
        Vec6 a[kMaxPhysicalJoints]{};
        Vec6 f[kMaxPhysicalJoints]{};
        Mat6 Xup[kMaxPhysicalJoints]{};

        const Vec6 a_grav = {{0.0, 0.0, 0.0, -grav[0], -grav[1], -grav[2]}};

        for (int i = 0; i < active_dof; ++i) {
            const DynamicNode& nd = nodes[i];
            Mat3 R = mat3Mul(nd.fixed_rot, Mat3::rotAxis(nd.axis, q_act[i]));
            Xup[i] = spatialTransform(R, nd.offset_pos);

            Vec6 vJ{};
            vJ[nd.axis] = qd_act[i];

            if (nd.parent_idx < 0) {
                v[i] = vJ;
                a[i] = mat6MulVec(Xup[i], a_grav);
                a[i][nd.axis] += qdd_act[i];
            } else {
                v[i] = mat6MulVec(Xup[i], v[nd.parent_idx]) + vJ;
                a[i] = mat6MulVec(Xup[i], a[nd.parent_idx]) + spatialCrossMotion(v[i], vJ);
                a[i][nd.axis] += qdd_act[i];
            }

            Vec6 Iv = mat6MulVec(nd.I_sp, v[i]);
            f[i] = mat6MulVec(nd.I_sp, a[i]) + spatialCrossForce(v[i], Iv);
        }

        for (int i = active_dof - 1; i >= 0; --i) {
            const DynamicNode& nd = nodes[i];
            tau_out[i] = f[i][nd.axis] + nd.armature * qdd_act[i];
            if (nd.parent_idx >= 0) {
                f[nd.parent_idx] = f[nd.parent_idx] + mat6TransMulVec(Xup[i], f[i]);
            }
        }
    }

    // Zero-allocation General Branched-Tree CRBA (Mass Matrix M(q), padded 10x10)
    void crba(const double* q_act, double M_padded[kMaxPhysicalJoints * kMaxPhysicalJoints]) const {
        std::memset(M_padded, 0, kMaxPhysicalJoints * kMaxPhysicalJoints * sizeof(double));
        Mat6 Xup[kMaxPhysicalJoints]{};
        Mat6 IC[kMaxPhysicalJoints]{};

        for (int i = 0; i < active_dof; ++i) {
            const DynamicNode& nd = nodes[i];
            Mat3 R = mat3Mul(nd.fixed_rot, Mat3::rotAxis(nd.axis, q_act[i]));
            Xup[i] = spatialTransform(R, nd.offset_pos);
            IC[i] = nd.I_sp;
        }

        for (int i = active_dof - 1; i >= 0; --i) {
            int p = nodes[i].parent_idx;
            if (p >= 0) {
                IC[p] = mat6Add(IC[p], spatialInertiaTransform(Xup[i], IC[i]));
            }
        }

        for (int i = 0; i < active_dof; ++i) {
            int ax_i = nodes[i].axis;
            Vec6 fh{};
            for (int r = 0; r < 6; ++r) fh[r] = IC[i].d[r][ax_i];
            M_padded[i * kMaxPhysicalJoints + i] = fh[ax_i] + nodes[i].armature;

            int j = i;
            while (nodes[j].parent_idx >= 0) {
                fh = mat6TransMulVec(Xup[j], fh);
                j = nodes[j].parent_idx;
                double val = fh[nodes[j].axis];
                M_padded[i * kMaxPhysicalJoints + j] = val;
                M_padded[j * kMaxPhysicalJoints + i] = val;
            }
        }
    }

private:
    // ---------------- Scene 0: UR-Style 6-DOF Arm (3 -> 4 -> 5 -> 6 DOF) ----------------
    void buildUrSerialScene(uint32_t mask, bool lock_j3, bool has_payload,
                            double locked_j3_angle, double payload_mass) {
        const bool has_j3 = (mask & (1u << 3)) != 0;
        const bool has_j4 = has_j3 && ((mask & (1u << 4)) != 0);
        const bool has_j5 = has_j4 && ((mask & (1u << 5)) != 0);

        const Mat6 I1 = spatialInertia(3.5, {{0.0,  0.0,    0.0}},  Mat3::diag(0.018, 0.018, 0.022));
        const Mat6 I2 = spatialInertia(4.2, {{0.20, 0.0,    0.0}},  Mat3::diag(0.015, 0.065, 0.065));
        const Mat6 I3 = spatialInertia(2.8, {{0.17, 0.0,    0.0}},  Mat3::diag(0.010, 0.035, 0.035));
        const Mat6 I4 = spatialInertia(1.2, {{0.0,  0.048,  0.0}},  Mat3::diag(0.004, 0.003, 0.004));
        const Mat6 I5 = spatialInertia(1.0, {{0.0,  0.0,   -0.048}}, Mat3::diag(0.003, 0.003, 0.002));
        const Mat6 I6 = spatialInertia(0.7, {{0.0,  0.045,  0.0}},  Mat3::diag(0.002, 0.002, 0.002));

        // Individual single-joint module docking collars (strictly matching MJCF mod_k_base)
        const Mat6 Ic0 = spatialInertia(0.30, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0010, 0.0010, 0.0010));
        const Mat6 Ic1 = spatialInertia(0.25, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0008, 0.0008, 0.0008));
        const Mat6 Ic2 = spatialInertia(0.20, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0006, 0.0006, 0.0006));

        Mat6 I3_eff = I3;
        if (has_j3) {
            Mat6 X3c = spatialTransform(Mat3::identity(), {{0.34, 0.10, 0.0}});
            I3_eff = mat6Add(I3_eff, spatialInertiaTransform(X3c, Ic0));
        }
        if (has_payload && !has_j5) {
            Mat6 I_pay = spherePayloadInertia(payload_mass);
            Mat6 X3p = spatialTransform(Mat3::identity(), {{0.34, 0.10, 0.0}});
            I3_eff = mat6Add(I3_eff, spatialInertiaTransform(X3p, I_pay));
        }

        int idx = 0;
        // J0: Shoulder Pan (Z)
        nodes[idx++] = {0, -1, 2, {{0.0, 0.0, 0.16}}, Mat3::identity(), I1, 0.030, 0.15, 260.0, 28.0};

        // J1: Shoulder Lift (Y)
        Mat6 I2_eff = I2;
        if (lock_j3) {
            Mat3 R23 = Mat3::rotAxis(1, locked_j3_angle);
            Mat6 X23 = spatialTransform(R23, {{0.40, -0.11, 0.0}});
            I2_eff = mat6Add(I2_eff, spatialInertiaTransform(X23, I3_eff));
        }
        int j1_idx = idx;
        nodes[idx++] = {1, 0, 1, {{0.0, 0.13, 0.0}}, Mat3::identity(), I2_eff, 0.035, 0.15, 340.0, 36.0};

        int parent_for_j3 = j1_idx;
        Vec3 offset_for_j3 = {{0.34, 0.10, 0.0}};
        Mat3 rot_for_j3 = Mat3::identity();

        if (!lock_j3) {
            parent_for_j3 = idx;
            nodes[idx++] = {2, j1_idx, 1, {{0.40, -0.11, 0.0}}, Mat3::identity(), I3_eff, 0.025, 0.12, 300.0, 32.0};
        } else {
            Mat3 R23 = Mat3::rotAxis(1, locked_j3_angle);
            parent_for_j3 = j1_idx;
            offset_for_j3 = Vec3{{0.40, -0.11, 0.0}} + mat3MulVec(R23, Vec3{{0.34, 0.10, 0.0}});
            rot_for_j3 = R23;
        }

        // Incremental single-joint wrist assembly: J3(Y) -> J4(Z) -> J5(Y)
        if (has_j3) {
            Mat6 I4_eff = I4;
            if (has_j4) {
                Mat6 X4c = spatialTransform(Mat3::identity(), {{0.0, 0.095, 0.0}});
                I4_eff = mat6Add(I4_eff, spatialInertiaTransform(X4c, Ic1));
            }
            int j3_idx = idx;
            nodes[idx++] = {3, parent_for_j3, 1, offset_for_j3, rot_for_j3, I4_eff, 0.020, 0.08, 160.0, 18.0};

            if (has_j4) {
                Mat6 I5_eff = I5;
                if (has_j5) {
                    Mat6 X5c = spatialTransform(Mat3::identity(), {{0.0, 0.0, -0.095}});
                    I5_eff = mat6Add(I5_eff, spatialInertiaTransform(X5c, Ic2));
                }
                int j4_idx = idx;
                nodes[idx++] = {4, j3_idx, 2, {{0.0, 0.095, 0.0}}, Mat3::identity(), I5_eff, 0.015, 0.06, 130.0, 15.0};

                if (has_j5) {
                    Mat6 I6_eff = I6;
                    if (has_payload) {
                        Mat6 I_pay = spherePayloadInertia(payload_mass);
                        Mat6 X6p = spatialTransform(Mat3::identity(), {{0.0, 0.095, 0.0}});
                        I6_eff = mat6Add(I6_eff, spatialInertiaTransform(X6p, I_pay));
                    }
                    nodes[idx++] = {5, j4_idx, 1, {{0.0, 0.0, -0.095}}, Mat3::identity(), I6_eff, 0.012, 0.05, 100.0, 12.0};
                }
            }
        }

        active_dof = idx;
    }

    // ---------------- Scene 1: Dual-Branch Y-Tree (5 -> 6 -> 7 -> 8 DOF) ----------------
    void buildDualBranchScene(uint32_t mask, bool lock_l_elbow, bool has_payload,
                              double locked_angle, double payload_mass) {
        const bool has_j5 = (mask & (1u << 5)) != 0;
        const bool has_j6 = has_j5 && ((mask & (1u << 6)) != 0);
        const bool has_j7 = has_j6 && ((mask & (1u << 7)) != 0);

        const Mat6 It0 = spatialInertia(4.0, {{0.0, 0.0, 0.0}},   Mat3::diag(0.030, 0.030, 0.035));
        const Mat6 It1 = spatialInertia(5.5, {{0.0, 0.0, 0.16}},  Mat3::diag(0.080, 0.050, 0.060));

        const Mat6 Il_sh = spatialInertia(1.5, {{0.0,  0.03, 0.0}}, Mat3::diag(0.005, 0.005, 0.005));
        const Mat6 Il_up = spatialInertia(2.0, {{0.13, 0.0,  0.0}}, Mat3::diag(0.006, 0.018, 0.018));
        const Mat6 Il_fo = spatialInertia(1.4, {{0.12, 0.0,  0.0}}, Mat3::diag(0.004, 0.012, 0.012));

        const Mat6 Ir_sh = spatialInertia(1.5, {{0.0, -0.03, 0.0}}, Mat3::diag(0.005, 0.005, 0.005));
        const Mat6 Ir_up = spatialInertia(2.0, {{0.13, 0.0,  0.0}}, Mat3::diag(0.006, 0.018, 0.018));
        const Mat6 Ir_fo = spatialInertia(1.4, {{0.12, 0.0,  0.0}}, Mat3::diag(0.004, 0.012, 0.012));

        const Mat6 Ic0 = spatialInertia(0.35, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0010, 0.0010, 0.0010));
        const Mat6 Ic1 = spatialInertia(0.30, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0010, 0.0010, 0.0010));
        const Mat6 Ic2 = spatialInertia(0.25, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0008, 0.0008, 0.0008));

        Mat6 It1_eff = It1;
        if (has_j5) {
            Mat6 Xtr = spatialTransform(Mat3::identity(), {{0.0, -0.22, 0.24}});
            It1_eff = mat6Add(It1_eff, spatialInertiaTransform(Xtr, Ic0));
        }

        Mat6 Il_fo_eff = Il_fo;
        if (has_payload && !has_j7) {
            Mat6 I_pay = spherePayloadInertia(payload_mass);
            Mat6 Xlp = spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}});
            Il_fo_eff = mat6Add(Il_fo_eff, spatialInertiaTransform(Xlp, I_pay));
        }

        int idx = 0;
        nodes[idx++] = {0, -1, 2, {{0.0, 0.0, 0.38}}, Mat3::identity(), It0,     0.040, 0.20, 300.0, 32.0};
        int torso_idx = idx;
        nodes[idx++] = {1,  0, 1, {{0.0, 0.0, 0.0}},  Mat3::identity(), It1_eff, 0.045, 0.22, 360.0, 38.0};

        // Branch 1: Left 3-DOF Arm (fixed base branch)
        int l_sh_idx = idx;
        nodes[idx++] = {2, torso_idx, 1, {{0.0, 0.22, 0.24}}, Mat3::identity(), Il_sh, 0.020, 0.10, 220.0, 24.0};

        Mat6 Il_up_eff = Il_up;
        if (lock_l_elbow) {
            Mat3 R_elb = Mat3::rotAxis(1, locked_angle);
            Mat6 X_elb = spatialTransform(R_elb, {{0.26, 0.0, 0.0}});
            Il_up_eff = mat6Add(Il_up_eff, spatialInertiaTransform(X_elb, Il_fo_eff));
        }
        int l_up_idx = idx;
        nodes[idx++] = {3, l_sh_idx, 0, {{0.0, 0.06, 0.0}}, Mat3::identity(), Il_up_eff, 0.020, 0.10, 220.0, 24.0};

        if (!lock_l_elbow) {
            nodes[idx++] = {4, l_up_idx, 1, {{0.26, 0.0, 0.0}}, Mat3::identity(), Il_fo_eff, 0.015, 0.08, 180.0, 20.0};
        }

        // Branch 2: Right 3-DOF Arm assembled one joint at a time: J5(R1) -> J6(R2) -> J7(R3)
        if (has_j5) {
            Mat6 Ir_sh_eff = Ir_sh;
            if (has_j6) {
                Mat6 Xc1 = spatialTransform(Mat3::identity(), {{0.0, -0.06, 0.0}});
                Ir_sh_eff = mat6Add(Ir_sh_eff, spatialInertiaTransform(Xc1, Ic1));
            }
            int r_sh_idx = idx;
            nodes[idx++] = {5, torso_idx, 1, {{0.0, -0.22, 0.24}}, Mat3::identity(), Ir_sh_eff, 0.020, 0.10, 220.0, 24.0};

            if (has_j6) {
                Mat6 Ir_up_eff = Ir_up;
                if (has_j7) {
                    Mat6 Xc2 = spatialTransform(Mat3::identity(), {{0.26, 0.0, 0.0}});
                    Ir_up_eff = mat6Add(Ir_up_eff, spatialInertiaTransform(Xc2, Ic2));
                }
                int r_up_idx = idx;
                nodes[idx++] = {6, r_sh_idx, 0, {{0.0, -0.06, 0.0}}, Mat3::identity(), Ir_up_eff, 0.020, 0.10, 220.0, 24.0};

                if (has_j7) {
                    Mat6 Ir_fo_eff = Ir_fo;
                    if (has_payload) {
                        Mat6 I_pay = spherePayloadInertia(payload_mass);
                        Mat6 Xrp = spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}});
                        Ir_fo_eff = mat6Add(Ir_fo_eff, spatialInertiaTransform(Xrp, I_pay));
                    }
                    nodes[idx++] = {7, r_up_idx, 1, {{0.26, 0.0, 0.0}}, Mat3::identity(), Ir_fo_eff, 0.015, 0.08, 180.0, 20.0};
                }
            }
        }

        active_dof = idx;
    }

    // ---------------- Scene 2: X-Shape 4-Branch (6 -> 7 -> 8 -> 9 -> 10 DOF) ----------------
    void buildXQuadBranchScene(uint32_t mask, bool lock_armA_elbow, bool has_payload,
                               double locked_angle, double payload_mass) {
        const bool has_j6 = (mask & (1u << 6)) != 0;
        const bool has_j7 = has_j6 && ((mask & (1u << 7)) != 0);
        const bool has_j8 = (mask & (1u << 8)) != 0;
        const bool has_j9 = has_j8 && ((mask & (1u << 9)) != 0);

        const Mat6 Ih0  = spatialInertia(3.2, {{0.0,  0.0, 0.0}}, Mat3::diag(0.025, 0.025, 0.030));
        const Mat6 Ih1  = spatialInertia(4.5, {{0.0,  0.0, 0.0}}, Mat3::diag(0.045, 0.045, 0.065));
        const Mat6 Iup  = spatialInertia(1.8, {{0.12, 0.0, 0.0}}, Mat3::diag(0.005, 0.014, 0.014));
        const Mat6 Ifo  = spatialInertia(1.2, {{0.11, 0.0, 0.0}}, Mat3::diag(0.003, 0.009, 0.009));

        const Mat6 Icol_up = spatialInertia(0.30, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0010, 0.0010, 0.0010));
        const Mat6 Icol_fo = spatialInertia(0.25, {{0.0, 0.0, 0.0}}, Mat3::diag(0.0008, 0.0008, 0.0008));

        constexpr double kRHub = 0.14;
        const double ang_a =  0.25 * kPi;  // +45 deg
        const double ang_b = -0.75 * kPi;  // -135 deg
        const double ang_c = -0.25 * kPi;  // -45 deg
        const double ang_d =  0.75 * kPi;  // +135 deg

        auto branchPos = [&](double rad) -> Vec3 {
            return {{kRHub * std::cos(rad), kRHub * std::sin(rad), 0.0}};
        };

        Mat6 Ih1_eff = Ih1;
        if (has_j6) {
            Mat6 Xhc = spatialTransform(Mat3::rotAxis(2, ang_c), branchPos(ang_c));
            Ih1_eff = mat6Add(Ih1_eff, spatialInertiaTransform(Xhc, Icol_up));
        }
        if (has_j8) {
            Mat6 Xhd = spatialTransform(Mat3::rotAxis(2, ang_d), branchPos(ang_d));
            Ih1_eff = mat6Add(Ih1_eff, spatialInertiaTransform(Xhd, Icol_up));
        }

        int idx = 0;
        nodes[idx++] = {0, -1, 2, {{0.0, 0.0, 0.42}}, Mat3::identity(), Ih0,     0.040, 0.20, 300.0, 32.0};
        int hub_idx = idx;
        nodes[idx++] = {1,  0, 1, {{0.0, 0.0, 0.0}},  Mat3::identity(), Ih1_eff, 0.045, 0.22, 360.0, 38.0};

        // Branch A (+45 deg, fixed)
        Mat6 Ia_fo = Ifo;
        if (has_payload && !has_j7) {
            Mat6 I_pay = spherePayloadInertia(payload_mass);
            Mat6 Xap = spatialTransform(Mat3::identity(), {{0.22, 0.0, 0.0}});
            Ia_fo = mat6Add(Ia_fo, spatialInertiaTransform(Xap, I_pay));
        }
        Mat6 Ia_up = Iup;
        if (lock_armA_elbow) {
            Mat3 R_elb = Mat3::rotAxis(1, locked_angle);
            Mat6 X_elb = spatialTransform(R_elb, {{0.24, 0.0, 0.0}});
            Ia_up = mat6Add(Ia_up, spatialInertiaTransform(X_elb, Ia_fo));
        }
        int a1_idx = idx;
        nodes[idx++] = {2, hub_idx, 1, branchPos(ang_a), Mat3::rotAxis(2, ang_a), Ia_up, 0.020, 0.10, 220.0, 24.0};
        if (!lock_armA_elbow) {
            nodes[idx++] = {3, a1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ia_fo, 0.015, 0.08, 170.0, 18.0};
        }

        // Branch B (-135 deg, fixed)
        int b1_idx = idx;
        nodes[idx++] = {4, hub_idx, 1, branchPos(ang_b), Mat3::rotAxis(2, ang_b), Iup, 0.020, 0.10, 220.0, 24.0};
        nodes[idx++] = {5, b1_idx,  1, {{0.24, 0.0, 0.0}}, Mat3::identity(),      Ifo, 0.015, 0.08, 170.0, 18.0};

        // Branch C (-45 deg, assembled joint-by-joint: J6 -> J7)
        if (has_j6) {
            Mat6 Ic_up = Iup;
            if (has_j7) {
                Mat6 Xc_fo = spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}});
                Ic_up = mat6Add(Ic_up, spatialInertiaTransform(Xc_fo, Icol_fo));
            }
            int c1_idx = idx;
            nodes[idx++] = {6, hub_idx, 1, branchPos(ang_c), Mat3::rotAxis(2, ang_c), Ic_up, 0.020, 0.10, 220.0, 24.0};

            if (has_j7) {
                Mat6 Ic_fo = Ifo;
                if (has_payload) {
                    Mat6 I_pay = spherePayloadInertia(payload_mass);
                    Mat6 Xcp = spatialTransform(Mat3::identity(), {{0.22, 0.0, 0.0}});
                    Ic_fo = mat6Add(Ic_fo, spatialInertiaTransform(Xcp, I_pay));
                }
                nodes[idx++] = {7, c1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ic_fo, 0.015, 0.08, 170.0, 18.0};
            }
        }

        // Branch D (+135 deg, assembled joint-by-joint: J8 -> J9)
        if (has_j8) {
            Mat6 Id_up = Iup;
            if (has_j9) {
                Mat6 Xd_fo = spatialTransform(Mat3::identity(), {{0.24, 0.0, 0.0}});
                Id_up = mat6Add(Id_up, spatialInertiaTransform(Xd_fo, Icol_fo));
            }
            int d1_idx = idx;
            nodes[idx++] = {8, hub_idx, 1, branchPos(ang_d), Mat3::rotAxis(2, ang_d), Id_up, 0.020, 0.10, 220.0, 24.0};

            if (has_j9) {
                nodes[idx++] = {9, d1_idx, 1, {{0.24, 0.0, 0.0}}, Mat3::identity(), Ifo, 0.015, 0.08, 170.0, 18.0};
            }
        }

        active_dof = idx;
    }
};

} // namespace rdl_rt

// ============================================================================
// 4. Cross-Platform TCP Framing & Signal Helpers
// ============================================================================
namespace {

volatile std::sig_atomic_t g_running = 1;
void sigHandler(int) { g_running = 0; }

bool recvExactTcp(osal::SocketHandle fd, void* buf, size_t len, int timeout_ms, bool& peer_closed) {
    peer_closed = false;
    char* ptr = static_cast<char*>(buf);
    size_t got = 0;

    while (got < len && g_running) {
        int r = osal::pollReadable(fd, (got == 0) ? timeout_ms : 20);
        if (r == 0) return false;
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
// 5. Dual-Thread Real-Time Controller + Shadow Graph Manager
// ============================================================================
class RdlTopoControllerApp {
public:
    RdlTopoControllerApp(std::string transport, uint16_t port, bool enable_rt, int rt_cpu)
        : transport_(std::move(transport)),
          port_(port),
          enable_rt_(enable_rt),
          rt_cpu_(rt_cpu) {
        slots_[0].reconstructFromTopology(SCENE_UR_SERIAL, 0, TOPO_FLAG_RECONFIG_ENABLED, kBaseMaskUrSerial, 0.0, 0.0);
        slots_[1].reconstructFromTopology(SCENE_UR_SERIAL, 0, TOPO_FLAG_RECONFIG_ENABLED, kBaseMaskUrSerial, 0.0, 0.0);
    }

    int run() {
        osal::PlatformEnv env(enable_rt_);
        if (!env.ok()) return -1;

        std::thread rt_thread(&RdlTopoControllerApp::rtControlLoop, this);
        netLoop();

        g_running = 0;
        if (rt_thread.joinable()) rt_thread.join();
        return 0;
    }

private:
    void rtControlLoop() {
        if (enable_rt_) {
            osal::configureRtThread(rt_cpu_);
        }

        osal::PeriodicTimer1kHz timer;
        SimToRdlPacket sim_in{};
        RdlToSimPacket rdl_out{};
        double dyn_sum_us = 0.0;
        uint64_t dyn_samples = 0;
        double dyn_wcet_us = 0.0;
        double jitter_max_us = 0.0;
        uint32_t drop_count = 0;

        double q_act[kMaxPhysicalJoints]{};
        double qd_act[kMaxPhysicalJoints]{};
        double qdd_zero[kMaxPhysicalJoints]{};
        double qd_zero[kMaxPhysicalJoints]{};
        double acc_cmd[kMaxPhysicalJoints]{};
        double tau_grav_act[kMaxPhysicalJoints]{};
        double tau_cor_act[kMaxPhysicalJoints]{};
        double grav_zero[3] = {0.0, 0.0, 0.0};

        g_in_rt_critical_section = true;

        while (g_running) {
            double jitter_us = timer.waitNextTickUs();
            if (dyn_samples > 20) {
                if (jitter_us > jitter_max_us) jitter_max_us = jitter_us;
                if (jitter_us > 1000.0) ++drop_count;
            }

            // Wait-free Shadow Graph hot-swap (0 ms stall, 0 heap alloc)
            int pend = pending_slot_.load(std::memory_order_acquire);
            if (pend >= 0) {
                active_slot_.store(pend, std::memory_order_release);
                pending_slot_.store(-1, std::memory_order_release);
            }
            const rdl_rt::RdlModelSlot& model = slots_[active_slot_.load(std::memory_order_relaxed)];

            rx_buf_.read(sim_in);

            const int n = model.active_dof;
            for (int i = 0; i < n; ++i) {
                int p = model.nodes[i].phys_idx;
                q_act[i]  = sim_in.q[p];
                qd_act[i] = sim_in.qd[p];
            }

            auto d0 = osal::SteadyClock::now();

            model.crba(q_act, rdl_out.M_flat);
            model.rnea(q_act, qd_zero, qdd_zero, sim_in.gravity, tau_grav_act);
            model.rnea(q_act, qd_act,  qdd_zero, grav_zero,      tau_cor_act);

            for (int i = 0; i < n; ++i) {
                const auto& nd = model.nodes[i];
                int p = nd.phys_idx;
                double e_q  = sim_in.q_des[p]  - sim_in.q[p];
                double e_qd = sim_in.qd_des[p] - sim_in.qd[p];
                acc_cmd[i] = sim_in.qdd_des[p] + nd.kp * e_q + nd.kd * e_qd;
            }

            std::memset(rdl_out.tau_cmd,  0, sizeof(rdl_out.tau_cmd));
            std::memset(rdl_out.tau_grav, 0, sizeof(rdl_out.tau_grav));

            for (int i = 0; i < n; ++i) {
                double m_acc = 0.0;
                for (int j = 0; j < n; ++j) {
                    m_acc += rdl_out.M_flat[i * kMaxPhysicalJoints + j] * acc_cmd[j];
                }
                int p = model.nodes[i].phys_idx;
                double tau_i = m_acc + tau_cor_act[i] + tau_grav_act[i] + model.nodes[i].damping * qd_act[i];
                rdl_out.tau_cmd[p]  = std::clamp(tau_i, -260.0, 260.0);
                rdl_out.tau_grav[p] = tau_grav_act[i];
            }

            double t_dyn_us = osal::elapsedUs(d0, osal::SteadyClock::now());

            ++dyn_samples;
            dyn_sum_us += t_dyn_us;
            if (dyn_samples > 10 && t_dyn_us > dyn_wcet_us) dyn_wcet_us = t_dyn_us;

            rdl_out.magic              = MAGIC_RDL_TO_SIM;
            rdl_out.ack_seq            = sim_in.seq;
            rdl_out.applied_scene_id   = model.scene_id;
            rdl_out.active_dof         = static_cast<uint32_t>(n);
            rdl_out.applied_epoch      = model.epoch;
            rdl_out.applied_flags      = model.flags;
            rdl_out.applied_joint_mask = model.applied_joint_mask;
            rdl_out.rt_drop_count      = drop_count;
            rdl_out.rt_heap_allocs     = g_rt_heap_alloc_count.load(std::memory_order_relaxed);
            rdl_out.t_dyn_us           = t_dyn_us;
            rdl_out.t_dyn_avg_us       = dyn_sum_us / static_cast<double>(dyn_samples);
            rdl_out.t_dyn_wcet_us      = dyn_wcet_us;
            rdl_out.t_rebuild_us       = model.rebuild_us;
            rdl_out.t_rt_jitter_us     = jitter_us;
            rdl_out.t_rt_jitter_max_us = jitter_max_us;

            tx_buf_.write(rdl_out);
            last_ack_seq_.store(sim_in.seq, std::memory_order_release);
        }

        g_in_rt_critical_section = false;
    }

    void maybeRebuildShadowGraph(const SimToRdlPacket& pkt) {
        if (pkt.scene_id == last_built_scene_ &&
            pkt.topology_epoch == last_built_epoch_ &&
            pkt.topology_flags == last_built_flags_ &&
            pkt.installed_joint_mask == last_built_mask_) {
            return;
        }
        while (pending_slot_.load(std::memory_order_acquire) != -1 && g_running) {
            osal::sleepUs(100);
        }
        int shadow_idx = 1 - active_slot_.load(std::memory_order_acquire);
        slots_[shadow_idx].reconstructFromTopology(
            pkt.scene_id,
            pkt.topology_epoch,
            pkt.topology_flags,
            pkt.installed_joint_mask,
            pkt.locked_joint_angle,
            pkt.payload_mass
        );
        last_built_scene_ = pkt.scene_id;
        last_built_epoch_ = pkt.topology_epoch;
        last_built_flags_ = pkt.topology_flags;
        last_built_mask_  = pkt.installed_joint_mask;
        pending_slot_.store(shadow_idx, std::memory_order_release);

        static const char* kSceneNames[3] = {"UR-6DOF", "DualBranch-Y", "X-QuadBranch"};
        const char* sname = (pkt.scene_id < 3) ? kSceneNames[pkt.scene_id] : "Unknown";
        std::cout << "[ShadowGraph] Scene=" << sname
                  << " | epoch=" << pkt.topology_epoch
                  << " | mask=0x" << std::hex << pkt.installed_joint_mask
                  << " | active_dof=" << std::dec << slots_[shadow_idx].active_dof
                  << " | rebuild=" << slots_[shadow_idx].rebuild_us << " us\n";
    }

    void pushAndFetchResponse(const SimToRdlPacket& pkt, RdlToSimPacket& out_pkt) {
        maybeRebuildShadowGraph(pkt);
        rx_buf_.write(pkt);

        for (int tries = 0; tries < 60 && g_running; ++tries) {
            if (last_ack_seq_.load(std::memory_order_acquire) == pkt.seq) {
                break;
            }
            osal::sleepUs(50);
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

        std::cout << "[RDL Controller] Listening on UDP *:" << port_
                  << " (Joint-by-Joint Dynamic Reconstruction). Press Ctrl+C to quit.\n";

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

        std::cout << "[RDL Controller] Listening on TCP *:" << port_
                  << " (Remote mode, TCP_NODELAY). Press Ctrl+C to quit.\n";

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

            char ip_str[INET_ADDRSTRLEN]{};
            ::inet_ntop(AF_INET, &cli_addr.sin_addr, ip_str, sizeof(ip_str));
            std::cout << "[TCP] Remote MuJoCo GUI connected from " << ip_str << ":" << ntohs(cli_addr.sin_port) << "\n";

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
            std::cout << "[TCP] Remote client disconnected.\n";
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
    uint32_t last_built_mask_  = kBaseMaskUrSerial;

    TripleBuffer<SimToRdlPacket> rx_buf_;
    TripleBuffer<RdlToSimPacket> tx_buf_;
    std::atomic<uint64_t> last_ack_seq_{0};
};

int main(int argc, char** argv) {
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

    RdlTopoControllerApp app(transport, port, enable_rt, rt_cpu);
    return app.run();
}
