#ifndef TOPO_PROTOCOL_HPP
#define TOPO_PROTOCOL_HPP

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <type_traits>

static constexpr uint32_t MAGIC_SIM_TO_RDL = 0x52444C54; // "RDLT"
static constexpr uint32_t MAGIC_RDL_TO_SIM = 0x544C4452; // "TLDR"
static constexpr int kMaxNq = 12; // X-Shape: 4 (ball quat) + 8 (revolute) = 12
static constexpr int kMaxNv = 11; // X-Shape: 3 (ball omega/tau) + 8 (revolute) = 11

// Selectable Robot Configuration Scenes (matches GUI dropdown index)
enum SceneId : uint32_t {
    SCENE_UR_SERIAL     = 0, // UR-Style 6-DOF Arm:        0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 DOF
    SCENE_DUAL_BRANCH   = 1, // Dual-Branch Y-Tree:        0 -> 1 -> ... -> 8 DOF
    SCENE_X_QUAD_BRANCH = 2, // X-Shape Spherical Base:    0 -> 3 (Ball) -> 4 -> ... -> 11 DOF
};

// Topology bitmask flags sent from MuJoCo GUI to Remote C++ RDL Server
enum TopologyFlags : uint32_t {
    TOPO_FLAG_DOCKED_MODULE    = (1u << 0), // At least 1 module installed on base
    TOPO_FLAG_LOCK_FAULT_JOINT = (1u << 1), // Fault degradation: fuse designated elbow joint (-1 DOF)
    TOPO_FLAG_PAYLOAD_ATTACHED = (1u << 2), // Attach 5 kg payload mass to active end-effector
    TOPO_FLAG_RECONFIG_ENABLED = (1u << 3), // Enable/disable online RDL dynamic reconstruction (A/B)
    TOPO_FLAG_SPACE_0G_MODE    = (1u << 4), // Microgravity space capture mode (0g)
};

#pragma pack(push, 1)

// Local MuJoCo (Full Modeling & Control) -> Remote C++ RDL (Pure RNEA / CRBA / ABA Engine)
// Fixed 436 bytes
struct SimToRdlPacket {
    uint32_t magic = MAGIC_SIM_TO_RDL;
    uint64_t seq = 0;
    double   sim_time = 0.0;
    uint32_t scene_id = SCENE_UR_SERIAL;
    uint32_t topology_flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t topology_epoch = 0;
    uint32_t installed_module_mask = 0x000u; // Bit m = physical module m installed (starts at 0 = empty base)
    double   locked_joint_angle = 0.0;
    double   payload_mass = 0.0;
    double   gravity[3] = {0.0, 0.0, -9.81};
    double   q[kMaxNq]{};    // Generalized positions from MuJoCo (ball uses [qw, qx, qy, qz] at q[0..3])
    double   qd[kMaxNv]{};   // Generalized velocities from MuJoCo (ball uses body-frame [wx, wy, wz] at qd[0..2])
    double   qdd[kMaxNv]{};  // Generalized accelerations from MuJoCo (input to RNEA)
    double   tau[kMaxNv]{};  // Applied generalized torques from MuJoCo (input to ABA)
};

// Remote C++ RDL -> Local MuJoCo GUI (RNEA + CRBA + ABA outputs & per-algorithm timing stats)
// Fixed 1288 bytes (fits single Ethernet UDP MTU 1472B with zero fragmentation)
struct RdlToSimPacket {
    uint32_t magic = MAGIC_RDL_TO_SIM;
    uint64_t ack_seq = 0;
    uint32_t applied_scene_id = SCENE_UR_SERIAL;
    uint32_t active_dof = 0;
    uint32_t applied_epoch = 0;
    uint32_t applied_flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t applied_module_mask = 0x000u;
    uint32_t rt_drop_count = 0;
    uint32_t rt_heap_allocs = 0;

    // Pure Dynamics Algorithm Outputs
    double   tau_rnea[kMaxNv]{};          // RNEA(q, qd, qdd, g) + D*qd
    double   qdd_aba[kMaxNv]{};           // ABA(q, qd, tau - D*qd, g)
    double   M_flat[kMaxNv * kMaxNv]{};   // CRBA(q) -> active_dof x active_dof packed into kMaxNv x kMaxNv

    // Per-Algorithm Microsecond Timing Statistics
    double   t_rnea_us = 0.0;
    double   t_rnea_avg_us = 0.0;
    double   t_rnea_wcet_us = 0.0;
    double   t_crba_us = 0.0;
    double   t_crba_avg_us = 0.0;
    double   t_crba_wcet_us = 0.0;
    double   t_aba_us = 0.0;
    double   t_aba_avg_us = 0.0;
    double   t_aba_wcet_us = 0.0;
    double   t_total_us = 0.0;
    double   t_rebuild_us = 0.0;
    double   t_rt_jitter_us = 0.0;
    double   t_rt_jitter_max_us = 0.0;
};

#pragma pack(pop)

static_assert(sizeof(SimToRdlPacket) == 436,  "SimToRdlPacket must be 436 bytes");
static_assert(sizeof(RdlToSimPacket) == 1288, "RdlToSimPacket must be 1288 bytes");

// Wait-free Triple Buffer for lock-free RT <-> Network thread exchange
template <typename T>
class TripleBuffer {
    static_assert(std::is_trivially_copyable<T>::value,
                  "TripleBuffer<T> requires a trivially copyable POD struct.");

public:
    TripleBuffer() = default;

    void write(const T& value) {
        buffers_[write_idx_] = value;
        uint8_t prev = shared_idx_.exchange(write_idx_ | kNewDataBit, std::memory_order_acq_rel);
        write_idx_ = prev & kIndexMask;
    }

    bool read(T& out_value) {
        uint8_t cur = shared_idx_.load(std::memory_order_acquire);
        if (cur & kNewDataBit) {
            uint8_t prev = shared_idx_.exchange(read_idx_, std::memory_order_acq_rel);
            read_idx_ = prev & kIndexMask;
            out_value = buffers_[read_idx_];
            return true;
        }
        out_value = buffers_[read_idx_];
        return false;
    }

private:
    static constexpr uint8_t kIndexMask  = 0x03;
    static constexpr uint8_t kNewDataBit = 0x04;

    T buffers_[3]{};
    uint8_t write_idx_ = 0;
    uint8_t read_idx_  = 1;
    std::atomic<uint8_t> shared_idx_{2};
};

#endif // TOPO_PROTOCOL_HPP
