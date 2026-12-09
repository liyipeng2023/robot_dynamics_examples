#ifndef TOPO_PROTOCOL_HPP
#define TOPO_PROTOCOL_HPP

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <type_traits>

static constexpr uint32_t MAGIC_SIM_TO_RDL = 0x52444C54; // "RDLT"
static constexpr uint32_t MAGIC_RDL_TO_SIM = 0x544C4452; // "TLDR"
static constexpr int kMaxPhysicalJoints = 10;

// Selectable Robot Configuration Scenes (matches GUI dropdown index)
enum SceneId : uint32_t {
    SCENE_UR_SERIAL     = 0, // UR-Style 6-DOF Arm: 3 -> 4 -> 5 -> 6 DOF (joint-by-joint)
    SCENE_DUAL_BRANCH   = 1, // Dual-Branch Y-Tree: 5 -> 6 -> 7 -> 8 DOF (joint-by-joint)
    SCENE_X_QUAD_BRANCH = 2, // X-Shape 4-Branch:   6 -> 7 -> 8 -> 9 -> 10 DOF (joint-by-joint)
};

// Default base joint masks before carrier installs additional single-joint modules
static constexpr uint32_t kBaseMaskUrSerial     = 0x007u; // bits 0..2 (3-DOF)
static constexpr uint32_t kBaseMaskDualBranch   = 0x01Fu; // bits 0..4 (5-DOF)
static constexpr uint32_t kBaseMaskXQuadBranch  = 0x03Fu; // bits 0..5 (6-DOF)

// Topology bitmask flags sent from MuJoCo GUI to C++ RDL Controller
enum TopologyFlags : uint32_t {
    TOPO_FLAG_DOCKED_MODULE    = (1u << 0), // Summary flag: at least 1 modular joint installed
    TOPO_FLAG_LOCK_FAULT_JOINT = (1u << 1), // Fault degradation: fuse designated elbow joint (-1 DOF)
    TOPO_FLAG_PAYLOAD_ATTACHED = (1u << 2), // Attach 5 kg payload mass to active end-effector
    TOPO_FLAG_RECONFIG_ENABLED = (1u << 3), // Enable/disable online RDL dynamic reconstruction (A/B)
    TOPO_FLAG_SPACE_0G_MODE    = (1u << 4), // Microgravity space capture mode (0g)
};

#pragma pack(push, 1)

// PC MuJoCo GUI -> Windows / macOS / Linux C++ RDL (Fixed 476 bytes)
struct SimToRdlPacket {
    uint32_t magic = MAGIC_SIM_TO_RDL;
    uint64_t seq = 0;
    double   sim_time = 0.0;
    uint32_t scene_id = SCENE_UR_SERIAL;
    uint32_t topology_flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t topology_epoch = 0;
    uint32_t installed_joint_mask = kBaseMaskUrSerial; // Bit i = physical joint i installed
    double   locked_joint_angle = 0.0;
    double   payload_mass = 0.0;
    double   gravity[3] = {0.0, 0.0, -9.81};
    double   q[kMaxPhysicalJoints]{};
    double   qd[kMaxPhysicalJoints]{};
    double   q_des[kMaxPhysicalJoints]{};
    double   qd_des[kMaxPhysicalJoints]{};
    double   qdd_des[kMaxPhysicalJoints]{};
};

// Windows / macOS / Linux C++ RDL -> PC MuJoCo GUI (Fixed 1048 bytes, fits single UDP MTU)
struct RdlToSimPacket {
    uint32_t magic = MAGIC_RDL_TO_SIM;
    uint64_t ack_seq = 0;
    uint32_t applied_scene_id = SCENE_UR_SERIAL;
    uint32_t active_dof = 3;
    uint32_t applied_epoch = 0;
    uint32_t applied_flags = TOPO_FLAG_RECONFIG_ENABLED;
    uint32_t applied_joint_mask = kBaseMaskUrSerial; // Active joints modeled by RDL
    uint32_t rt_drop_count = 0;
    uint32_t rt_heap_allocs = 0;
    double   tau_cmd[kMaxPhysicalJoints]{};
    double   tau_grav[kMaxPhysicalJoints]{};
    double   M_flat[kMaxPhysicalJoints * kMaxPhysicalJoints]{};
    double   t_dyn_us = 0.0;
    double   t_dyn_avg_us = 0.0;
    double   t_dyn_wcet_us = 0.0;
    double   t_rebuild_us = 0.0;
    double   t_rt_jitter_us = 0.0;
    double   t_rt_jitter_max_us = 0.0;
};

#pragma pack(pop)

static_assert(sizeof(SimToRdlPacket) == 476,  "SimToRdlPacket must be 476 bytes");
static_assert(sizeof(RdlToSimPacket) == 1048, "RdlToSimPacket must be 1048 bytes");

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
