// Copyright (C) 2025 Yipeng Li (yipengli.bice@gmail.com)
//
// This file is part of robot dynamics library.

#ifndef ROBOT_DYNAMICS_H
#define ROBOT_DYNAMICS_H

#include <dll_export.h>
#include <graph.h>
#include <definitions.h>

namespace RDL{
    using namespace std;
    // dynamic model of a robot with a specified topology
    class RobotDynamics{
    public:
        virtual ~RobotDynamics()=default;

        /**
         * @brief Set the mdh associated with the link and joint.
         * 
         * @param[in] index_ Index of the link.
         * @param[in] mdh_   Modified Denavit-Hartenberg parameters (in accordance with Craig's notation).
         */
        virtual void set_mdh(size_t index_, const MDH& mdh_)=0; 

        /**
         * @brief Set the fixed transformation matrix of the frame fixed on the link.
         * 
         * @param[in] index_ Index of the link.
         * @param[in] T_     Homogeneous transformation matrix or [angle-axis and position] representation.
         * @param[in] dim_   Dimension of T_: 16 or 6.
         */
        virtual void set_fixed_transformation(size_t index_, const double* T_, size_t dim_) = 0;

        /**
         * @brief Set the dynamic parameters (i.e., the inertia matrix, mass, and center of mass) of the link.
         * 
         * @param[in] index_    Index of the link.
         * @param[in] dyn_param_ The dynamic parameters of the link.
         */
        virtual void set_dyn_param(size_t index_, const DynamicParam& dyn_param_)=0; 

        /**
         * @brief Set the spatial inertia matrix (in accordance with Featherstone's notation) of the link.
         * 
         * @param[in] index_    Index of the link.
         * @param[in] I_        Spatial inertia matrix.
         * @param[in] dim_      Dimension of I_ must be 10.
         */
        virtual void set_spatial_inertia(size_t index_, const double* I_, size_t dim_) = 0;
        
        /**
         * @brief Set the spatial gravitational acceleration of the system.
         * 
         * @param[in] g_    The gravitational acceleration of the system.
         * @param[in] dim_  Dimension of g_ must be 6.
         */
        virtual void set_spatial_gravitational_acc(const double* g_, size_t dim_) = 0;

        /**
         * @brief Set the spatial velocity and spatial acceleration of the base (in the case of floating base).
         *
         * @param[in] vb_   The spatial velocity.
         * @param[in] va_   The spatial acceleration.
         * @param[in] dim_  Dimension of g_ must be 6.
         */
        //virtual void set_base_spatial_motion(const double* vb_, const double* ab_, size_t dim_) = 0;

        /**
         * @brief Set the external spatial force exerted on the link. Please make sure that the external forcs are updated before calling backward_iterations() and forward_dynamics_aba().
         * 
         * @param[in] index_    Index of the link.
         * @param[in] f_ext_    The external spatial force.
         */
        virtual void set_ext_spatial_force(size_t index_, const SpatialVector& f_ext_) = 0;

        /**
         * @brief Set the joint type.
         * 
         * @param index_    Index of the joint.
         * @param type_     Type of the joint.
         * @param h_        This is only used for helical joint.
         */
        virtual void set_joint_type(size_t index_, JointType type_, double h_)=0;

        /**
         * @brief Build the model of the robot.
         * 
         * @note This function should be called after all parameters of the robot are set.
         */
        virtual void build_model() = 0;

        /**
         * @brief Forward iterations in the recursive Newton-Euler algorithm.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity with dimension equal to the DOF.
         * @param[in] qdd_      Generalized acceleration with dimension equal to the DOF.
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void forward_iterations(const double* qd_, const double* qdd_, size_t dof_dyn_) = 0;  

        /**
         * @brief Backward iterations in the recursive Newton-Euler algorithm.
         * 
         * @note This function should be called after the forward_iterations().
         * @param[out] tau_     The generalized torque with dimension equal to the DOF.
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void backward_iterations(double* tau_, size_t dof_dyn_) = 0;

        /**
         * @brief Forward kinematics for calculating all the transformation matrices.
         * 
         * @param[in] q_    Generalized position of the robot.
         * @param[in] dim_pos_  Dimension of the generalized position. 
         */
        virtual void forward_kinematics(const double* q_, size_t dim_pos_) = 0; 

        /**
         * @brief The forward dynamics (CRBA in Featherstone's book) for calculating the inertia matrix, the Coriolis and centrifugal matrix, and gravitational torque.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[out] M_       Inertia matrix (DOFxDOF).
         * @param[out] C_       Coriolis and centrifugal matrix (DOFxDOF).
         * @param[out] g_       Gravitational torque (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void forward_dynamics_crba(const double* qd_, double* M_, double* C_, double* g_, size_t dof_dyn_) = 0;  

        /**
         * @brief The forward dynamics (CRBA in Featherstone's book) for calculating the inertia matrix.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[out] M_       Inertia matrix (DOFxDOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void forward_dynamics_crba(double* M_, size_t dof_dyn_) = 0;

        /**
         * @brief Compute only the lower-triangular nonzero subtree blocks of the inertia matrix M(q)
         *        into an n x n column-major buffer, skipping full-matrix zeroing and upper-triangle copy.
         *        Intended for tree-sparse factorization (e.g. Featherstone LTDL) that reads only ancestor entries.
         *
         * @note This function should be called after the forward_kinematics().
         * @param[out] M_lower_ Output buffer of size dof_dyn_ x dof_dyn_ (column-major).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void forward_dynamics_crba_lower_blocks(double* M_lower_, size_t dof_dyn_) {
            forward_dynamics_crba(M_lower_, dof_dyn_);
        }

        /**
         * @brief Query the DOF-level elimination tree parent indices (length = DOF()).
         *        parent_dof_[k] is the parent DOF index (< k), or -1 for root DOFs.
         *
         * @param[out] parent_dof_ Output array of length dof_dyn_.
         * @param[in] dof_dyn_     DOF of the robot.
         */
        virtual void get_dof_parents(int* parent_dof_, size_t dof_dyn_) const {
            if (!parent_dof_) return;
            for (size_t k = 0; k < dof_dyn_; ++k) {
                parent_dof_[k] = static_cast<int>(k) - 1;
            }
        }

        /**
         * @brief Query coalesced contiguous ancestor DOF column ranges [starts_[r], starts_[r] + counts_[r])
         *        that affect the kinematics of frame index_.
         *
         * @param[in] index_       Frame / body index.
         * @param[out] starts_     Output array of range start column indices.
         * @param[out] counts_     Output array of range column counts.
         * @param[in] max_ranges_  Capacity of starts_ and counts_.
         * @return Number of ranges written.
         */
        virtual size_t get_frame_ancestor_dof_ranges(
            size_t index_, size_t* starts_, size_t* counts_, size_t max_ranges_) const {
            (void)index_;
            if (max_ranges_ == 0 || !starts_ || !counts_) return 0;
            starts_[0] = 0;
            counts_[0] = DOF();
            return 1;
        }
        
        /**
         * @brief Calculate the Coriolis and centrifugal matrix.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[out] C_       Coriolis and centrifugal matrix (DOFxDOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_coriolis_matrix(const double* qd_, double* C_, size_t dof_dyn_) = 0;

        /**
         * @brief Calculate the Coriolis force, i.e, C(q,qd)*qd.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[out] Cqd_     Bias force (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_coriolis_effect(const double* qd_, double* Cqd_, size_t dof_dyn_) = 0;

        /**
         * @brief Calculate the Coriolis transposed force, i.e, C^T(q,qd)*qd.
         *
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[out] Cqd_     Bias force (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_coriolis_transposed_effect(const double* qd_, double* CTqd_, size_t dof_dyn_) = 0;

        /**
         * @brief Calculate the gravitational torque.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[out] g_       Gravitational torque (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_gravitational_torque(double* g_, size_t dof_dyn_) = 0;

        /**
         * @brief Calculate the nonlinear effect of the system, i.e., C(q,qd)*qd + g
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[out] h_       Nonlinear effect (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_nonlinear_effect(const double* qd_, double* h_, size_t dof_dyn_) = 0;

        /**
         * @brief Forward dynamics (ABA in Featherstone's book) to obtain the generalized acceleration directly.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_   Generalized velocity of the robot (DOF)
         * @param[in] tau_  Generalized torque of the robot (DOF)
         * @param[out] qdd_  Generalized acceleration of the robot (DOF)
         * @param[in] dof_dyn_ DOF of the robot
         * @param[in] using_M_inv_only_ False: the ABA to obtain qdd. True: the ABA to solve the equation \f$M(q)x=b\f$.
         */
        virtual void forward_dynamics_aba(const double* qd_, const double* tau_, double* qdd_, size_t dof_dyn_, bool using_M_inv_only_) = 0;

        /**
         * @brief Calculate the jacobian matrix of the frame fixed on the link.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] index_    Index of the link.
         * @param[out] jac_     Jacobian matrix.
         * @param[in] rows_     Rows of jac_.
         * @param[in] cols_     Columns of jac_.
         * @param[in] reference_ The reference frame of jac_.
         */
        virtual void cal_jacobian(size_t index_, double* jac_, size_t rows_, size_t cols_,ReferenceFrame reference_) const = 0;

        /**
         * @brief Populate only the nonzero ancestor columns of the 6 x dof_dyn frame Jacobian
         *        (skipping full-matrix zeroing). Intended for callers that iterate strictly over
         *        the ranges returned by get_frame_ancestor_dof_ranges().
         */
        virtual void cal_jacobian_nonzero_only(
            size_t index_, double* jac_, size_t rows_, size_t cols_, ReferenceFrame reference_) const {
            cal_jacobian(index_, jac_, rows_, cols_, reference_);
        }

        /**
         * @brief Calculate all the bias accelerations, i.e., Jd*qd.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[in] dof_dyn_  DOF of the robot.
         */
        virtual void cal_bias_acceleration(const double* qd_, size_t dof_dyn_) = 0;

        /**
         * @brief Calculate the center of mass of the whole robot (especially for the case of floating base).
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[out] com_ The center of mass.
         * @param[in] dim_  Dimension must be 3.
         */
        virtual void cal_center_of_mass(double* com_, size_t dim_) = 0;

        /**
         * @brief Calculate the velocity of the center of mass.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] qd_       Generalized velocity of the robot (DOF).
         * @param[in] dim_qd_   DOF of the robot.
         * @param[out] com_vel_ The velocity of the center of mass.
         * @param[in] dim_vel_  Dimension must be 3.
         */
        virtual void cal_center_of_mass_vel(const double* qd_, size_t dim_qd_, double* com_vel_, size_t dim_vel_) = 0;

        /**
         * @brief Calculate the Jacobian matrix of the center of mass.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[out] jac_com_ The Jacobian matrix of the center of mass.
         * @param[in] rows_     Rows of jac_com_.
         * @param[in] cols_     Columns of jac_com_.
         */
        virtual void cal_jacobian_com(double* jac_com_, size_t rows_, size_t cols_) = 0;

        /**
         * @brief Calculate the momentum with respect to the total center of mass, i.e., the centroidal momentum.
         * 
         * @note This function should be called after forward_iterations().
         * @param[out] m_ang_ The angular momentum w.r.t. the inertia frame (assuming that the axes fixed to COM are aligned with inertia frame).
         * @param[out] m_lin_ The linear momentum of the COM w.r.t. the inertia frame.
         * @param[in] dim_ The dimension must be equal to 3.
         */
        virtual void cal_momentum(double* m_ang_, double* m_lin_, size_t dim_) = 0;

        /**
         * @brief Calculoate the Jacobian matrix of the centroidal momentum.
         * 
         * @note This function should be called after forward_kinematics().
         * @param[out] jac_momentum_ The Jacobian matrix of the centroid momentum.
         * @param[in] rows_ The row must be equal to 6.
         * @param[in] cols_ The column must be equal to the system DOF.
         */
        virtual void cal_jac_momentum(double* jac_momentum_, size_t rows_, size_t cols_) = 0;

        /**
         * @brief Calculate the bias momentum with respect to the total center of mass. Here, p=A(q)\dot q, the bias momentum is equal to \dot A(q)\dot q
         *
         * @note This function should be called after forward_kinematics().
         * @param[in] qd_ The generalized velocity of the system.
         * @param[in] dim_qd_ The dimension of the generalized velocity.
         * @param[out] bias_momentum_ The bias momentum with respect to the total center of mass.
         * @param[in] dim_ The dimension must be equal to 6.
         */
        virtual void cal_bias_momentum(const double* qd_, size_t dim_qd_, double* bias_momentum_, size_t dim_) = 0;

        /**
         * @brief Calculate the unconstrained operational-space inverse inertia matrix
         *        Lambda^{-1} = J_task * M^{-1} * J_task^T and/or the operational-space inertia matrix
         *        Lambda = (Lambda^{-1} + damping * I)^{-1} for an arbitrary task Jacobian.
         *
         * @note Must be called after forward_kinematics(). The joint-space mass matrix M(q) and its
         *       factorization (dense LLT for small/serial trees, Featherstone TreeSparseLTDL for
         *       large branched trees) are lazily computed once per forward_kinematics() call and reused
         *       across subsequent operational-space queries at the same configuration.
         * @param[in]  J_task_      Task Jacobian matrix (dim_task_ x dof_dyn_, column-major).
         * @param[in]  dim_task_    Number of task rows m_t.
         * @param[in]  dof_dyn_     Dynamic DOF of the robot (must equal DOF()).
         * @param[out] Lambda_inv_  Optional m_t x m_t inverse operational-space inertia (column-major); pass nullptr to skip.
         * @param[out] Lambda_      Optional m_t x m_t operational-space inertia (column-major); pass nullptr to skip.
         * @param[out] J_bar_       Optional dof_dyn_ x m_t dynamically consistent generalized inverse
         *                          M^{-1} * J_task^T * Lambda (column-major); pass nullptr to skip.
         * @param[in]  damping_     Non-negative diagonal damping for damped inversion near singularities.
         */
        virtual void cal_operational_space_inertia(
            const double* J_task_, size_t dim_task_, size_t dof_dyn_,
            double* Lambda_inv_, double* Lambda_,
            double* J_bar_ = nullptr, double damping_ = 0.0) = 0;

        /**
         * @brief Calculate the 6x6 unconstrained operational-space inertia matrix of a body-fixed frame
         *        using ancestor-column sparse Jacobian evaluation.
         *
         * @note Must be called after forward_kinematics(). Reuses the cached M(q) factorization.
         * @param[in]  index_       Link/frame index.
         * @param[in]  reference_   Reference frame for the frame Jacobian (BODY / WORLD / BODY_WORLD).
         * @param[out] Lambda_inv_  Optional 6x6 inverse operational-space inertia (column-major); pass nullptr to skip.
         * @param[out] Lambda_      Optional 6x6 operational-space inertia (column-major); pass nullptr to skip.
         * @param[in]  damping_     Non-negative diagonal damping for damped inversion near singularities.
         */
        virtual void cal_frame_operational_space_inertia(
            size_t index_, ReferenceFrame reference_,
            double* Lambda_inv_, double* Lambda_, double damping_ = 0.0) = 0;

        /**
         * @brief Compute and cache the contact/constraint-space inertia matrix
         *        Lambda_c = (J_c * M^{-1} * J_c^T + damping_c * I)^{-1} and its factorization for
         *        subsequent contact-consistent task queries via cal_constrained_operational_space_inertia().
         *
         * @note Must be called after forward_kinematics(). Passing dim_c_ == 0 clears the contact cache
         *       so subsequent constrained task queries seamlessly reduce to the unconstrained case.
         *       Uses pivoted symmetric LDLT on A_cc + damping_c * I to handle overdetermined / rank-deficient
         *       multi-contact configurations safely.
         * @param[in]  J_c_          Contact/constraint Jacobian matrix (dim_c_ x dof_dyn_, column-major);
         *                           may be nullptr when dim_c_ == 0.
         * @param[in]  dim_c_        Constraint dimension m_c (0 clears contact cache).
         * @param[in]  dof_dyn_      Dynamic DOF of the robot (must equal DOF()).
         * @param[out] Lambda_c_inv_ Optional m_c x m_c Delassus matrix J_c * M^{-1} * J_c^T (column-major); nullptr to skip.
         * @param[out] Lambda_c_     Optional m_c x m_c contact-space inertia matrix (column-major); nullptr to skip.
         * @param[out] N_c_          Optional dof_dyn_ x dof_dyn_ torque-space contact nullspace projector
         *                           I - J_c^T * J_c_bar^T (column-major); nullptr to skip.
         * @param[in]  damping_c_    Non-negative diagonal regularization for A_cc inversion (default 1e-6).
         */
        virtual void cal_contact_space_inertia(
            const double* J_c_, size_t dim_c_, size_t dof_dyn_,
            double* Lambda_c_inv_ = nullptr, double* Lambda_c_ = nullptr,
            double* N_c_ = nullptr, double damping_c_ = 1e-6) = 0;

        /**
         * @brief Calculate the contact-consistent operational-space inertia matrix Lambda_{t|c} of a task
         *        subject to the constraints cached by the most recent cal_contact_space_inertia() call:
         *            Lambda_{t|c}^{-1} = J_t * M_c^{-1} * J_t^T
         *                              = J_t M^{-1} J_t^T - (J_t M^{-1} J_c^T) Lambda_c (J_c M^{-1} J_t^T)
         *            Lambda_{t|c}      = (Lambda_{t|c}^{-1} + damping_t * I)^{-1}
         *
         * @note Must be called after forward_kinematics(). If no active contact cache is present (dim_c == 0
         *       or cal_contact_space_inertia() was not called since the last forward_kinematics()),
         *       this automatically falls back to unconstrained cal_operational_space_inertia().
         * @param[in]  J_task_        Task Jacobian matrix (dim_task_ x dof_dyn_, column-major).
         * @param[in]  dim_task_      Number of task rows m_t.
         * @param[in]  dof_dyn_       Dynamic DOF of the robot (must equal DOF()).
         * @param[out] Lambda_tc_inv_ Optional m_t x m_t contact-consistent inverse OSIM (column-major); nullptr to skip.
         * @param[out] Lambda_tc_     Optional m_t x m_t contact-consistent OSIM (column-major); nullptr to skip.
         * @param[out] J_bar_tc_      Optional dof_dyn_ x m_t contact-consistent dynamically consistent inverse
         *                            M_c^{-1} * J_task^T * Lambda_{t|c} (column-major); nullptr to skip.
         * @param[in]  damping_t_     Non-negative diagonal damping for task-space inversion near singularities.
         */
        virtual void cal_constrained_operational_space_inertia(
            const double* J_task_, size_t dim_task_, size_t dof_dyn_,
            double* Lambda_tc_inv_, double* Lambda_tc_,
            double* J_bar_tc_ = nullptr, double damping_t_ = 0.0) = 0;
        
        /**
         * @brief Get the spatial force exerted on the link
         * 
         * @note This function should be called after backward_iterations().
         * @param[in] index_ Index of the link.
         * @param[out] data_ The spatial force exerted on the link.
         * @param[in] dim_   Dimension of spatial force must be 6.
         */
        virtual void get_spatial_force(size_t index_, double* data_, size_t dim_) const = 0;

        /**
         * @brief Get the pose of the frame fixed on the link.
         * 
         * @note This function should be called after the forward_kinematics().
         * @param[in] index_ Index of the frame.
         * @param[out] data_ The pose of the frame.
         * @param[in] dim_   Dimension of the pose must be 6 or 16.
         */
        virtual void get_pose(size_t index_, double* data_, size_t dim_) const = 0;

        /**
         * @brief Get the bias acceleration.
         * 
         * @note This function should be called after the cal_bias_acceleration().
         * @param[in] index_ Index of the frame.
         * @param[out] data_ The bias acceleration.
         * @param[in] dim_   Dimension of the bias acceleration must be 6.
         * @param[in] reference_ The reference frame of the bias acceleration.
         */
        virtual void get_bias_acceleration(size_t index_, double* data_, size_t dim_, ReferenceFrame reference_) const = 0;
        // return the spatial velocity and acceleration of the joint
        /**
         * @brief Get the spatial velocity and acceleration of the frame.
         * 
         * @param[in] index_ Index of the frame.
         * @param[out] v_    Spatial velocity.
         * @param[out] a_    Spatial acceleration.
         * @param[in] dim_   Dimension of the velocity and acceleration must be 6.
         */
        virtual void get_spatial_motion(size_t index_, double* v_, double* a_, size_t dim_) const = 0;

        /**
         * @brief Return the DOF of the robot
         * 
         * @return size_t 
         */
        [[nodiscard]] virtual size_t DOF() const = 0;
        /**
         * @brief Return the number of the bodies.
         * 
         * @return size_t 
         */
        [[nodiscard]] virtual size_t num_body() const = 0;

        /**
         * @brief Return the dimension of the generalized position.
         * 
         * @return size_t 
         */
        [[nodiscard]] virtual size_t dim_position() const = 0;

        /**
         * @brief Return the type of the joint.
         * 
         * @param[in] index_ Index of the joint associated with the link.
         * @return JointType 
         */
        [[nodiscard]] virtual JointType joint_type(size_t index_) const = 0;

        /**
         * @brief Calculated the derivative of the generalized position.
         * 
         * @param[in] qd_in_    The generalized velocity.
         * @param[in] dof_dyn_  DOF of the system. 
         * @param[in] q_in_     The generalized position.
         * @param[out] qd_out_  The derivative of the generalized position (same dim as q_in_).
         * @param[in] dim_pos_  The dimension of the generalized position.
         */

        virtual void cal_position_derivative(const double* qd_in_, size_t dof_dyn_, const double* q_in_, double* qd_out_, size_t dim_pos_) const = 0;

        /**
         * @brief Update the generalized position. If quaternion is used, the quaternion will be updated using quaternion multiplication.
         * 
         * @param[in] qd_       The generalized velocity.
         * @param[in] dof_dyn_  DOF of the system. 
         * @param[in] q_        The generalized position.
         * @param[out] q_out_   The updated generalized position.
         * @param[in] dim_pos_  The dimension of the generalized position.
         * @param[in] step_     The time step.
         */
        virtual void update_position(const double* qd_, size_t dof_dyn_, const double* q_, double* q_out_, size_t dim_pos_, double step_) const = 0;
    };
    //RDL_EXPORT shared_ptr<RobotDynamics> createRobotDynamics(shared_ptr<Graph> graph); // This will cause the application binary interface issue. The compiler should always be consistent with the one which generated the dynamic linking library to avoid such an issue.
    extern "C" {
        RDL_EXPORT RobotDynamics* createRobotDynamics(Graph* graph);
        RDL_EXPORT void  deleteRobotDynamics(RobotDynamics* ptr);
    }
}
#endif