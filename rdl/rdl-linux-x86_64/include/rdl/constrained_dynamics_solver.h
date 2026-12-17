// Copyright (C) 2025 Yipeng Li (yipengli.bice@gmail.com)
//
// This file is part of robot dynamics library.

#ifndef CONSTRAINED_DYNAMICS_SOLVER_H
#define CONSTRAINED_DYNAMICS_SOLVER_H

#include <dll_export.h>
#include <definitions.h>
#include <robot_dynamics.h>

namespace RDL {
    using namespace std;
    class ConstrainedDynamicsSolver {
    public:
        virtual ~ConstrainedDynamicsSolver() = default;
        
        /**
         * @brief Set the constraints object.
         * 
         * @param[in] constraints_ The loop constraints.
         * @param[in] num_constraints_ The number of loop constraints.
         */
        virtual void set_constraints(LoopConstraint* constraints_, size_t num_constraints_) = 0;

        /**
         * @brief Set the contact constraints object.
         * 
         * @param[in] constraints_ The contact constraints.
         * @param[in] num_constraints_ The number of contact constraints.
         */
        virtual void set_constraints(ContactConstraint* constraints_, size_t num_constraints_) = 0;

        /**
         * @brief Update the constraint parameters.
         * 
         * @param[in] constraint_
         * @param[in] constraint_id_ 
         */
        virtual void update_constraint(const LoopConstraint& constraint_, size_t constraint_id_) = 0;

        /**
         * @brief Update the contact constraint parameters.
         * 
         * @param[in] constraint_ The updated contact constraint.
         * @param[in] constraint_id_ The ID of the constraint to update.
         */
        virtual void update_constraint(const ContactConstraint& constraint_, size_t constraint_id_) = 0;

        /**
         * @brief Set the parameters object.
         * 
         * @param[in] beta_ The stabilization parameter for the constraint velocity.
         * @param[in] alpha_ The stabilization parameter for the constraint position.
         * @param[in] kv_ The gain for the constraint velocity projection.
         * @param[in] kp_ The gain for the constraint position projection.
         * @param[in] damping_factor_ The damping factor.   
         */
        virtual void set_parameters(double beta_, double alpha_, double kv_, double kp_, double damping_factor_) = 0;

        /**
         * @brief Activate or deactivate a constraint.
         * 
         * @param[in] constraint_id_ The ID of the constraint to activate or deactivate.
         * @param[in] is_active_ Whether the constraint should be active.
         */
        virtual void activate_constraint(size_t constraint_id_, bool is_active_) = 0;

        /**
         * @brief Solve the constrained dynamics.
         * 
         * @param[in] robot_dyns_ The robot dynamics associated with the constraints.
         * @param[in] robot_datas_ The robot data associated with the robot dynamics.
         * @param[in] num_robots_   The number of robots.
         */
        virtual void solve(RobotDynamics** robot_dyns_, RobotData** robot_datas_, size_t num_robots_) = 0;

        // this function will be deprecated in the future.
        virtual void project_constraint(RobotDynamics** robot_dyns_, RobotData** robot_datas_, size_t num_robots_) = 0;

        virtual void get_constraint_err(double* constraint_, double* constraint_derivative_, double* constraint_dderivative_, size_t dof_c_) = 0;

        virtual void get_lambda(double* lambda_, size_t dof_c_) = 0;

        /**
         * @brief Set the contact/impulsive solver configuration.
         *
         * @param[in] config_ Configuration parameters for ADMM/PGS contact and impulsive solving.
         */
        virtual void set_contact_solver_config(const ContactSolverConfig& config_) = 0;

        /**
         * @brief Reset cached warm-start primal/dual variables.
         */
        virtual void reset_warm_start() = 0;

        /**
         * @brief Solve impulsive (impact) dynamics. Computes bilateral + unilateral contact impulses
         *        and updates post-impact generalized velocities qd^+ in place in robot_datas_.
         *
         * @param[in] robot_dyns_  The robot dynamics associated with the constraints.
         * @param[in] robot_datas_ The robot data associated with the robot dynamics (qd is updated to qd^+).
         * @param[in] num_robots_  The number of robots.
         */
        virtual void solve_impulsive(RobotDynamics** robot_dyns_, RobotData** robot_datas_, size_t num_robots_) = 0;

        /**
         * @brief Solve velocity-impulse time-stepping contact dynamics (Moreau-Jean / Stewart-Trinkle).
         *        Jointly resolves closed-loop, sustained contact, friction, and impact over time step dt_.
         *
         * @param[in] robot_dyns_  The robot dynamics associated with the constraints.
         * @param[in] robot_datas_ The robot data (qdd stores equivalent acceleration; qd is updated if update_qd_ is true).
         * @param[in] num_robots_  The number of robots.
         * @param[in] dt_          Time step size (> 0).
         * @param[in] update_qd_   If true, updates robot_datas_[i]->qd to post-step velocity qd^{k+1}.
         */
        virtual void solve_velocity_step(RobotDynamics** robot_dyns_, RobotData** robot_datas_, size_t num_robots_, double dt_, bool update_qd_ = true) = 0;

        /**
         * @brief Get convergence diagnostics from the most recent contact/impulsive solve.
         *
         * @param[out] stats_ Solver statistics.
         */
        virtual void get_solver_stats(ContactSolverStats& stats_) const = 0;

        /**
         * @brief Export the operational-space inverse inertia matrix (Delassus matrix
         *        A = J_c * M^{-1} * J_c^T) assembled during the most recent solve, and/or its
         *        damped inverse Lambda_c = (A + damping * I)^{-1}.
         *
         * @note Must be called after solve(), solve_impulsive(), solve_velocity_step(), or
         *       project_constraint(). Symmetrizes the lower triangle automatically so both output
         *       matrices are complete symmetric dim_c_ x dim_c_ column-major matrices.
         * @param[out] A_inv_osim_ Optional dim_c_ x dim_c_ Delassus matrix Lambda_c^{-1} (column-major); nullptr to skip.
         * @param[out] Lambda_c_   Optional dim_c_ x dim_c_ operational-space inertia matrix (column-major); nullptr to skip.
         * @param[in]  dim_c_      Dimension of active constraints to export (must be <= active dim_constraint).
         * @param[in]  damping_    Non-negative diagonal damping added before inverting A for Lambda_c_.
         */
        virtual void get_operational_space_inertia(
            double* A_inv_osim_, double* Lambda_c_, size_t dim_c_, double damping_ = 0.0) = 0;
    };

    // method for manage the virtual class
    extern "C" {
        
        //RDL_EXPORT ConstrainedDynamicsSolver* createConstrainedDynamicsSolver(double beta_, double alpha_, double k2_, double k1_, size_t max_num_constraint_, size_t max_dim_constraint_, size_t total_dof_dyn_);
        RDL_EXPORT ConstrainedDynamicsSolver* createConstrainedDynamicsSolver(size_t num_models_, const size_t* total_dof_dyn_, size_t max_num_constraint_, size_t max_dim_constraint_);
        RDL_EXPORT void  deleteConstrainedDynamicsSolver(ConstrainedDynamicsSolver* ptr);
    }
}

#endif