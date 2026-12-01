/**
 * @file robosnail.h
 * @brief ANSI C99/C11/C++17 Header for sneed-and-feed/robosnail (ROS 2 C-ABI).
 *
 * Exposes the 64-byte cache-line aligned static RoboSnailArena (731,456 B <= 2.0 MB),
 * Beltrami 9-tap exterior-curl 2mm cable glare filter, scale-invariant sheaf cavity CSP,
 * SE(2) kinematic contact-chain sheaf coboundary solver, and online Rank-2 so(16)
 * Cayley rotor adaptation with zero dynamic heap allocations.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef ROBOSNAIL_H
#define ROBOSNAIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define ROBOSNAIL_ALIGN64 alignas(64)
  #define ROBOSNAIL_STRUCT_ALIGN64 alignas(64)
  #define ROBOSNAIL_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define ROBOSNAIL_ALIGN64 __declspec(align(64))
  #define ROBOSNAIL_STRUCT_ALIGN64 __declspec(align(64))
  #define ROBOSNAIL_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define ROBOSNAIL_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define ROBOSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define ROBOSNAIL_MEMBER_ALIGN64
  #else
    #define ROBOSNAIL_STRUCT_ALIGN64
    #define ROBOSNAIL_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define ROBOSNAIL_ALIGN64 __attribute__((aligned(64)))
  #define ROBOSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define ROBOSNAIL_MEMBER_ALIGN64
#else
  #define ROBOSNAIL_ALIGN64
  #define ROBOSNAIL_STRUCT_ALIGN64
  #define ROBOSNAIL_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define ROBOSNAIL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define ROBOSNAIL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define ROBOSNAIL_STATIC_ASSERT_JOIN2(a, b) a##b
  #define ROBOSNAIL_STATIC_ASSERT_JOIN(a, b) ROBOSNAIL_STATIC_ASSERT_JOIN2(a, b)
  #define ROBOSNAIL_STATIC_ASSERT(cond, msg) \
      typedef char ROBOSNAIL_STATIC_ASSERT_JOIN(robosnail_static_assert_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* Geometry & Capacity Constants */
#define ROBOSNAIL_GRID_SIZE 128
#define ROBOSNAIL_MAX_PIXELS (128 * 128)
#define ROBOSNAIL_RING_BUFFER_SIZE (ROBOSNAIL_MAX_PIXELS * 4)
#define ROBOSNAIL_MAX_CONTACT_NODES 64
#define ROBOSNAIL_MAX_CONTACT_EDGES 128
#define ROBOSNAIL_ROTOR_DIM 16
#define ROBOSNAIL_MAX_CAVITY_OBJECTS 32
#define ROBOSNAIL_ARENA_SIZE_BYTES 731456
#define ROBOSNAIL_ARENA_MAX_CEILING_BYTES 2097152

/* Contact Edge Type Codes */
#define ROBOSNAIL_EDGE_UNILATERAL 0
#define ROBOSNAIL_EDGE_CONTAINER_NESTING 1
#define ROBOSNAIL_EDGE_PEG_DOCKING 2

/** Kinematic contact-graph node in SE(2) with se(2) velocity stalk (48 bytes). */
typedef struct RoboContactNode {
    uint32_t id;
    uint32_t color;
    float x;
    float y;
    float theta;
    float vx;
    float vy;
    float omega;
    float mass;
    float radius;
    uint32_t is_fixed;
    int32_t container_id;
} RoboContactNode;

/** Directed contact-sheaf edge with unit outward normal (32 bytes). */
typedef struct RoboContactEdge {
    uint32_t u;
    uint32_t v;
    float normal_x;
    float normal_y;
    float contact_distance;
    uint32_t is_active;
    uint32_t edge_type; /**< ROBOSNAIL_EDGE_UNILATERAL (0), CONTAINER_NESTING (1), or PEG_DOCKING (2) */
    uint32_t _pad;
} RoboContactEdge;

/** Solved beta_1 hollow-frame docking cavity descriptor (32 bytes). */
typedef struct CavityObject {
    uint32_t id;
    uint32_t color;
    float outer_dim;
    float inner_area;
    float token_side;
    float center_x;
    float center_y;
    uint32_t is_docked;
} CavityObject;

/** Real-time robotics diagnostics telemetry snapshot (32 bytes). */
typedef struct DiagnosticsTelemetry {
    float cable_spike_recovery_rate;
    float glare_rejection_rate;
    float max_norm_drift;
    uint32_t total_contact_nodes;
    uint32_t total_contact_edges;
    uint32_t cavity_csp_solved_count;
    uint32_t kinematic_chain_depth;
    uint32_t execution_cycles;
} DiagnosticsTelemetry;

/**
 * Static cache-resident RoboSnailArena (731,456 B <= 2.0 MB SRAM, 0 heap allocations).
 * Every major sub-buffer starts on an exact 64-byte cache-line boundary.
 */
typedef struct ROBOSNAIL_STRUCT_ALIGN64 RoboSnailArena {
    ROBOSNAIL_MEMBER_ALIGN64 float input_frame[ROBOSNAIL_MAX_PIXELS];         /* offset       0,  65,536 B */
    float glare_frame[ROBOSNAIL_MAX_PIXELS];                                  /* offset  65,536,  65,536 B */
    float curl_filtered[ROBOSNAIL_MAX_PIXELS];                                /* offset 131,072,  65,536 B */
    float cable_spikes[ROBOSNAIL_MAX_PIXELS];                                 /* offset 196,608,  65,536 B */
    float salience_map[ROBOSNAIL_MAX_PIXELS];                                 /* offset 262,144,  65,536 B */
    float scratch_buffer[ROBOSNAIL_MAX_PIXELS];                               /* offset 327,680,  65,536 B */
    float ring_buffer[ROBOSNAIL_RING_BUFFER_SIZE];                            /* offset 393,216, 262,144 B */
    uint8_t glare_mask[ROBOSNAIL_MAX_PIXELS];                                 /* offset 655,360,  16,384 B */
    uint8_t clock_mask[ROBOSNAIL_MAX_PIXELS];                                 /* offset 671,744,  16,384 B */
    uint8_t nope_mask[ROBOSNAIL_MAX_PIXELS];                                  /* offset 688,128,  16,384 B */
    uint8_t scratch_mask[ROBOSNAIL_MAX_PIXELS];                               /* offset 704,512,  16,384 B */
    RoboContactNode nodes[ROBOSNAIL_MAX_CONTACT_NODES];                       /* offset 720,896,   3,072 B */
    RoboContactEdge edges[ROBOSNAIL_MAX_CONTACT_EDGES];                       /* offset 723,968,   4,096 B */
    CavityObject cavities[ROBOSNAIL_MAX_CAVITY_OBJECTS];                      /* offset 728,064,   1,024 B */
    float rotor_A[ROBOSNAIL_ROTOR_DIM * ROBOSNAIL_ROTOR_DIM];                 /* offset 729,088,   1,024 B */
    float rotor_R[ROBOSNAIL_ROTOR_DIM * ROBOSNAIL_ROTOR_DIM];                 /* offset 730,112,   1,024 B */
    float rotor_v_in[ROBOSNAIL_ROTOR_DIM];                                    /* offset 731,136,      64 B */
    float rotor_v_out[ROBOSNAIL_ROTOR_DIM];                                   /* offset 731,200,      64 B */
    DiagnosticsTelemetry telemetry;                                           /* offset 731,264,      32 B */
    uint32_t num_nodes;                                                       /* offset 731,296 */
    uint32_t num_edges;                                                       /* offset 731,300 */
    uint32_t num_cavities;                                                    /* offset 731,304 */
    uint32_t width;                                                           /* offset 731,308 */
    uint32_t height;                                                          /* offset 731,312 */
    uint32_t frame_counter;                                                   /* offset 731,316 */
    uint8_t _padding[136];                                                    /* offset 731,320..731,456 */
} RoboSnailArena;

ROBOSNAIL_STATIC_ASSERT(sizeof(RoboContactNode) == 48, "RoboContactNode size must be 48 bytes");
ROBOSNAIL_STATIC_ASSERT(sizeof(RoboContactEdge) == 32, "RoboContactEdge size must be 32 bytes");
ROBOSNAIL_STATIC_ASSERT(sizeof(CavityObject) == 32, "CavityObject size must be 32 bytes");
ROBOSNAIL_STATIC_ASSERT(sizeof(DiagnosticsTelemetry) == 32, "DiagnosticsTelemetry size must be 32 bytes");
ROBOSNAIL_STATIC_ASSERT(sizeof(RoboSnailArena) == ROBOSNAIL_ARENA_SIZE_BYTES, "RoboSnailArena size must be 731456 bytes");

/* ========================================================================= */
/* Arena Lifecycle & Frame / State Loaders                                   */
/* ========================================================================= */

/**
 * @brief Returns sizeof(RoboSnailArena) in bytes (731,456).
 */
size_t robosnail_arena_size_bytes(void);

/**
 * @brief Zero-initializes a 64-byte aligned RoboSnailArena in-place and sets identity SO(16) rotor.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena (no-op if NULL or misaligned).
 * @param width Active frame width in [1, ROBOSNAIL_GRID_SIZE].
 * @param height Active frame height in [1, ROBOSNAIL_GRID_SIZE].
 */
void robosnail_arena_init(RoboSnailArena *arena, uint32_t width, uint32_t height);

/**
 * @brief Loads a finite 2D sensory input frame and optional glare/cable evaluation masks into the arena.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param input_frame Row-major array of @p width * @p height finite floats.
 * @param glare_mask Optional row-major array of @p width * @p height bytes (may be NULL).
 * @param true_cable_mask Optional row-major array of @p width * @p height finite floats (may be NULL).
 * @param width Frame width in [1, ROBOSNAIL_GRID_SIZE].
 * @param height Frame height in [1, ROBOSNAIL_GRID_SIZE].
 * @return 0 on success, -1 on null/misaligned arena, out-of-range dimensions, or non-finite inputs.
 */
int32_t robosnail_load_glare_frame(
    RoboSnailArena *arena,
    const float *input_frame,
    const uint8_t *glare_mask,
    const float *true_cable_mask,
    uint32_t width,
    uint32_t height
);

/**
 * @brief Loads a 16-element finite state vector into arena->rotor_v_in.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param v_in Array of 16 finite floats.
 * @return 0 on success, -1 on null/misaligned pointers or non-finite values.
 */
int32_t robosnail_set_rotor_input(RoboSnailArena *arena, const float *v_in);

/**
 * @brief Loads kinematic contact-graph nodes and edges into the arena with strict capacity bounds.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param nodes Array of @p num_nodes RoboContactNode entries (may be NULL if @p num_nodes == 0).
 * @param num_nodes Number of nodes in [0, ROBOSNAIL_MAX_CONTACT_NODES].
 * @param edges Array of @p num_edges RoboContactEdge entries (may be NULL if @p num_edges == 0).
 * @param num_edges Number of edges in [0, ROBOSNAIL_MAX_CONTACT_EDGES].
 * @return 0 on success, -1 on null/misaligned pointers or capacity overflow.
 */
int32_t robosnail_set_contact_graph(
    RoboSnailArena *arena,
    const RoboContactNode *nodes,
    uint32_t num_nodes,
    const RoboContactEdge *edges,
    uint32_t num_edges
);

/* ========================================================================= */
/* Core Embodied Robotics Operators                                          */
/* ========================================================================= */

/**
 * @brief Runs the 9-tap Beltrami exterior-curl filter in-place across the active arena frame.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param spike_recovery_out Optional output receiving 2mm cable spike recovery rate (may be NULL).
 * @param glare_rejection_out Optional output receiving specular floor glare rejection rate (may be NULL).
 * @return 0 on success, -1 on null or misaligned @p arena.
 */
int32_t robosnail_process_cable_glare(
    RoboSnailArena *arena,
    float *spike_recovery_out,
    float *glare_rejection_out
);

/**
 * @brief Executes an online Rank-2 so(16) Cayley rotor step on basis plane (u_idx, v_idx).
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param u_idx First basis index in [0, 15].
 * @param v_idx Second basis index in [0, 15].
 * @param alpha Finite Lie-algebra generator angle parameter.
 * @param norm_drift_out Optional output receiving | ||v_out|| - ||v_in|| | (may be NULL).
 * @return 0 on success, -1 on null/misaligned @p arena, index >= 16, or non-finite inputs.
 */
int32_t robosnail_cayley_rotor_step(
    RoboSnailArena *arena,
    uint32_t u_idx,
    uint32_t v_idx,
    float alpha,
    float *norm_drift_out
);

/**
 * @brief Executes an online Rank-2 so(16) Cayley rotor step from arbitrary generator vectors u_vec, v_vec.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param u_vec First 16-element finite generator vector.
 * @param v_vec Second 16-element finite generator vector.
 * @param alpha Finite Lie-algebra generator scale parameter.
 * @param norm_drift_out Optional output receiving | ||v_out|| - ||v_in|| | (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or non-finite inputs.
 */
int32_t robosnail_cayley_rotor_step_vectors(
    RoboSnailArena *arena,
    const float *u_vec,
    const float *v_vec,
    float alpha,
    float *norm_drift_out
);

/**
 * @brief Solves the scale-invariant sheaf cavity CSP: S_tok = sqrt(max(0, outer_side^2 - frame_area)).
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param outer_side Non-negative finite outer bounding side S_ref.
 * @param frame_area Non-negative finite occupied solid frame area A_ref.
 * @param token_side_out Optional output receiving solved token side S_tok (may be NULL).
 * @return 0 on success, -1 on null/misaligned @p arena or negative/non-finite dimensions.
 */
int32_t robosnail_cavity_csp_solve(
    RoboSnailArena *arena,
    float outer_side,
    float frame_area,
    float *token_side_out
);

/**
 * @brief Propagates ego displacement (dx, dy) across the active SE(2) kinematic contact-chain sheaf.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param ego_id Node ID of the actuated ego body.
 * @param dx Finite commanded x-displacement.
 * @param dy Finite commanded y-displacement.
 * @param out_dx Optional output receiving feasible x-displacement (may be NULL).
 * @param out_dy Optional output receiving feasible y-displacement (may be NULL).
 * @return 0 on success, -1 on null/misaligned @p arena or non-finite displacement.
 */
int32_t robosnail_solve_contact_sheaf(
    RoboSnailArena *arena,
    uint32_t ego_id,
    float dx,
    float dy,
    float *out_dx,
    float *out_dy
);

/**
 * @brief Copies the 32-byte DiagnosticsTelemetry snapshot from the arena.
 * @param arena Pointer to a 64-byte aligned RoboSnailArena.
 * @param out_telemetry Writable destination pointer for DiagnosticsTelemetry.
 * @return 0 on success, -1 on null/misaligned pointers.
 */
int32_t robosnail_get_diagnostics(
    const RoboSnailArena *arena,
    DiagnosticsTelemetry *out_telemetry
);

#ifdef __cplusplus
}
#endif

#endif /* ROBOSNAIL_H */
