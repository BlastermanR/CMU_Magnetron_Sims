#include "poisson.h"
#include "constants.h"

#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {
using Policy = Kokkos::RangePolicy<PoissonSolver::ExecutionSpace, Kokkos::IndexType<std::size_t>>;
constexpr int target_tag = 2;
constexpr int left_anode_tag = 30;
constexpr int right_anode_tag = 31;

template <class T>
auto upload(
    const PoissonSolver::ExecutionSpace &exec,
    const char *label,
    const std::vector<T> &source
) {
    Kokkos::View<T *, PoissonSolver::MemorySpace> view(std::string(label), source.size());
    auto host = Kokkos::create_mirror_view(view);
    for (std::size_t i = 0; i < source.size(); ++i) {
        host(i) = source[i];
    }
    Kokkos::deep_copy(exec, view, host);
    exec.fence(label);
    return view;
}
}  // namespace

int PoissonSolver::prepare(
    const ExecutionSpace &exec,
    const SimulationSetup &setup
) {
    // The stiffness matrix is scaled by permittivity and the out-of-plane
    // depth so that its nodal charges are expressed in coulombs.
    const double coefficient = constants::vacuum_permittivity_f_per_m *
                               setup.config.eps_r_air * setup.config.out_of_plane_depth_m;
    const std::size_t n = setup.nodes.size();
    if (!Kokkos::is_initialized() || n == 0 || setup.triangles.empty() ||
        !std::isfinite(coefficient) || coefficient <= 0 ||
        setup.config.eps_r_air <= 0 || setup.config.out_of_plane_depth_m <= 0) {
        return RF_INVALID_ARGUMENT;
    }
    std::vector<std::map<std::size_t, double>> rows(n);
    std::vector<Boundary> boundary(n, Free);
    std::vector<Triangle> triangles;
    triangles.reserve(setup.triangles.size());
    bool has_target = false;
    bool has_ground = false;

    // Assemble the sparse finite-element stiffness matrix while classifying
    // each mesh node as free, target-voltage, or ground-voltage constrained.
    for (const auto &element : setup.triangles) {
        const auto &nodes = element.nodes;
        for (const auto node : nodes) {
            if (node >= n) {
                return RF_INVALID_ARGUMENT;
            }
        }
        const auto &a = setup.nodes[nodes[0]];
        const auto &b = setup.nodes[nodes[1]];
        const auto &c = setup.nodes[nodes[2]];
        const double det = (b[0] - a[0]) * (c[1] - a[1]) -
                           (c[0] - a[0]) * (b[1] - a[1]);
        if (!std::isfinite(det) || det == 0) {
            return RF_INVALID_ARGUMENT;
        }
        const Triangle triangle{
            {nodes[0], nodes[1], nodes[2]},
            {(b[1] - c[1]) / det, (c[1] - a[1]) / det, (a[1] - b[1]) / det},
            {(c[0] - b[0]) / det, (a[0] - c[0]) / det, (b[0] - a[0]) / det},
        };
        triangles.push_back(triangle);
        const double scale = coefficient * (0.5 * std::abs(det));
        const int tag = element.physical_tag;
        const Boundary electrode =
            tag == target_tag
                ? Target
                : ((tag == left_anode_tag || tag == right_anode_tag) ? Ground : Free);
        has_target |= electrode == Target;
        has_ground |= electrode == Ground;
        for (int i = 0; i < 3; ++i) {
            const auto row = nodes[i];
            if (electrode != Free) {
                if (boundary[row] != Free && boundary[row] != electrode) {
                    return RF_INVALID_ARGUMENT;
                }
                boundary[row] = electrode;
            }
            for (int j = 0; j < 3; ++j) {
                rows[row][nodes[j]] += scale * (triangle.gx[i] * triangle.gx[j] +
                                                triangle.gy[i] * triangle.gy[j]);
            }
        }
    }
    if (!has_target || !has_ground) {
        return RF_INVALID_ARGUMENT;
    }

    // Each connected component needs a fixed potential to remove its nullspace.
    // Traverse matrix connectivity from all constrained nodes to verify that
    // every node belongs to an anchored component.
    std::vector<bool> anchored(n);
    std::vector<std::size_t> pending;
    for (std::size_t i = 0; i < n; ++i) {
        if (boundary[i] != Free) {
            anchored[i] = true;
            pending.push_back(i);
        }
    }
    for (std::size_t k = 0; k < pending.size(); ++k) {
        for (const auto &[column, value] : rows[pending[k]]) {
            if (value != 0 && !anchored[column]) {
                anchored[column] = true;
                pending.push_back(column);
            }
        }
    }
    if (pending.size() != n) {
        return RF_INVALID_ARGUMENT;
    }

    // Convert the row maps to compact CSR arrays and compute a Jacobi
    // preconditioner from each positive diagonal entry.
    std::vector<std::size_t> offsets{0}, columns;
    std::vector<double> values, inverse_diagonal(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double diagonal = rows[i][i];
        if (!std::isfinite(diagonal) || diagonal <= 0 ||
            !std::isfinite(1.0 / diagonal)) {
            return RF_INVALID_ARGUMENT;
        }
        inverse_diagonal[i] = 1.0 / diagonal;
        for (const auto &[column, value] : rows[i]) {
            if (!std::isfinite(value)) return RF_INVALID_ARGUMENT;
            if (value == 0) continue;
            columns.push_back(column);
            values.push_back(value);
        }
        offsets.push_back(columns.size());
    }

    // Upload the assembled system and allocate the solver work vectors.
    offsets_ = upload(exec, "Poisson offsets", offsets);
    columns_ = upload(exec, "Poisson columns", columns);
    values_ = upload(exec, "Poisson coefficients", values);
    inverse_diagonal_ = upload(exec, "Poisson inverse diagonal", inverse_diagonal);
    boundary_ = upload(exec, "Poisson electrodes", boundary);
    triangles_ = upload(exec, "Poisson triangles", triangles);
    residual_ = Vector("Poisson residual", n);
    direction_ = Vector("Poisson direction", n);
    product_ = Vector("Poisson matrix product", n);
    return RF_OK;
}

int PoissonSolver::solve(
    const ExecutionSpace &exec,
    const Charge &charge,
    const DriveState &drive,
    const Vector &potential,
    const Vector &ex,
    const Vector &ey,
    double tolerance,
    int max_iterations
) {
    const auto n = boundary_.extent(0);
    const auto cell_count = triangles_.extent(0);
    if (n == 0 || charge.extent(0) != n || potential.extent(0) != n ||
        ex.extent(0) != cell_count || ey.extent(0) != cell_count ||
        charge.data() == potential.data() || charge.data() == ex.data() ||
        charge.data() == ey.data() || ex.data() == ey.data() ||
        potential.data() == ex.data() || potential.data() == ey.data() ||
        !std::isfinite(tolerance) || tolerance <= 0 || tolerance >= 1 ||
        max_iterations <= 0 ||
        !std::isfinite(drive.target_voltage_v) || !std::isfinite(drive.ground_voltage_v)) {
        return RF_INVALID_ARGUMENT;
    }
    const auto boundary = boundary_;
    const auto offsets = offsets_;
    const auto columns = columns_;
    const auto values = values_;
    const auto inverse_diagonal = inverse_diagonal_;
    const auto residual = residual_;
    const auto direction = direction_;
    const auto product = product_;
    const double target = drive.target_voltage_v;
    const double ground = drive.ground_voltage_v;

    // Initialize the potential with prescribed electrode values and eliminate
    // those fixed values from the free-node right-hand side. Fixed entries in
    // the CG search direction remain zero.
    double weighted_residual = 0;
    Kokkos::parallel_reduce("Poisson initialize", Policy(exec, 0, n),
        KOKKOS_LAMBDA(std::size_t i, double &sum) {
            potential(i) = boundary(i) == Target ? target : (boundary(i) == Ground ? ground : 0);
            double rhs = 0;
            if (boundary(i) == Free) {
                rhs = charge(i);
                for (auto k = offsets(i); k < offsets(i + 1); ++k) {
                    const auto fixed = boundary(columns(k));
                    if (fixed == Target) rhs -= values(k) * target;
                    if (fixed == Ground) rhs -= values(k) * ground;
                }
            }
            residual(i) = rhs;
            direction(i) = rhs * inverse_diagonal(i);
            sum += rhs * direction(i);
        }, weighted_residual);
    if (!std::isfinite(weighted_residual)) {
        return RF_INVALID_ARGUMENT;
    }
    const double threshold = tolerance * tolerance * weighted_residual;

    // Solve the free-node system with Jacobi-preconditioned conjugate gradient.
    for (int iteration = 0; weighted_residual > threshold; ++iteration) {
        if (iteration == max_iterations) {
            return RF_INTERNAL_ERROR;
        }
        double curvature = 0;
        Kokkos::parallel_reduce("Poisson sparse multiply", Policy(exec, 0, n),
            KOKKOS_LAMBDA(std::size_t i, double &sum) {
                if (boundary(i) != Free) return;
                double value = 0;
                for (auto k = offsets(i); k < offsets(i + 1); ++k)
                    value += values(k) * direction(columns(k));
                product(i) = value;
                sum += direction(i) * value;
            }, curvature);
        if (!std::isfinite(curvature) || curvature <= 0) {
            return RF_INTERNAL_ERROR;
        }
        const double step = weighted_residual / curvature;
        double next_residual = 0;
        Kokkos::parallel_reduce("Poisson update", Policy(exec, 0, n),
            KOKKOS_LAMBDA(std::size_t i, double &sum) {
                if (boundary(i) != Free) return;
                potential(i) += step * direction(i);
                residual(i) -= step * product(i);
                sum += residual(i) * (residual(i) * inverse_diagonal(i));
            }, next_residual);
        if (!std::isfinite(next_residual)) {
            return RF_INTERNAL_ERROR;
        }
        const double beta = next_residual / weighted_residual;
        weighted_residual = next_residual;
        if (weighted_residual <= threshold) break;
        Kokkos::parallel_for("Poisson search direction", Policy(exec, 0, n),
            KOKKOS_LAMBDA(std::size_t i) {
                if (boundary(i) == Free)
                    direction(i) = residual(i) * inverse_diagonal(i) + beta * direction(i);
            });
    }
    // Recover the constant electric field in each linear triangle:
    // E = -grad(potential).
    const auto triangles = triangles_;
    Kokkos::parallel_for("Poisson electric field", Policy(exec, 0, cell_count),
        KOKKOS_LAMBDA(std::size_t t) {
            const auto &cell = triangles(t);
            double x = 0, y = 0;
            for (int i = 0; i < 3; ++i) {
                x -= potential(cell.nodes[i]) * cell.gx[i];
                y -= potential(cell.nodes[i]) * cell.gy[i];
            }
            ex(t) = x;
            ey(t) = y;
        });
    exec.fence("Poisson outputs ready");
    return RF_OK;
}
