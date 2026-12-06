#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/lac/vector.h>

// For Radial types
#include <recovery/recovery_common.h>

namespace radial
{
  using namespace dealii;

  // Compute the element-wise L^2 difference between two finite element fields
  // defined on the same mesh.
  template<int dim>
  void integrate_difference(const Mapping<dim>& mapping,
                            const DoFHandler<dim>& dof,
                            const Vector<double>& solution,
                            const DoFHandler<dim>& dof_enriched,
                            const Vector<double>& solution_enriched,
                            Vector<double>& difference,
                            const Quadrature<dim>& q)
  {
    // Base finite element field
    const FiniteElement<dim>& fe = dof.get_fe();
    FEValues<dim> fe_values(mapping, fe, q, update_values | update_JxW_values);
    std::vector<double> solution_values(q.size());

    // Enriched finite element field
    const FiniteElement<dim>& fe_enriched = dof_enriched.get_fe();
    FEValues<dim> fe_enriched_values(mapping, fe_enriched, q, update_values);
    std::vector<double> solution_enriched_values(q.size());
    radial::cell_pointer<dim> cell_enriched = dof_enriched.begin();

    for (const auto &cell : dof.active_cell_iterators())
    {
      fe_values.reinit(cell);
      fe_values.get_function_values(solution, solution_values);

      fe_enriched_values.reinit(cell_enriched);
      fe_enriched_values.get_function_values(solution_enriched, solution_enriched_values);

      double cell_difference = 0;

      for (const unsigned int q_index : fe_values.quadrature_point_indices())
      {
        double point_difference = solution_enriched_values[q_index] - solution_values[q_index];
        cell_difference += std::pow(point_difference, 2.0) * fe_values.JxW(q_index);
      }

      difference(cell->index()) = std::sqrt(cell_difference);

      ++cell_enriched;
    }
  }
} // namespace radial