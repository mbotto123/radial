#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/lac/vector.h>

#include "estimation/estimation_tools_impl.h"

namespace radial
{
  using namespace dealii;

  // Explicit instantiations

  template void
  integrate_difference<2>(const Mapping<2>& mapping,
                          const DoFHandler<2>& dof,
                          const Vector<double>& solution,
                          const DoFHandler<2>& dof_enriched,
                          const Vector<double>& solution_enriched,
                          Vector<double>& difference,
                          const Quadrature<2>& q);
  template void
  integrate_difference<3>(const Mapping<3>& mapping,
                          const DoFHandler<3>& dof,
                          const Vector<double>& solution,
                          const DoFHandler<3>& dof_enriched,
                          const Vector<double>& solution_enriched,
                          Vector<double>& difference,
                          const Quadrature<3>& q);
} // namespace radial