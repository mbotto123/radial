#ifndef ESTIMATION_TOOLS_H
#define ESTIMATION_TOOLS_H

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/lac/vector.h>

namespace radial
{
  using namespace dealii;

  template<int dim>
  void integrate_difference(const Mapping<dim>& mapping,
                            const DoFHandler<dim>& dof,
                            const Vector<double>& solution,
                            const DoFHandler<dim>& dof_enriched,
                            const Vector<double>& solution_enriched,
                            Vector<double>& difference,
                            const Quadrature<dim>& q);


} // namespace radial

#endif // ESTIMATION_TOOLS_H