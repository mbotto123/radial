#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_p1.h>

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/base/function.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/table.h>

#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools.h>

#include <estimation/estimation_tools.h>
#include <recovery/recovery_common.h>

//----------------------------------------------------------------------------//
// Test of L^2 difference function in 3D
//----------------------------------------------------------------------------//

using namespace dealii;

void integrate_difference_P1_P2_3D()
{
  const int dim = 3;
  const int order = 1;

  //--------------------------------------------------------------------------//
  // Function to interpolate from

  const int num_poly_coeffs = radial::get_min_points<dim>(order);

  // Monomial coefficients
  std::vector<double> coeffs(num_poly_coeffs);
  coeffs = {1, -3, 4, 1};

  // Monomial exponents
  const double exponents_array[] = {0, 0, 0,  // x^0 y^0 z^0
                                    1, 0, 0,  // x^1 y^0 z^0
                                    0, 1, 0,  // x^0 y^1 z^0
                                    0, 0, 1}; // x^0 y^0 z^1
  Table<2, double> exponents(num_poly_coeffs, dim, exponents_array);

  Functions::Polynomial<dim> linear(exponents, coeffs);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Mesh
  Triangulation<dim> triangulation;
  GridGenerator::subdivided_hyper_cube_with_simplices(triangulation, 2);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Base finite element field
  const FE_SimplexP<dim> fe(order);
  MappingP1<dim> mapping;

  DoFHandler<dim> dof_handler(triangulation); 
  dof_handler.distribute_dofs(fe);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute P1 interpolant
  Vector<double> interpolant_linear(dof_handler.n_dofs());

  VectorTools::interpolate(dof_handler, linear, interpolant_linear);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Enriched finite element field
  const int order_enriched = order + 1;
  const FE_SimplexP<dim> fe_enriched(order_enriched);

  DoFHandler<dim> dof_handler_enriched(triangulation); 
  dof_handler_enriched.distribute_dofs(fe_enriched);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute P2 interpolant
  Vector<double> interpolant_quadratic(dof_handler_enriched.n_dofs());

  VectorTools::interpolate(dof_handler_enriched, linear, interpolant_quadratic);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute L^2 difference between the two interpolants, which should be zero
  // because the two interpolants can capture the function we are interpolating
  // from exactly.

  QGaussSimplex<dim> quadrature(order_enriched + 1);
  
  Vector<double> difference(triangulation.n_cells());

  radial::integrate_difference(mapping, dof_handler, interpolant_linear,
                               dof_handler_enriched, interpolant_quadratic,
                               difference, quadrature);
  double global_diff = VectorTools::compute_global_error(triangulation,
                                                         difference,
                                                         VectorTools::L2_norm);

  if (global_diff < 1e-15)
    std::cout << "L^2 difference between P1 and P2 Passed" << std::endl;
  else
    std::cout << "L^2 difference between P1 and P2 Failed" << std::endl;
}

void integrate_difference_P2_P3_3D()
{
  const int dim = 3;
  const int order = 2;

  //--------------------------------------------------------------------------//
  // Function to interpolate from

  const int num_poly_coeffs = radial::get_min_points<dim>(order);

  // Monomial coefficients
  std::vector<double> coeffs(num_poly_coeffs);
  coeffs = {1, -3, 4, 1, 2, 7, 6, -5, -9, 1};

  // Monomial exponents
  const double exponents_array[] = {0, 0, 0,  // x^0 y^0 z^0
                                    1, 0, 0,  // x^1 y^0 z^0
                                    0, 1, 0,  // x^0 y^1 z^0
                                    0, 0, 1,  // x^0 y^0 z^1
                                    2, 0, 0,  // x^2 y^0 z^0
                                    1, 1, 0,  // x^1 y^1 z^0
                                    1, 0, 1,  // x^1 y^0 z^1
                                    0, 2, 0,  // x^0 y^2 z^0
                                    0, 1, 1,  // x^0 y^1 z^1
                                    0, 0, 2}; // x^0 y^0 z^2
  Table<2, double> exponents(num_poly_coeffs, dim, exponents_array);

  Functions::Polynomial<dim> quadratic(exponents, coeffs);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Mesh
  Triangulation<dim> triangulation;
  GridGenerator::subdivided_hyper_cube_with_simplices(triangulation, 2);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Base finite element field
  const FE_SimplexP<dim> fe(order);
  MappingP1<dim> mapping;

  DoFHandler<dim> dof_handler(triangulation); 
  dof_handler.distribute_dofs(fe);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute P2 interpolant
  Vector<double> interpolant_quadratic(dof_handler.n_dofs());

  VectorTools::interpolate(dof_handler, quadratic, interpolant_quadratic);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Enriched finite element field
  const int order_enriched = order + 1;
  const FE_SimplexP<dim> fe_enriched(order_enriched);

  DoFHandler<dim> dof_handler_enriched(triangulation); 
  dof_handler_enriched.distribute_dofs(fe_enriched);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute P3 interpolant
  Vector<double> interpolant_cubic(dof_handler_enriched.n_dofs());

  VectorTools::interpolate(dof_handler_enriched, quadratic, interpolant_cubic);
  //--------------------------------------------------------------------------//

  //--------------------------------------------------------------------------//
  // Compute L^2 difference between the two interpolants, which should be zero
  // because the two interpolants can capture the function we are interpolating
  // from exactly.

  QGaussSimplex<dim> quadrature(order_enriched + 1);
  
  Vector<double> difference(triangulation.n_cells());

  radial::integrate_difference(mapping, dof_handler, interpolant_quadratic,
                               dof_handler_enriched, interpolant_cubic,
                               difference, quadrature);
  double global_diff = VectorTools::compute_global_error(triangulation,
                                                         difference,
                                                         VectorTools::L2_norm);

  if (global_diff < 1e-15)
    std::cout << "L^2 difference between P2 and P3 Passed" << std::endl;
  else
    std::cout << "L^2 difference between P2 and P3 Failed" << std::endl;
}

int main()
{
  integrate_difference_P1_P2_3D();
  integrate_difference_P2_P3_3D();
}
