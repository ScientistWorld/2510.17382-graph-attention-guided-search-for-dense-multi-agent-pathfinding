#include "../include/planner.hpp"

Solution solve(const Instance &ins, int verbose, const Deadline *deadline,
               int seed)
{
  // distance table
  auto D = DistTable(ins);
  info(1, "set distance table");

  // lacam
  auto lacam = LaCAM(&ins, &D, verbose, deadline, seed);
  info(1, "start lacam");
  auto solution = lacam.solve();
  if (solution.empty() || !LNS::ON) return solution;

  // [gym patch] with a single refiner, run LNS sequentially in this thread.
  // PLNS with one refiner runs the same LNS steps in a worker thread while the
  // calling thread busy-polls it, which burns a second core of CPU time; under
  // a CPU-time budget that halves the useful refinement time.
  if (PLNS::NUM_REFINERS <= 1) {
    info(1, "use sequential lns");
    auto refiner = LNS(&ins, &D, solution, deadline, seed, verbose);
    return refiner.refine();
  }

  // lns refinement
  info(1, "use lns");
  auto refiner = PLNS(&ins, &D, solution, deadline, verbose);
  return refiner.refine();
}
