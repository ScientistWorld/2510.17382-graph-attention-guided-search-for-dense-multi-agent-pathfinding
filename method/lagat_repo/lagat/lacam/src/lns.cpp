#include "../include/lns.hpp"

bool LNS::ON = true;
int LNS::MAX_LOOP_CNT = 100000;
float LNS::SPATIAL_PROB = 0.0;
int LNS::MAX_GROUP = 30;
float LNS::CAP_FRAC = 0.25;

LNS::LNS(const Instance *_ins, DistTable *_D, Solution &_solution,
         const Deadline *_deadline, const int seed, const int _verbose)
    : ins(_ins),
      D(_D),
      solution_paths(translateConfigsToPaths(_solution)),
      cost(get_sum_of_costs_paths(solution_paths)),
      deadline(_deadline),
      MT(std::mt19937(seed)),
      verbose(_verbose),
      N(ins->N),
      V_size(ins->G->size()),
      order(N, 0),
      CT(ins),
      loop_cnt(0)
{
  std::iota(order.begin(), order.end(), 0);
  for (auto i = 0; i < N; ++i) CT.enrollPath(i, solution_paths[i]);
}

LNS::~LNS() {}

Solution LNS::refine()
{
  if (!ON) return translatePathsToConfigs(solution_paths);
  if (solution_paths[0].empty()) return Solution();
  solver_info(0, "lns begins, cost: ", cost);
  while (!is_expired(deadline) && loop_cnt < MAX_LOOP_CNT) step();
  solver_info(0, "lns ends,   cost: ", cost);
  return translatePathsToConfigs(solution_paths);
}

void LNS::step()
{
  if (SPATIAL_PROB > 0 && get_random_float(MT) < SPATIAL_PROB) {
    step_spatial();
    return;
  }
  ++loop_cnt;

  auto cost_before = cost;
  std::shuffle(order.begin(), order.end(), MT);

  const auto num_refine_agents =
      std::max(1, std::min(get_random_int(MT, 1, MAX_GROUP), std::max(1, int(N * CAP_FRAC))));
  solver_info(5, "size of modif set: ", num_refine_agents);
  for (auto k = 0; (k + 1) * num_refine_agents < N; ++k) {
    auto old_cost = 0;
    auto new_cost = 0;

    // compute old cost
    for (auto _i = 0; _i < num_refine_agents; ++_i) {
      const auto i = order[k * num_refine_agents + _i];
      old_cost += get_path_cost(solution_paths[i]);
      CT.clearPath(i, solution_paths[i]);
    }

    // re-planning
    Paths new_paths(num_refine_agents);
    for (auto _i = 0; _i < num_refine_agents; ++_i) {
      const auto i = order[k * num_refine_agents + _i];
      new_paths[_i] = sipp(i, ins->starts[i], ins->goals[i], D, &CT, deadline,
                           old_cost - new_cost - 1);
      if (new_paths[_i].empty()) break;  // failure
      new_cost += get_path_cost(new_paths[_i]);
      CT.enrollPath(i, new_paths[_i]);
    }

    if (!new_paths[num_refine_agents - 1].empty() && new_cost <= old_cost) {
      // success
      for (auto _i = 0; _i < num_refine_agents; ++_i) {
        const auto i = order[k * num_refine_agents + _i];
        solution_paths[i] = new_paths[_i];
      }
      cost = cost - old_cost + new_cost;
    } else {
      // failure
      for (auto _i = 0; _i < num_refine_agents; ++_i) {
        const auto i = order[k * num_refine_agents + _i];
        if (!new_paths[_i].empty()) CT.clearPath(i, new_paths[_i]);
        CT.enrollPath(i, solution_paths[i]);
      }
    }
  }

  solver_info(cost < cost_before ? 3 : 4, "cost: ", cost_before, " -> ", cost);
}

// [gym patch] ---------------------------------------------------------------
void LNS::replan_group(const std::vector<int> &group)
{
  const int m = group.size();
  if (m == 0) return;
  auto old_cost = 0;
  auto new_cost = 0;
  for (auto i : group) {
    old_cost += get_path_cost(solution_paths[i]);
    CT.clearPath(i, solution_paths[i]);
  }
  Paths new_paths(m);
  for (auto k = 0; k < m; ++k) {
    const auto i = group[k];
    new_paths[k] = sipp(i, ins->starts[i], ins->goals[i], D, &CT, deadline,
                        old_cost - new_cost - 1);
    if (new_paths[k].empty()) break;  // failure
    new_cost += get_path_cost(new_paths[k]);
    CT.enrollPath(i, new_paths[k]);
  }
  if (!new_paths[m - 1].empty() && new_cost <= old_cost) {
    for (auto k = 0; k < m; ++k) solution_paths[group[k]] = new_paths[k];
    cost = cost - old_cost + new_cost;
  } else {
    for (auto k = 0; k < m; ++k) {
      const auto i = group[k];
      if (!new_paths[k].empty()) CT.clearPath(i, new_paths[k]);
      CT.enrollPath(i, solution_paths[i]);
    }
  }
}

void LNS::step_spatial()
{
  ++loop_cnt;
  const auto cost_before = cost;
  const auto num_refine_agents =
      std::max(1, std::min(get_random_int(MT, 1, MAX_GROUP), std::max(1, int(N * CAP_FRAC))));

  auto delay_weight = [&](const int i) {
    const auto delay =
        get_path_cost(solution_paths[i]) - D->get(i, ins->starts[i]);
    return 1.0 + std::max(0, delay);
  };
  std::vector<double> weights(N);
  for (auto i = 0; i < N; ++i) weights[i] = delay_weight(i);

  const auto reps = std::max(1, N / num_refine_agents);
  std::vector<int> group(num_refine_agents);
  std::vector<std::pair<int, int>> by_dist(N);
  for (auto r = 0; r < reps && !is_expired(deadline); ++r) {
    std::discrete_distribution<int> pick(weights.begin(), weights.end());
    const auto a = pick(MT);
    const auto &pa = solution_paths[a];
    const int arrival = std::max(1, get_path_cost(pa));
    const int t = get_random_int(MT, 0, arrival - 1);
    const Vertex *center = pa[std::min<int>(t, (int)pa.size() - 1)];
    for (auto j = 0; j < N; ++j) {
      const auto &pj = solution_paths[j];
      const Vertex *v = pj[std::min<int>(t, (int)pj.size() - 1)];
      const int d = std::abs(v->x - center->x) + std::abs(v->y - center->y);
      by_dist[j] = {d * 1024 + get_random_int(MT, 0, 1023), j};
    }
    std::partial_sort(by_dist.begin(), by_dist.begin() + num_refine_agents,
                      by_dist.end());
    for (auto k = 0; k < num_refine_agents; ++k) group[k] = by_dist[k].second;
    std::shuffle(group.begin(), group.end(), MT);
    replan_group(group);
    for (auto i : group) weights[i] = delay_weight(i);
  }
  solver_info(cost < cost_before ? 3 : 4, "cost: ", cost_before, " -> ", cost);
}
