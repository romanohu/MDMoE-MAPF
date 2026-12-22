#include <fstream>
#include <iostream>
#include <lacam.hpp>
#include <filesystem>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
// Each invocation owns its staged files, including across spawned workers.
struct StagedInstance {
  std::filesystem::path directory, map_name, scene_name;
  StagedInstance()
  {
    auto name = (std::filesystem::temp_directory_path() /
                 ("lacam3-" + std::to_string(::getpid()) + "-XXXXXX")).string();
    if (!::mkdtemp(name.data())) throw std::runtime_error("cannot stage instance");
    directory = name;
    map_name = directory / "instance.map";
    scene_name = directory / "instance.scene";
  }
  ~StagedInstance()
  {
    std::error_code error;
    std::filesystem::remove(map_name, error);
    std::filesystem::remove(scene_name, error);
    std::filesystem::remove(directory, error);
  }
};
}

extern "C" {
const char* run_lacam(const char* map_content_cstr,
                      const char* scene_content_cstr, int N,
                      float time_limit_sec);
const char* run_lacam_first_feasible(const char* map_content_cstr,
                                    const char* scene_content_cstr, int N,
                                    int seed);
const char* run_lacam_anytime(const char* map_content_cstr,
                             const char* scene_content_cstr, int N,
                             int seed, double time_limit_sec);
}

static const char* run_lacam_impl(const char* map_content_cstr,
                                const char* scene_content_cstr, int N,
                                double time_limit_sec, bool first_feasible,
                                bool classify_no_solution, int seed) noexcept
try
{
  if (!map_content_cstr || !scene_content_cstr || N <= 0) return "ERROR_SCENE";
  const StagedInstance staged;
  const auto& map_name = staged.map_name;
  const auto& scene_name = staged.scene_name;
  std::string map_content(map_content_cstr);
  std::string scene_content(scene_content_cstr);

  const int verbose = 0;

  // Solver parameters
  const bool flg_no_all = false;
  const bool flg_no_swap = false;
  const bool flg_no_multi_thread = false;
  const int pibt_num = 10;
  const int refiner_num = 4;
  const bool flg_no_scatter = false;
  const int scatter_margin = 10;
  const float random_insert_prob1 = 0.001f;
  const float random_insert_prob2 = 0.01f;
  const bool flg_random_insert_init_node = false;
  const float recursive_rate = 0.2f;
  const int recursive_time_limit = 1000;
  const int checkpoints_duration = 5000;

  // setup instance
  std::ofstream ins_file;
  ins_file.exceptions(std::ios::failbit | std::ios::badbit);
  ins_file.open(scene_name, std::ios::out);
  ins_file << scene_content;
  ins_file.close();

  // setup instance
  std::ofstream map_file;
  map_file.exceptions(std::ios::failbit | std::ios::badbit);
  map_file.open(map_name, std::ios::out);
  map_file << map_content;
  map_file.close();

  const auto ins = Instance(scene_name, map_name, N);
  if (!ins.is_valid(1)) return "ERROR_SCENE";

  // solver parameters
  Planner::FLG_SWAP = !flg_no_swap && !flg_no_all;
  Planner::FLG_STAR = !first_feasible;
  Planner::FLG_MULTI_THREAD = !flg_no_multi_thread && !flg_no_all;
  Planner::PIBT_NUM = flg_no_all ? 1 : pibt_num;
  Planner::FLG_REFINER = !first_feasible;
  Planner::REFINER_NUM = refiner_num;
  Planner::FLG_SCATTER = !flg_no_scatter && !flg_no_all;
  Planner::SCATTER_MARGIN = scatter_margin;
  Planner::RANDOM_INSERT_PROB1 = flg_no_all ? 0 : random_insert_prob1;
  Planner::RANDOM_INSERT_PROB2 = flg_no_all ? 0 : random_insert_prob2;
  Planner::FLG_RANDOM_INSERT_INIT_NODE =
      flg_random_insert_init_node && !flg_no_all;
  Planner::RECURSIVE_RATE = flg_no_all ? 0 : recursive_rate;
  Planner::RECURSIVE_TIME_LIMIT = flg_no_all ? 0 : recursive_time_limit;
  Planner::CHECKPOINTS_DURATION = checkpoints_duration;

  // solve
  const auto deadline = Deadline(time_limit_sec * 1000);
  const Deadline* solve_deadline = first_feasible ? nullptr : &deadline;
  const auto solution = solve(ins, verbose - 1, solve_deadline, seed);

  // failure
  if (solution.empty()) {
    info(1, verbose, solve_deadline, "failed to solve");
    if (first_feasible) return "EXHAUSTED";
    if (classify_no_solution) {
      return is_expired(solve_deadline) ? "TIMEOUT" : "EXHAUSTED";
    }
    return "ERROR_EMPTY";
  }

  // check feasibility
  if (!is_feasible_solution(ins, solution, verbose)) {
    info(0, verbose, solve_deadline, "invalid solution");
    return "ERROR_SOLUTION";
  }

  auto get_x = [&](int k) { return k % ins.G->width; };
  auto get_y = [&](int k) { return k / ins.G->width; };

  std::ostringstream result_string;
  for (size_t t = 0; t < solution.size(); ++t) {
    auto C = solution[t];
    for (auto v : C) {
      result_string << get_x(v->index) << "," << get_y(v->index) << "|";
    }
    result_string << "\n";
  }

  static std::string result;
  result = result_string.str();

  return result.c_str();
} catch (const std::exception&) {
  return "ERROR_EXCEPTION";
} catch (...) {
  return "ERROR_UNKNOWN_EXCEPTION";
}

const char* run_lacam(const char* map_content_cstr,
                      const char* scene_content_cstr, int N,
                      float time_limit_sec)
{
  return run_lacam_impl(map_content_cstr, scene_content_cstr, N,
                        time_limit_sec, false, false, 0);
}

const char* run_lacam_first_feasible(const char* map_content_cstr,
                                    const char* scene_content_cstr, int N,
                                    int seed)
{
  return run_lacam_impl(map_content_cstr, scene_content_cstr, N, 0, true, false, seed);
}

const char* run_lacam_anytime(const char* map_content_cstr,
                             const char* scene_content_cstr, int N,
                             int seed, double time_limit_sec)
{
  if (!(time_limit_sec > 0) || !std::isfinite(time_limit_sec)) return "ERROR_TIME_LIMIT";
  return run_lacam_impl(map_content_cstr, scene_content_cstr, N,
                        time_limit_sec, false, true, seed);
}
