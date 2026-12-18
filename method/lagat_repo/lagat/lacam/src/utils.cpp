#include "../include/utils.hpp"

void _info(const int level, const int verbose) { std::cout << std::endl; }

// [gym patch] optional process-CPU-time deadline (see utils.hpp)
bool Deadline::USE_CPU_CLOCK = false;

static double process_cpu_ms_raw()
{
  timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// clock_gettime(CLOCK_PROCESS_CPUTIME_ID) is a real syscall; the deadline is
// polled inside tight search loops, so re-read it at most every 200us of wall
// time per thread and reuse the cached value in between.
static double process_cpu_ms_cached()
{
  thread_local bool initialized = false;
  thread_local Time::time_point last_read;
  thread_local double cached = 0;
  const auto now = Time::now();
  if (!initialized || now - last_read > std::chrono::microseconds(200)) {
    cached = process_cpu_ms_raw();
    last_read = now;
    initialized = true;
  }
  return cached;
}

Deadline::Deadline(double _time_limit_ms)
    : t_s(Time::now()),
      time_limit_ms(_time_limit_ms),
      cpu_s_ms(USE_CPU_CLOCK ? process_cpu_ms_raw() : 0.0)
{
}

double Deadline::elapsed_ms() const
{
  if (USE_CPU_CLOCK) return process_cpu_ms_cached() - cpu_s_ms;
  return std::chrono::duration_cast<std::chrono::milliseconds>(Time::now() -
                                                               t_s)
      .count();
}

double Deadline::elapsed_ns() const
{
  if (USE_CPU_CLOCK) return (process_cpu_ms_cached() - cpu_s_ms) * 1e6;
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Time::now() - t_s)
      .count();
}

double elapsed_ms(const Deadline *deadline)
{
  if (deadline == nullptr) return 0;
  return deadline->elapsed_ms();
}

double elapsed_ns(const Deadline *deadline)
{
  if (deadline == nullptr) return 0;
  return deadline->elapsed_ns();
}

double elapsed_ms(const Deadline &deadline) { return elapsed_ms(&deadline); }

bool is_expired(const Deadline *deadline)
{
  if (deadline == nullptr) return false;
  return deadline->elapsed_ms() > deadline->time_limit_ms;
}

bool is_expired(const Deadline &deadline) { return is_expired(&deadline); }

float get_random_float(std::mt19937 &MT, float from, float to)
{
  return std::uniform_real_distribution<float>(from, to)(MT);
}

float get_random_float(std::mt19937 *MT, float from, float to)
{
  return get_random_float(*MT, from, to);
}

int get_random_int(std::mt19937 &MT, int from, int to)
{
  return std::uniform_int_distribution<int>(from, to)(MT);
}

int get_random_int(std::mt19937 *MT, int from, int to)
{
  return get_random_int(*MT, from, to);
}

std::ostream &operator<<(std::ostream &os, const std::vector<int> &arr)
{
  for (auto ele : arr) os << ele << ",";
  return os;
}

std::ostream &operator<<(std::ostream &os, const std::set<int> &arr)
{
  for (auto ele : arr) os << ele << ",";
  return os;
}

namespace Common
{
  Deadline *DEADLINE = nullptr;
  int VERBOSE = 0;
  int MODEL_LOAD_MS = 0;

  void set_print_options(Deadline &_deadline, int _verbose)
  {
    DEADLINE = &_deadline;
    VERBOSE = _verbose;
  }
};  // namespace Common
