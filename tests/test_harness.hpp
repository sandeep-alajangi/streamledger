#ifndef STREAMLEDGER_TEST_HARNESS_HPP
#define STREAMLEDGER_TEST_HARNESS_HPP

#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace streamledger::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct TestRegistrar {
  TestRegistrar(const char* name, std::function<void()> fn) {
    registry().push_back(TestCase{name, std::move(fn)});
  }
};

inline void fail(const char* file, int line, const std::string& msg) {
  std::ostringstream oss;
  oss << file << ":" << line << ": " << msg;
  throw std::runtime_error(oss.str());
}

inline int run_all_tests() {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : registry()) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      tc.fn();
      const auto dt_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
      std::cout << "[ PASS ] " << tc.name << " (" << dt_ms << " ms)\n";
      ++passed;
    } catch (const std::exception& e) {
      std::cerr << "[ FAIL ] " << tc.name << " -> " << e.what() << "\n";
      ++failed;
    } catch (...) {
      std::cerr << "[ FAIL ] " << tc.name << " -> unknown exception\n";
      ++failed;
    }
  }
  std::cout << "\nSummary: " << passed << " passed, " << failed << " failed.\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace streamledger::test

#define SL_TEST(name)                                                              \
  static void sl_test_fn_##name();                                                 \
  static ::streamledger::test::TestRegistrar sl_test_reg_##name(#name,             \
                                                                sl_test_fn_##name);\
  static void sl_test_fn_##name()

#define SL_EXPECT_TRUE(cond)                                                       \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      ::streamledger::test::fail(__FILE__, __LINE__,                               \
                                 "Expected true: " #cond);                         \
    }                                                                              \
  } while (false)

#define SL_EXPECT_EQ(lhs, rhs)                                                     \
  do {                                                                             \
    const auto& sl_l_ = (lhs);                                                     \
    const auto& sl_r_ = (rhs);                                                     \
    if (!(sl_l_ == sl_r_)) {                                                       \
      std::ostringstream sl_oss_;                                                  \
      sl_oss_ << "Expected " #lhs " == " #rhs " (" << sl_l_ << " vs " << sl_r_     \
              << ")";                                                              \
      ::streamledger::test::fail(__FILE__, __LINE__, sl_oss_.str());               \
    }                                                                              \
  } while (false)

#define SL_EXPECT_NEAR(lhs, rhs, eps)                                              \
  do {                                                                             \
    const double sl_l_ = static_cast<double>(lhs);                                 \
    const double sl_r_ = static_cast<double>(rhs);                                 \
    if (std::fabs(sl_l_ - sl_r_) > (eps)) {                                        \
      std::ostringstream sl_oss_;                                                  \
      sl_oss_ << "Expected |" #lhs " - " #rhs "| <= " << (eps) << " (" << sl_l_    \
              << " vs " << sl_r_ << ")";                                           \
      ::streamledger::test::fail(__FILE__, __LINE__, sl_oss_.str());               \
    }                                                                              \
  } while (false)

#define SL_EXPECT_THROWS(expr)                                                     \
  do {                                                                             \
    bool sl_threw_ = false;                                                        \
    try {                                                                          \
      (void)(expr);                                                                \
    } catch (const std::exception&) {                                              \
      sl_threw_ = true;                                                            \
    }                                                                              \
    if (!sl_threw_) {                                                              \
      ::streamledger::test::fail(__FILE__, __LINE__,                               \
                                 "Expected exception from: " #expr);               \
    }                                                                              \
  } while (false)

#endif  // STREAMLEDGER_TEST_HARNESS_HPP
