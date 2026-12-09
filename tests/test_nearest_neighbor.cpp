#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace robo_sync;

static_assert(detail::is_random_access_iterator_v<std::vector<int64_t>::const_iterator>,
              "vector iterator should be random-access");
static_assert(detail::is_random_access_iterator_v<std::deque<int64_t>::iterator>,
              "deque iterator should be random-access");
static_assert(detail::is_random_access_iterator_v<std::array<int64_t, 4>::const_iterator>,
              "array iterator should be random-access");
static_assert(detail::is_random_access_iterator_v<const int64_t*>,
              "raw pointer should be random-access");
static_assert(!detail::is_random_access_iterator_v<std::list<int64_t>::const_iterator>,
              "list iterator must be rejected");
static_assert(!detail::is_random_access_iterator_v<std::set<int64_t>::const_iterator>,
              "set iterator must be rejected");
static_assert(!detail::is_random_access_iterator_v<int>,
              "non-iterator type must be rejected");

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

bool equal(const MatchResult& lhs, const MatchResult& rhs) {
    return lhs.is_valid == rhs.is_valid && lhs.matched_index == rhs.matched_index &&
           lhs.signed_diff_ns == rhs.signed_diff_ns && lhs.abs_diff_ns == rhs.abs_diff_ns &&
           lhs.exact_abs_diff_ns == rhs.exact_abs_diff_ns;
}

void test_negative_tolerance() {
    bool linear_threw = false;
    bool binary_threw = false;
    try { LinearNearestNeighborMatcher matcher(-1); } catch (const std::invalid_argument&) { linear_threw = true; }
    try { BinarySearchNearestNeighborMatcher matcher(-1); } catch (const std::invalid_argument&) { binary_threw = true; }
    check(linear_threw, "linear matcher rejects negative tolerance");
    check(binary_threw, "binary matcher rejects negative tolerance");
}

void test_empty_and_tolerance_boundaries() {
    LinearNearestNeighborMatcher linear(5);
    BinarySearchNearestNeighborMatcher binary(5);
    const std::vector<int64_t> empty;
    check(!linear.find_closest(empty, 10).is_valid, "empty linear input is invalid");
    check(!binary.find_closest(empty, 10).is_valid, "empty binary input is invalid");
    const auto empty_batch = binary.match_sorted_batch(empty, std::vector<int64_t>{1, 2});
    check(empty_batch.size() == 2 && !empty_batch[0].is_valid && !empty_batch[1].is_valid,
          "empty reference batch returns one invalid result per query");
    const std::vector<int64_t> refs{100};
    check(linear.find_closest(refs, 105).is_valid, "match at tolerance boundary is valid");
    check(!linear.find_closest(refs, 106).is_valid, "match beyond tolerance is invalid");
}

void test_sign_and_tie_breaking() {
    LinearNearestNeighborMatcher linear(100);
    BinarySearchNearestNeighborMatcher binary(100);
    const std::vector<int64_t> refs{10, 10, 20, 30, 30};
    const std::vector<int64_t> queries{5, 10, 15, 25, 30, 35};
    const auto batch = binary.match_sorted_batch(refs, queries);
    for (size_t i = 0; i < queries.size(); ++i) {
        check(equal(linear.find_closest(refs, queries[i]), binary.find_closest(refs, queries[i])),
              "linear and binary agree for duplicate/tie query " + std::to_string(i));
        check(equal(linear.find_closest(refs, queries[i]), batch[i]),
              "linear and batch agree for duplicate/tie query " + std::to_string(i));
    }
    check(batch[2].matched_index == 0, "tie at 15 selects earliest reference index");
    check(batch[3].matched_index == 2, "tie at 25 selects earliest reference index");
    check(batch[1].matched_index == 0, "exact duplicate timestamp selects first duplicate");
    check(linear.find_closest(refs, 5).signed_diff_ns == -5, "negative signed diff when reference is later");
    check(linear.find_closest(refs, 35).signed_diff_ns == 5, "positive signed diff when reference is earlier");
}

void test_extreme_timestamps() {
    const auto min_ts = std::numeric_limits<int64_t>::min();
    const auto max_ts = std::numeric_limits<int64_t>::max();
    LinearNearestNeighborMatcher linear(max_ts);
    BinarySearchNearestNeighborMatcher binary(max_ts);
    const std::vector<int64_t> refs{min_ts, 0, max_ts};
    check(equal(linear.find_closest(refs, max_ts), binary.find_closest(refs, max_ts)),
          "maximum timestamp exact match");
    const auto overflow = linear.find_closest(std::vector<int64_t>{min_ts}, max_ts);
    check(!overflow.is_valid, "distance larger than tolerance is invalid");
    check(overflow.abs_diff_ns == max_ts && overflow.signed_diff_ns == max_ts,
          "unrepresentable positive difference saturates safely");
    check(overflow.exact_abs_diff_ns == std::numeric_limits<uint64_t>::max(),
          "full unsigned difference preserves the complete int64 timestamp span");
    const auto negative_overflow = linear.find_closest(std::vector<int64_t>{max_ts}, min_ts);
    check(negative_overflow.signed_diff_ns == std::numeric_limits<int64_t>::min(),
          "unrepresentable negative difference saturates safely");
}

void append_nondecreasing_sequences(std::vector<std::vector<int64_t>>& out,
                                    std::vector<int64_t>& current,
                                    int64_t minimum,
                                    int64_t maximum,
                                    size_t remaining) {
    out.push_back(current);
    if (remaining == 0) return;
    for (int64_t value = minimum; value <= maximum; ++value) {
        current.push_back(value);
        append_nondecreasing_sequences(out, current, value, maximum, remaining - 1);
        current.pop_back();
    }
}

void test_dense_duplicate_batch_exhaustively() {
    std::vector<std::vector<int64_t>> refs;
    std::vector<int64_t> current;
    append_nondecreasing_sequences(refs, current, -1, 3, 6);
    std::vector<std::vector<int64_t>> queries;
    append_nondecreasing_sequences(queries, current, -2, 4, 4);

    LinearNearestNeighborMatcher linear(10);
    BinarySearchNearestNeighborMatcher binary(10);
    size_t comparisons = 0;
    for (const auto& ref_seq : refs) {
        for (const auto& query_seq : queries) {
            const auto batch = binary.match_sorted_batch(ref_seq, query_seq);
            check(batch.size() == query_seq.size(), "exhaustive batch preserves query count");
            for (size_t i = 0; i < query_seq.size(); ++i) {
                const auto expected = linear.find_closest(ref_seq, query_seq[i]);
                if (!equal(expected, binary.find_closest(ref_seq, query_seq[i])) ||
                    !equal(expected, batch[i])) {
                    check(false, "exhaustive dense duplicate and plateau equivalence");
                    return;
                }
                ++comparisons;
            }
        }
    }
    check(comparisons > 100000, "exhaustive matrix exercised over 100000 target comparisons");
}

void test_checked_sorted_entry_points() {
    BinarySearchNearestNeighborMatcher binary(10);
    check(binary.find_closest_checked(std::vector<int64_t>{1, 2, 2, 4}, 3).matched_index == 1,
          "checked binary query accepts nondecreasing references");
    bool bad_refs_threw = false;
    try { (void)binary.find_closest_checked(std::vector<int64_t>{2, 1}, 1); }
    catch (const std::invalid_argument&) { bad_refs_threw = true; }
    check(bad_refs_threw, "checked binary query rejects unsorted references");
    bool bad_queries_threw = false;
    try {
        (void)binary.match_sorted_batch_checked(std::vector<int64_t>{1, 2}, std::vector<int64_t>{2, 1});
    } catch (const std::invalid_argument&) { bad_queries_threw = true; }
    check(bad_queries_threw, "checked batch rejects unsorted queries");
}

void test_projection_and_batch_equivalence() {
    const std::vector<StampedSample<int>> refs{{10, 1}, {20, 2}, {20, 3}, {40, 4}};
    const std::vector<StampedSample<int>> queries{{0, 0}, {15, 0}, {20, 0}, {30, 0}, {50, 0}};
    BinarySearchNearestNeighborMatcher binary(100);
    LinearNearestNeighborMatcher linear(100);
    const auto batch = binary.match_sorted_batch(refs, queries);
    for (size_t i = 0; i < queries.size(); ++i) {
        check(equal(linear.find_closest(refs, queries[i].timestamp_ns), batch[i]),
              "projected batch agrees with projected linear query " + std::to_string(i));
    }
    check(batch[1].matched_index == 0, "projected equal-distance tie selects earlier sample");
    check(batch[2].matched_index == 1, "projected duplicate exact match selects first sample");
}

void test_sync_stats() {
    const auto stats = compute_sync_stats({
        MatchResult{true, 0, 0, 0},
        MatchResult{true, 1, 2'000'000, 2'000'000},
        MatchResult{false, 2, 9'000'000, 9'000'000}
    });
    check(stats.total_queries == 3 && stats.valid_matches == 2, "stats count all and valid queries");
    check(stats.match_rate > 0.666 && stats.match_rate < 0.667, "stats compute match rate");
    check(stats.mean_abs_error_ms == 1.0, "stats average only valid errors in milliseconds");
    check(stats.p99_abs_error_ms == 0.0, "stats p99 selects the lower ranked value for two samples");
    const auto empty_stats = compute_sync_stats({});
    check(empty_stats.total_queries == 0 && empty_stats.match_rate == 0.0, "empty stats are zero initialized");

    const auto all_invalid_stats = compute_sync_stats({
        MatchResult{false, 0, 100, 100, 100},
        MatchResult{false, 1, -200, 200, 200}
    });
    check(all_invalid_stats.total_queries == 2 && all_invalid_stats.valid_matches == 0 &&
          all_invalid_stats.match_rate == 0.0 && all_invalid_stats.mean_abs_error_ms == 0.0 &&
          all_invalid_stats.p99_abs_error_ms == 0.0,
          "all-invalid stats report zero match rate and zero error metrics");

    const auto single_valid_stats = compute_sync_stats({
        MatchResult{true, 0, -5'000'000, 5'000'000, 5'000'000}
    });
    check(single_valid_stats.valid_matches == 1 && single_valid_stats.match_rate == 1.0 &&
          single_valid_stats.mean_abs_error_ms == 5.0 && single_valid_stats.p99_abs_error_ms == 5.0,
          "single valid match stats set mean and p99 to that error");
}

void test_unordered_containers_and_custom_projections() {
    // B01 unordered reference sequence & unordered tie-breaking
    const std::vector<int64_t> unordered_refs{300, 100, 500, 200, 200, 400};
    LinearNearestNeighborMatcher linear_zero(0);
    const auto exact_hit = linear_zero.find_closest(unordered_refs, 200);
    check(exact_hit.is_valid && exact_hit.matched_index == 3 && exact_hit.abs_diff_ns == 0,
          "B01 exact match early exit returns first matching index on unordered input");
    check(!linear_zero.find_closest(unordered_refs, 250).is_valid,
          "zero-tolerance matcher rejects non-exact match");

    const std::vector<int64_t> unordered_tie{30, 10};
    LinearNearestNeighborMatcher linear_tie(20);
    const auto tie_res = linear_tie.find_closest(unordered_tie, 20);
    check(tie_res.is_valid && tie_res.matched_index == 0 && tie_res.signed_diff_ns == -10,
          "B01 unordered equidistant tie preserves earlier index");

    // Multi-container & raw pointer support (deque, array, raw pointer)
    const std::deque<int64_t> deque_refs{10, 20, 40, 80};
    const std::array<int64_t, 3> array_queries{12, 30, 75};
    const int64_t raw_refs[] = {10, 20, 40, 80};
    BinarySearchNearestNeighborMatcher binary(10);
    check(binary.find_closest(deque_refs, 30).matched_index == 1,
          "B02 supports std::deque with tie-breaking");
    check(binary.find_closest(raw_refs, raw_refs + 4, 75).matched_index == 3,
          "B02 supports raw pointer ranges");
    const auto batch_deq_arr = binary.match_sorted_batch(deque_refs, array_queries);
    check(batch_deq_arr.size() == 3 && batch_deq_arr[0].matched_index == 0 &&
          batch_deq_arr[1].matched_index == 1 && batch_deq_arr[2].matched_index == 3,
          "B03 supports heterogeneous random-access containers");
    check(binary.match_sorted_batch(deque_refs, std::vector<int64_t>{}).empty(),
          "B03 empty query sequence returns empty result vector");

    // Custom struct + custom lambda projection
    struct CustomEvent {
        int64_t ts;
        int channel;
    };
    const std::vector<CustomEvent> custom_refs{{100, 1}, {200, 2}, {350, 3}};
    const std::vector<CustomEvent> custom_queries{{110, 9}, {300, 9}};
    auto get_ts = [](const CustomEvent& ev) { return ev.ts; };
    const auto custom_lin = LinearNearestNeighborMatcher(50).find_closest(custom_refs, 110, get_ts);
    const auto custom_bin = BinarySearchNearestNeighborMatcher(50).find_closest(custom_refs, 110, get_ts);
    const auto custom_batch = BinarySearchNearestNeighborMatcher(50).match_sorted_batch(
        custom_refs, custom_queries, get_ts, get_ts);
    check(equal(custom_lin, custom_bin) && equal(custom_lin, custom_batch[0]) &&
          custom_batch[0].is_valid && custom_batch[0].matched_index == 0 &&
          custom_batch[1].is_valid && custom_batch[1].matched_index == 2,
          "B01/B02/B03 support custom struct projections");
}

void test_time_window_matcher() {
    const auto min_ts = std::numeric_limits<int64_t>::min();
    const auto max_ts = std::numeric_limits<int64_t>::max();
    const std::vector<int64_t> refs{min_ts, -10, -10, 0, 10, max_ts};
    TimeWindowMatcher matcher;
    const auto window = matcher.find_window(refs, -5, 5, 5);
    check(std::vector<int64_t>(window.first, window.second) == std::vector<int64_t>({-10, -10, 0}),
          "time window includes both saturated inclusive bounds and duplicates");
    check(std::distance(refs.begin(), window.first) == 1 && std::distance(refs.begin(), window.second) == 4,
          "time window returns iterators into original reference storage");
    check(matcher.find_window_copy(refs, -5, 5, 5) == std::vector<int64_t>({-10, -10, 0}),
          "time window copy convenience overload");
    const auto underflow_window = matcher.find_window(refs, min_ts, max_ts, 0);
    check(underflow_window.first == refs.begin() && underflow_window.second == refs.begin() + 1,
          "time window lower bound saturates at int64 minimum");
    const auto overflow_window = matcher.find_window(refs, max_ts, 0, max_ts);
    check(overflow_window.first == refs.end() - 1 && overflow_window.second == refs.end(),
          "time window upper bound saturates at int64 maximum");
    bool negative_offset_threw = false;
    try { (void)matcher.find_window(refs, 0, -1, 0); }
    catch (const std::invalid_argument&) { negative_offset_threw = true; }
    check(negative_offset_threw, "time window rejects negative offsets");
    bool unsorted_threw = false;
    const std::vector<int64_t> unsorted_refs{1, 0};
    try { (void)matcher.find_window_checked(unsorted_refs, 0, 1, 1); }
    catch (const std::invalid_argument&) { unsorted_threw = true; }
    check(unsorted_threw, "checked time window rejects unsorted references");
    const std::vector<StampedSample<int>> projected_refs{{-4, 1}, {0, 2}, {3, 3}, {8, 4}};
    const auto checked = matcher.find_window_checked(projected_refs, 0, 1, 4);
    check(std::distance(checked.first, checked.second) == 2 &&
          checked.first->timestamp_ns == 0 && std::prev(checked.second)->timestamp_ns == 3,
          "time window supports projected timestamps and asymmetric inclusive offsets");
    const std::vector<int64_t> empty_refs;
    const auto empty_window = matcher.find_window(empty_refs, 0, 10, 10);
    check(empty_window.first == empty_window.second, "time window handles empty reference input");
    const auto no_match = matcher.find_window(refs, 50, 1, 1);
    check(no_match.first == no_match.second, "time window returns empty interval when no timestamp qualifies");
    bool checked_bad_offset_threw = false;
    try { (void)matcher.find_window_checked(refs, 0, 0, -1); }
    catch (const std::invalid_argument&) { checked_bad_offset_threw = true; }
    check(checked_bad_offset_threw, "checked time window rejects negative offsets");

    const auto point_hit = matcher.find_window(refs, -10, 0, 0);
    check(std::vector<int64_t>(point_hit.first, point_hit.second) == std::vector<int64_t>({-10, -10}),
          "B05 zero-width point window matches all duplicate timestamps");
    const auto point_miss = matcher.find_window(refs, -5, 0, 0);
    check(point_miss.first == point_miss.second, "B05 zero-width point window miss yields empty");
    const auto projected_copy = matcher.find_window_copy(projected_refs, 0, 1, 4);
    check(projected_copy.size() == 2 && projected_copy[0].data == 2 && projected_copy[1].data == 3,
          "B05 find_window_copy supports StampedSample projection");
}

struct BruteScore {
    size_t count = 0;
    uint64_t error = 0;
};

void brute_one_to_one(const std::vector<int64_t>& refs, const std::vector<int64_t>& queries,
                      size_t query_index, int64_t tolerance, std::vector<bool>& used_refs,
                      BruteScore current, BruteScore& best) {
    if (query_index == queries.size()) {
        if (current.count > best.count ||
            (current.count == best.count && current.error < best.error)) best = current;
        return;
    }
    brute_one_to_one(refs, queries, query_index + 1, tolerance, used_refs, current, best);
    for (size_t r = 0; r < refs.size(); ++r) {
        const uint64_t diff = detail::safe_abs_diff(queries[query_index], refs[r]);
        if (!used_refs[r] && diff <= static_cast<uint64_t>(tolerance)) {
            used_refs[r] = true;
            ++current.count;
            current.error += diff;
            brute_one_to_one(refs, queries, query_index + 1, tolerance, used_refs, current, best);
            current.error -= diff;
            --current.count;
            used_refs[r] = false;
        }
    }
}

void test_one_to_one_matches_brute_force() {
    std::mt19937 rng(0xB06u);
    std::uniform_int_distribution<int> length_dist(0, 6);
    std::uniform_int_distribution<int> timestamp_dist(-8, 8);
    std::uniform_int_distribution<int> tolerance_dist(0, 5);
    for (int iteration = 0; iteration < 250; ++iteration) {
        std::vector<int64_t> refs(static_cast<size_t>(length_dist(rng)));
        std::vector<int64_t> queries(static_cast<size_t>(length_dist(rng)));
        for (auto& timestamp : refs) timestamp = timestamp_dist(rng);
        for (auto& timestamp : queries) timestamp = timestamp_dist(rng);
        std::sort(refs.begin(), refs.end());
        std::sort(queries.begin(), queries.end());
        const int64_t tolerance = tolerance_dist(rng);

        const auto result = OneToOneBatchMatcher(tolerance).match(refs, queries);
        BruteScore expected;
        std::vector<bool> used_refs(refs.size(), false);
        brute_one_to_one(refs, queries, 0, tolerance, used_refs, {}, expected);

        size_t actual_count = 0;
        uint64_t actual_error = 0;
        std::vector<bool> actual_refs(refs.size(), false);
        bool unique = true;
        for (size_t q = 0; q < result.size(); ++q) {
            if (result[q].is_valid) {
                ++actual_count;
                actual_error += result[q].exact_abs_diff_ns;
                if (actual_refs[result[q].matched_index]) unique = false;
                actual_refs[result[q].matched_index] = true;
            }
        }
        check(unique && actual_count == expected.count && actual_error == expected.error,
              "one-to-one matcher agrees with brute-force optimum on randomized sorted inputs");
    }

    const std::vector<int64_t> dense_refs{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int64_t> dense_queries{0, 1, 2, 3, 4, 5, 6, 7};
    const auto dense = OneToOneBatchMatcher(20).match(dense_refs, dense_queries);
    check(std::all_of(dense.begin(), dense.end(), [](const MatchResult& match) { return match.is_valid; }),
          "dense overlapping windows still produce a full one-to-one assignment");

    // Multi-component split with an unmatched middle query (verifies Fenwick/state flush isolation).
    const std::vector<int64_t> split_refs{0, 2, 100, 102};
    const std::vector<int64_t> split_queries{1, 50, 101, 102};
    const auto split = OneToOneBatchMatcher(2).match(split_refs, split_queries);
    check(split.size() == 4 && split[0].is_valid && split[0].matched_index == 0 &&
          !split[1].is_valid && split[2].is_valid && split[2].matched_index == 2 &&
          split[3].is_valid && split[3].matched_index == 3,
          "disjoint components with empty gap query flush cleanly without state leakage");

    // Larger dense-window stress test (K >> Q).
    std::vector<int64_t> large_dense_refs(300);
    std::vector<int64_t> large_dense_queries(300);
    for (size_t i = 0; i < 300; ++i) {
        large_dense_refs[i] = static_cast<int64_t>(i);
        large_dense_queries[i] = static_cast<int64_t>(i);
    }
    const auto large_dense = OneToOneBatchMatcher(100).match(large_dense_refs, large_dense_queries);
    uint64_t large_total_err = 0;
    bool all_valid_large = true;
    for (const auto& m : large_dense) {
        if (!m.is_valid) all_valid_large = false;
        large_total_err += m.exact_abs_diff_ns;
    }
    check(all_valid_large && large_total_err == 0,
          "dense window stress test (K >> Q) finds exact zero-error one-to-one match");
}

void test_one_to_one_global_assignment() {
    OneToOneBatchMatcher matcher(2);
    const std::vector<int64_t> refs{2, 4};
    const std::vector<int64_t> queries{0, 3};
    const auto result = matcher.match(refs, queries);
    check(result.size() == queries.size(), "one-to-one matcher returns one result per query");
    check(result[0].is_valid && result[0].matched_index == 0 && result[0].exact_abs_diff_ns == 2,
          "one-to-one assignment preserves earlier query for global cardinality");
    check(result[1].is_valid && result[1].matched_index == 1 && result[1].exact_abs_diff_ns == 1,
          "one-to-one assignment selects remaining minimum-error ref");
    check(result[0].matched_index != result[1].matched_index,
          "one reference index is never assigned to multiple queries");

    OneToOneBatchMatcher exact(0);
    const auto duplicate_ties = exact.match(std::vector<int64_t>{10, 10}, std::vector<int64_t>{10, 10});
    check(duplicate_ties[0].is_valid && duplicate_ties[1].is_valid &&
          duplicate_ties[0].matched_index == 0 && duplicate_ties[1].matched_index == 1,
          "one-to-one matching handles duplicate timestamps deterministically");
    const auto unmatched = matcher.match(std::vector<int64_t>{}, queries);
    check(unmatched.size() == queries.size() && !unmatched[0].is_valid && !unmatched[1].is_valid,
          "one-to-one matching reports unmatched queries");

    bool unsorted_threw = false;
    try { (void)matcher.match(std::vector<int64_t>{4, 2}, queries); }
    catch (const std::invalid_argument&) { unsorted_threw = true; }
    check(unsorted_threw, "one-to-one matcher rejects unsorted reference input");
    bool unsorted_queries_threw = false;
    try { (void)matcher.match(refs, std::vector<int64_t>{3, 0}); }
    catch (const std::invalid_argument&) { unsorted_queries_threw = true; }
    check(unsorted_queries_threw, "one-to-one matcher rejects unsorted query input");
    bool negative_tolerance_threw = false;
    try { OneToOneBatchMatcher invalid(-1); }
    catch (const std::invalid_argument&) { negative_tolerance_threw = true; }
    check(negative_tolerance_threw, "one-to-one matcher rejects negative tolerance");

    const int64_t min_ts = std::numeric_limits<int64_t>::min();
    const int64_t max_ts = std::numeric_limits<int64_t>::max();
    const auto extreme = OneToOneBatchMatcher(max_ts).match(
        std::vector<int64_t>{min_ts, max_ts}, std::vector<int64_t>{min_ts, max_ts});
    check(extreme.size() == 2 && extreme[0].is_valid && extreme[1].is_valid &&
          extreme[0].matched_index == 0 && extreme[1].matched_index == 1 &&
          extreme[0].exact_abs_diff_ns == 0 && extreme[1].exact_abs_diff_ns == 0,
          "one-to-one matching handles saturated windows at both int64 extremes");

    // Tie-breaking contract: equal cardinality and equal total error prefers earlier ref index
    const auto tie_res = OneToOneBatchMatcher(5).match(
        std::vector<int64_t>{10, 20}, std::vector<int64_t>{15});
    check(tie_res.size() == 1 && tie_res[0].is_valid && tie_res[0].matched_index == 0,
          "B06 tie-breaking contract selects smaller reference index on equal cost");

    // Heterogeneous containers & projections
    const std::vector<StampedSample<int>> proj_refs{{100, 1}, {200, 2}, {300, 3}};
    const std::deque<int64_t> proj_queries{105, 295};
    const auto proj_res = OneToOneBatchMatcher(20).match(proj_refs, proj_queries);
    check(proj_res.size() == 2 && proj_res[0].is_valid && proj_res[0].matched_index == 0 &&
          proj_res[1].is_valid && proj_res[1].matched_index == 2,
          "B06 supports heterogeneous containers with StampedSample projection");

    // 128-bit Cost accumulation beyond UINT64_MAX (verifies Cost.high carry & comparison)
    // Candidate 0-0 + 1-1: |max_ts - min_ts|? tol = max_ts so max_ts - 0 = max_ts.
    // Let refs = {min_ts, 0, 0}, queries = {0, max_ts, max_ts}.
    // Wait: (min_ts -> 0) is UINT64_MAX > tol (max_ts), so invalid.
    // Instead: refs = {0, 0, 0}, queries = {max_ts - 1, max_ts, max_ts} -> 3 * max_ts > UINT64_MAX!
    // Compare against refs = {0, 1, 2}, queries = {max_ts, max_ts, max_ts}:
    // Optimal assigns (0->2, 1->1, 2->0) in order: (0->0, 1->1, 2->2) -> total cost = max_ts + (max_ts-1) + (max_ts-2) > 2^64.
    const std::vector<int64_t> big_refs{0, 1, 2};
    const std::vector<int64_t> big_queries{max_ts, max_ts, max_ts};
    const auto big_res = OneToOneBatchMatcher(max_ts).match(big_refs, big_queries);
    check(big_res.size() == 3 && big_res[0].is_valid && big_res[1].is_valid && big_res[2].is_valid &&
          big_res[0].matched_index == 0 && big_res[1].matched_index == 1 && big_res[2].matched_index == 2,
          "B06 128-bit Cost accumulation handles total error exceeding UINT64_MAX");
}

} // namespace

int main(int argc, char** argv) {
    const std::string suite = argc > 1 ? argv[1] : "all";
    if (argc > 2 || (suite != "all" && suite != "core" && suite != "window" && suite != "one_to_one")) {
        std::cerr << "Usage: nearest_neighbor_tests [all|core|window|one_to_one]\n";
        return 2;
    }
    try {
        if (suite == "all" || suite == "core") {
            test_negative_tolerance();
            test_empty_and_tolerance_boundaries();
            test_sign_and_tie_breaking();
            test_extreme_timestamps();
            test_projection_and_batch_equivalence();
            test_dense_duplicate_batch_exhaustively();
            test_checked_sorted_entry_points();
            test_sync_stats();
            test_unordered_containers_and_custom_projections();
        }
        if (suite == "all" || suite == "window") test_time_window_matcher();
        if (suite == "all" || suite == "one_to_one") {
            test_one_to_one_global_assignment();
            test_one_to_one_matches_brute_force();
        }
    } catch (const std::exception& error) {
        std::cerr << "UNEXPECTED EXCEPTION: " << error.what() << '\n';
        return 2;
    }
    std::cout << "Checks: " << checks << "\nFailures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
