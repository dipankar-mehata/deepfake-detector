#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

/**
 * Compute calibrated per-frame ensemble score in C++.
 * has_face == 1: 0.45*cf + 0.35*at + 0.20*w
 * has_face == 0: 0.55*cf + 0.45*at
 */
double compute_frame_score(double cf, double w, double at, int has_face) {
    double score = has_face ? (0.45 * cf + 0.35 * at + 0.20 * w)
                            : (0.55 * cf + 0.45 * at);
    if (score < 0.0) return 0.0;
    if (score > 1.0) return 1.0;
    return score;
}

/**
 * Temporal aggregation in C++:
 * 0.65 * mean(scores) + 0.35 * mean(top_25%(scores))
 */
double aggregate_temporal_scores(const double* scores, int n) {
    if (!scores || n <= 0) return 0.0;

    double sum = 0.0;
    std::vector<double> sorted_scores(scores, scores + n);
    for (int i = 0; i < n; ++i) {
        sum += sorted_scores[i];
    }
    double mean_score = sum / static_cast<double>(n);

    std::sort(sorted_scores.begin(), sorted_scores.end(), std::greater<double>());
    int top_k = std::max(1, n / 4);
    double top_sum = 0.0;
    for (int i = 0; i < top_k; ++i) {
        top_sum += sorted_scores[i];
    }
    double top_q = top_sum / static_cast<double>(top_k);

    double final_score = 0.65 * mean_score + 0.35 * top_q;
    if (final_score < 0.0) return 0.0;
    if (final_score > 1.0) return 1.0;
    return final_score;
}

}  // extern "C"
